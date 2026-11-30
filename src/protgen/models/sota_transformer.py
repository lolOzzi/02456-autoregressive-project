"""State-of-the-Art Class-Conditioned Autoregressive Protein Transformer (`sota_transformer.py`).

Combines modern LLM / Protein-LM architectural advances tailored to homologous protein families:
1. Rotary Position Embeddings (RoPE): Translation-invariant relative attention across N-terminal
   insertions/deletions (critical for variable-length families like AcyP and HPr).
2. Multi-Scale Causal Short-Conv Sublayer (k=3 & k=7 gated depthwise 1D conv): Captures local
   secondary-structure periodicity (beta-strand i-2 alternation and alpha-helix i-3/i-4 pitch).
3. Pre-RMSNorm + Per-Head QK-RMSNorm (QK-Norm) + PyTorch Flash/SDPA Causal Attention: Prevents
   attention logit growth and head entropy collapse on medium-scale protein datasets.
4. SwiGLU Feed-Forward Network + Weight-Tied Input/Output Token Embeddings.
5. Per-Layer AdaLN Conditioning: Dynamically modulates every block's motif-conv, attention, and
   FFN representations using the family embedding y in {0..C-1, null} for Classifier-Free Guidance.
6. Built-in SOTA small-data generalization utilities:
   - R-Drop symmetric KL consistency loss + BLOSUM62 evolutionary soft-target smoothing
   - Muon (Newton-Schulz orthogonalized momentum) optimizer for 2D hidden weight matrices
   - Causal kNN-LM Prefix Memory (`CausalKNNMemory`) over `train.csv` only (PoET/kNN-LM style)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from biotite.sequence.align import SubstitutionMatrix

from protgen.data import IGNORE_INDEX
from protgen.data.make_data import AA


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE, Su et al. 2021)."""

    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires an even head dimension"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, device: torch.device):
        if seq_len > self.cos_cached.size(2):
            self._build_cache(seq_len)
        return self.cos_cached[:, :, :seq_len, :].to(device), self.sin_cached[:, :, :seq_len, :].to(device)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class DropPath(nn.Module):
    """Stochastic Depth per sample (Huang et al. / timm)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class MultiScaleCausalConv(nn.Module):
    """Strictly causal gated multi-scale depthwise 1D convolution for secondary-structure motifs.
    - k=3 captures beta-strand alternating side-chain periodicity (i, i-2)
    - k=7 captures alpha-helix hydrogen-bond pitch (i, i-3, i-4) and tight turns
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.dw_k7 = nn.Conv1d(d_model, d_model, kernel_size=7, groups=d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_t = u.transpose(1, 2)  # (B, D, T)
        # Strictly causal left-only padding: position t NEVER sees > t
        c3 = self.dw_k3(F.pad(u_t, (2, 0)))
        c7 = self.dw_k7(F.pad(u_t, (6, 0)))
        conv_out = (c3 + c7).transpose(1, 2)  # (B, T, D)
        return self.dropout(self.out_proj(conv_out * F.silu(gate)))


class QKNormCausalAttention(nn.Module):
    """Multi-Head Causal Self-Attention with Per-Head QK-RMSNorm, RoPE, and Flash/SDPA."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, head_dim)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, T, head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.resid_dropout(self.proj(out))


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer 2020 / LLaMA / ESM-3)."""

    def __init__(self, d_model: int, d_ff: int | None = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            hidden = int(8 * d_model / 3)
            d_ff = ((hidden + 63) // 64) * 64
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(x1) * x2))


class SOTADecoderBlock(nn.Module):
    """Hybrid Motif-Conv + QK-Norm RoPE Attention + SwiGLU block with AdaLN family conditioning."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm_conv = RMSNorm(d_model)
        self.conv = MultiScaleCausalConv(d_model, dropout=dropout)

        self.norm_attn = RMSNorm(d_model)
        self.attn = QKNormCausalAttention(d_model, num_heads, dropout=dropout)

        self.norm_mlp = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff=d_ff, dropout=dropout)

        self.drop_path = DropPath(drop_path)

        # Bottlenecked AdaLN modulation: avoids wasting millions of params projecting a 4-class vector,
        # and zero-initialized so every sublayer starts as an exact Pre-RMSNorm identity.
        adaln_rank = max(32, d_model // 4)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, adaln_rank, bias=True),
            nn.SiLU(),
            nn.Linear(adaln_rank, 9 * d_model, bias=True),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    @staticmethod
    def _modulate(h: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        (
            sc_conv, sh_conv, g_conv,
            sc_attn, sh_attn, g_attn,
            sc_mlp, sh_mlp, g_mlp,
        ) = self.adaLN(cond).chunk(9, dim=-1)

        # 1. Local secondary-structure motif convolution
        h_conv = self._modulate(self.norm_conv(x), sc_conv, sh_conv)
        x = x + self.drop_path((1.0 + g_conv.unsqueeze(1)) * self.conv(h_conv))

        # 2. Global relative-position RoPE QK-Norm causal self-attention
        h_attn = self._modulate(self.norm_attn(x), sc_attn, sh_attn)
        x = x + self.drop_path((1.0 + g_attn.unsqueeze(1)) * self.attn(h_attn, cos, sin))

        # 3. SwiGLU channel mixing
        h_mlp = self._modulate(self.norm_mlp(x), sc_mlp, sh_mlp)
        x = x + self.drop_path((1.0 + g_mlp.unsqueeze(1)) * self.mlp(h_mlp))
        return x


def build_blosum62_soft_targets(vocab_size: int = 23, temperature: float = 2.0) -> torch.Tensor:
    """Build a (vocab_size, vocab_size) row-normalized evolutionary substitution prior from BLOSUM62.
    Special tokens (0=<PAD>, 1=<BOS>, 2=<EOS>) keep delta distributions; residues 3..22 use
    softmax(BLOSUM62[i, j] / temperature) over the 20 standard amino acids.
    """
    mat = SubstitutionMatrix.std_protein_matrix()
    scores = mat.score_matrix()
    alph = list(mat.get_alphabet1())

    prior = torch.eye(vocab_size, dtype=torch.float32)
    raw_sub = torch.zeros((20, 20), dtype=torch.float32)
    for i, a in enumerate(AA):
        ia = alph.index(a)
        for j, b in enumerate(AA):
            ib = alph.index(b)
            raw_sub[i, j] = float(scores[ia, ib])

    probs_aa = F.softmax(raw_sub / temperature, dim=-1)
    prior[3:23, :] = 0.0
    prior[3:23, 3:23] = probs_aa
    return prior


class SOTAConditionalTransformer(nn.Module):
    """State-of-the-art class-conditioned causal protein language model for Phase 3 CFG."""

    def __init__(
        self,
        vocab_size: int = 23,
        num_classes: int = 3,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int | None = None,
        max_seq_length: int = 256,
        dropout: float = 0.2,
        drop_path: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.null_label = num_classes
        self.d_model = d_model
        self.max_seq_length = max_seq_length

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # Family conditioning embedding + MLP trunk (feeds every layer's AdaLN)
        self.label_emb = nn.Embedding(num_classes + 1, d_model)
        self.cond_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.rope = RotaryEmbedding(d_model // num_heads, max_seq_len=max_seq_length)
        dp_rates = [x.item() for x in torch.linspace(0, drop_path, num_layers)]
        self.blocks = nn.ModuleList(
            [
                SOTADecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    drop_path=dp_rates[i],
                )
                for i in range(num_layers)
            ]
        )

        self.final_norm = RMSNorm(d_model)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model, bias=True))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Auxiliary Multi-Token Prediction (MTP, Gloeckle et al. ICML 2024 / DeepSeek-V3) heads
        # for t+2 and t+3 motif planning during training (zero inference overhead, 100% causal!)
        self.mtp_proj2 = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_model, bias=False), nn.SiLU())
        self.mtp_proj3 = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_model, bias=False), nn.SiLU())

        self._init_weights()
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)
        # Re-zero AdaLN modulation heads after generic Linear init
        for block in self.blocks:
            nn.init.zeros_(block.adaLN[-1].weight)
            nn.init.zeros_(block.adaLN[-1].bias)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None, return_hidden: bool = False):
        x_clean = x.masked_fill(x == IGNORE_INDEX, 0)
        if y is None:
            y = torch.full((x_clean.size(0),), self.null_label, dtype=torch.long, device=x_clean.device)

        cond = self.cond_mlp(self.label_emb(y))  # (B, D)
        h = self.emb_dropout(self.tok_emb(x_clean) + self.label_emb(y).unsqueeze(1))
        cos, sin = self.rope(x_clean.size(1), x_clean.device)

        for block in self.blocks:
            h = block(h, cond, cos, sin)

        f_scale, f_shift = self.final_adaLN(cond).chunk(2, dim=-1)
        h_norm = self.final_norm(h) * (1.0 + f_scale.unsqueeze(1)) + f_shift.unsqueeze(1)
        logits = self.lm_head(h_norm)
        if return_hidden:
            return logits, h_norm
        return logits

    def compute_training_loss(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        y_in: torch.Tensor,
        rdrop_alpha: float = 0.5,
        mtp_weight: float = 0.15,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly-from-scratch R-Drop symmetric KL consistency + Multi-Token Prediction (t+1, t+2, t+3)."""
        if rdrop_alpha > 0.0:
            x_cat = torch.cat([x, x], dim=0)
            y_cat = torch.cat([y_in, y_in], dim=0)
            logits_cat, h_cat = self.forward(x_cat, y_cat, return_hidden=True)
            logits1, logits2 = logits_cat.chunk(2, dim=0)
            h1, h2 = h_cat.chunk(2, dim=0)

            nll = 0.5 * (
                F.cross_entropy(logits1.reshape(-1, self.vocab_size), target.reshape(-1), ignore_index=IGNORE_INDEX)
                + F.cross_entropy(logits2.reshape(-1, self.vocab_size), target.reshape(-1), ignore_index=IGNORE_INDEX)
            )

            valid = target != IGNORE_INDEX
            lp1 = F.log_softmax(logits1[valid], dim=-1)
            lp2 = F.log_softmax(logits2[valid], dim=-1)
            kl = 0.5 * (
                F.kl_div(lp1, lp2, log_target=True, reduction="batchmean")
                + F.kl_div(lp2, lp1, log_target=True, reduction="batchmean")
            )
            loss = nll + rdrop_alpha * kl
            if mtp_weight > 0.0:
                loss = loss + mtp_weight * 0.5 * (self._mtp_loss(h1, target) + self._mtp_loss(h2, target))
            return loss, logits1
        else:
            logits, h = self.forward(x, y_in, return_hidden=True)
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), target.reshape(-1), ignore_index=IGNORE_INDEX)
            if mtp_weight > 0.0:
                loss = loss + mtp_weight * self._mtp_loss(h, target)
            return loss, logits

    def _mtp_loss(self, h: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Predict x_{t+2} and x_{t+3} from causal state h_t to enforce multi-residue motif planning."""
        logits_t2 = self.lm_head(self.mtp_proj2(h[:, :-1, :]))
        tgt_t2 = target[:, 1:]
        loss_t2 = F.cross_entropy(logits_t2.reshape(-1, self.vocab_size), tgt_t2.reshape(-1), ignore_index=IGNORE_INDEX)

        logits_t3 = self.lm_head(self.mtp_proj3(h[:, :-2, :]))
        tgt_t3 = target[:, 2:]
        loss_t3 = F.cross_entropy(logits_t3.reshape(-1, self.vocab_size), tgt_t3.reshape(-1), ignore_index=IGNORE_INDEX)
        return 0.5 * (loss_t2 + loss_t3)

    def cfg_log_probs(self, x: torch.Tensor, y: int | torch.Tensor, w: float = 0.0) -> torch.Tensor:
        """Compute Classifier-Free Guidance log-probabilities (Eq. 12) for the final step."""
        bsz = x.size(0)
        if isinstance(y, int):
            y_cond = torch.full((bsz,), y, dtype=torch.long, device=x.device)
        else:
            y_cond = y.to(device=x.device, dtype=torch.long)
        y_uncond = torch.full((bsz,), self.null_label, dtype=torch.long, device=x.device)

        logits_both = self.forward(torch.cat([x, x], dim=0), torch.cat([y_cond, y_uncond], dim=0))[:, -1, :]
        logits_cond, logits_uncond = logits_both.chunk(2, dim=0)
        return (1.0 + w) * F.log_softmax(logits_cond, dim=-1) - w * F.log_softmax(logits_uncond, dim=-1)


# ---------------------------------------------------------------------------
# SOTA Optimizer: Muon (Newton-Schulz Orthogonalized Momentum) for 2D weights
# ---------------------------------------------------------------------------
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize a 2D gradient/momentum matrix via quintic Newton-Schulz iterations."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.type_as(G)


class Muon(torch.optim.Optimizer):
    """Muon optimizer for internal 2D Linear matrices (paired with AdamW for embeddings/norms)."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.01, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g)
                g_nesterov = g.add(buf, alpha=mom)
                update = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr * scale)


# ---------------------------------------------------------------------------
# Non-Parametric Evolutionary Prefix Memory (kNN-LM over `train.csv` ONLY)
# ---------------------------------------------------------------------------
class CausalKNNMemory:
    """Retrieval-augmented causal next-token distribution over `train.csv` prefixes (Khandelwal et al. 2020).

    Stores L2-normalized causal hidden states h_<i and ground-truth next tokens x_i strictly from
    the training split (zero data leakage), stratified by family label for fast GPU cosine lookup.
    """

    def __init__(self, vocab_size: int = 23):
        self.vocab_size = vocab_size
        self.keys_by_fam: dict[int, torch.Tensor] = {}
        self.vals_by_fam: dict[int, torch.Tensor] = {}
        self.all_keys: torch.Tensor | None = None
        self.all_vals: torch.Tensor | None = None

    @torch.no_grad()
    def build(self, model: SOTAConditionalTransformer, train_dataset, device: torch.device, batch_size: int = 128):
        model.eval()
        keys_list = {c: [] for c in range(model.num_classes)}
        vals_list = {c: [] for c in range(model.num_classes)}

        for start in range(0, len(train_dataset), batch_size):
            x = train_dataset.tokens[start : start + batch_size].to(device)
            tgt = train_dataset.tokens_shifted[start : start + batch_size].to(device)
            y = train_dataset.labels[start : start + batch_size].to(device)
            _, h = model(x, y, return_hidden=True)
            h = F.normalize(h, dim=-1).half()

            for c in range(model.num_classes):
                mask_c = (y[:, None] == c) & (tgt != IGNORE_INDEX)
                if mask_c.any():
                    keys_list[c].append(h[mask_c])
                    vals_list[c].append(tgt[mask_c])

        for c in range(model.num_classes):
            self.keys_by_fam[c] = torch.cat(keys_list[c], dim=0)
            self.vals_by_fam[c] = torch.cat(vals_list[c], dim=0)
        self.all_keys = torch.cat(list(self.keys_by_fam.values()), dim=0)
        self.all_vals = torch.cat(list(self.vals_by_fam.values()), dim=0)

    @torch.no_grad()
    def interpolate_probs(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        family: int | None = None,
        k: int = 64,
        temp: float = 0.05,
        knn_weight: float = 0.25,
    ) -> torch.Tensor:
        """Interpolate parametric p_theta(x_i | x_<i, y) with top-k nearest training prefixes."""
        p_model = F.softmax(logits, dim=-1)
        if knn_weight <= 0.0:
            return p_model

        keys = self.keys_by_fam[family] if family is not None else self.all_keys
        vals = self.vals_by_fam[family] if family is not None else self.all_vals

        flat_h = F.normalize(hidden.reshape(-1, hidden.size(-1)), dim=-1).to(keys.dtype)
        p_knn_chunks = []
        chunk_sz = 1024
        for i in range(0, flat_h.size(0), chunk_sz):
            q = flat_h[i : i + chunk_sz]
            sims = q @ keys.T  # (Q, N_mem)
            top_sims, top_idx = sims.topk(k, dim=-1)
            weights = F.softmax(top_sims.float() / temp, dim=-1)
            top_tokens = vals[top_idx]  # (Q, k)
            dist = torch.zeros((q.size(0), self.vocab_size), device=logits.device, dtype=torch.float32)
            dist.scatter_add_(1, top_tokens, weights)
            p_knn_chunks.append(dist)

        p_knn = torch.cat(p_knn_chunks, dim=0).view_as(p_model)
        return (1.0 - knn_weight) * p_model + knn_weight * p_knn
