"""Comprehensive Phase 3 evaluation & visualization comparing Classifier-Free Guidance (CFG)
and Classifier Guidance (CG) on the Transformer architecture.

Computes:
1. Sequence quality & novelty metrics via `protgen.metrics` (validity, uniqueness, nearest
   training identity, sequence Shannon entropy, max homopolymer run, 3-mer JS divergence to
   the target family).
2. Target-family membership via:
   - Phase 2 frozen-backbone noisy predictor (the same predictor used for Classifier Guidance)
   - An independent end-to-end Transformer classifier ("held-out evaluator") to quantify
     predictor circularity / Goodhart's Law on Classifier-Guided samples.
3. Wall-clock sampling throughput (sequences/sec) of CFG (2 forward passes/token) vs
   CG (1 + |V| forward passes/token).
4. Publication-ready figures in `results/phase3/`.
"""

import argparse
import io
import math
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.data.make_data import AA, FAMILIES
from protgen.metrics import controls, read_reference, sequence_metrics, set_metrics, write_sequences
from protgen.metrics.sequences import entropy_bits, js_divergence, kmer_distribution, longest_run
from protgen.models.generate_cfg import BOS_ID, EOS_ID, PAD_ID, generate_cfg_batch, load_cfg_model, tokens_to_sequence
from protgen.models.transformer import Transformer

ROOT = Path(__file__).resolve().parent.parent


def ensure_phase1_checkpoint(device):
    """Ensure an uncorrupted Phase 1 Transformer checkpoint exists in checkpoints/trans_model.pt."""
    ckpt_path = ROOT / "checkpoints/trans_model.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt_path.exists():
        raw = subprocess.check_output(["git", "show", "1924384:trans_model.pt"], cwd=str(ROOT))
        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        torch.save(sd, ckpt_path)
        print(f"Recovered uncorrupted Phase 1 generator checkpoint -> {ckpt_path}")

    model = Transformer(23, 23, 256, 8, 6, 2048, 256, 0.1).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.eval()
    return model


def train_or_load_noisy_classifier(gen_model, train_data, val_data, device, ckpt_path, freeze_backbone=True, epochs=15):
    """Train a noisy prefix classifier p_phi(y | x_<=i) masking out <PAD> positions."""
    ckpt_path = Path(ckpt_path)
    model = Transformer(23, 3, 256, 8, 6, 2048, 256, 0.1).to(device)
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        model.eval()
        return model

    if freeze_backbone:
        gen_sd = gen_model.state_dict()
        cls_sd = model.state_dict()
        for k in cls_sd:
            if not k.startswith("fc."):
                cls_sd[k] = gen_sd[k].clone()
        model.load_state_dict(cls_sd)
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
        # Add a 2-layer MLP head or linear head? Keep linear head matching Phase 2 architecture
        lr = 2e-3
    else:
        lr = 5e-4

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    best_val = float("inf")
    best_sd = None
    tag = "frozen-backbone noisy head" if freeze_backbone else "independent oracle classifier"
    print(f"Training {tag} -> {ckpt_path.name} ({epochs} epochs)...")

    for epoch in range(1, epochs + 1):
        model.train()
        for x, _, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            # Only supervise non-<PAD> positions (x != 0): <BOS>, residues, <EOS>
            y_tok = y[:, None].expand(-1, x.size(1)).masked_fill(x == PAD_ID, IGNORE_INDEX)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, 3), y_tok.reshape(-1))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss, val_n = 0.0, 0
        with torch.no_grad():
            for x, _, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                y_tok = y[:, None].expand(-1, x.size(1)).masked_fill(x == PAD_ID, IGNORE_INDEX)
                logits = model(x)
                n_tok = (y_tok != IGNORE_INDEX).sum().item()
                val_loss += criterion(logits.reshape(-1, 3), y_tok.reshape(-1)).item() * n_tok
                val_n += n_tok
        val_loss /= max(val_n, 1)
        if val_loss < best_val:
            best_val = val_loss
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_sd, ckpt_path)
    model.load_state_dict(best_sd)
    model.to(device).eval()
    return model


@torch.no_grad()
def evaluate_partial_sequence_accuracy(cls_model, dataset, device):
    """Evaluate noisy predictor accuracy at fractional sequence prefixes (0%, 10%, ..., 100%)."""
    cls_model.eval()
    fractions = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    correct_by_frac = {f: 0 for f in fractions}
    total = 0

    for x, _, y, lengths in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        logits = cls_model(x)  # causal attention -> position idx only sees x_<=idx!
        bsz = x.size(0)
        batch_idx = torch.arange(bsz, device=device)
        for f in fractions:
            # pos 0 is <BOS> (0% residues); pos `lengths` is last residue; pos `lengths+1` is <EOS>
            if f == 0.0:
                pos = torch.zeros_like(lengths)
            elif f == 1.0:
                pos = lengths + 1  # <EOS>
            else:
                pos = torch.clamp((lengths.float() * f).round().long(), min=1)
            preds = logits[batch_idx, pos, :].argmax(dim=-1)
            correct_by_frac[f] += (preds == y).sum().item()
        total += bsz

    return {f: 100.0 * correct_by_frac[f] / total for f in fractions}


@torch.no_grad()
def generate_cg_batch(gen_model, cls_model, num_samples, family_idx, lam=1.0, max_len=128, batch_size=16):
    """Batched Classifier Guidance sampling (Eq. 9):
        log p_tilde(x_i | x_<i, y) = log p_theta(x_i | x_<i) + lam * log p_phi(y | x_<i, x_i)
    Evaluates the 21 valid next tokens (<EOS> + 20 AAs) in batch.
    """
    device = next(gen_model.parameters()).device
    valid_cands = torch.arange(2, 23, device=device)  # <EOS> (2) + 20 AAs (3..22) -> 21 candidates
    n_cands = valid_cands.numel()
    sequences = []

    remaining = num_samples
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        tokens = torch.full((cur_bs, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(cur_bs, dtype=torch.bool, device=device)

        for _ in range(max_len):
            gen_logits = gen_model(tokens)[:, -1, :]  # (B, 23)
            gen_logits[:, PAD_ID] = -math.inf
            gen_logits[:, BOS_ID] = -math.inf
            log_p_gen = F.log_softmax(gen_logits, dim=-1)  # (B, 23)

            if lam != 0.0:
                # Expand (B, T) -> (B * 21, T + 1)
                prefix_exp = tokens.unsqueeze(1).expand(cur_bs, n_cands, tokens.size(1)).reshape(cur_bs * n_cands, -1)
                cand_col = valid_cands.unsqueeze(0).expand(cur_bs, n_cands).reshape(cur_bs * n_cands, 1)
                cands_input = torch.cat([prefix_exp, cand_col], dim=1)

                cls_logits = cls_model(cands_input)[:, -1, :]  # (B * 21, 3)
                log_p_cls = F.log_softmax(cls_logits, dim=-1)[:, family_idx].view(cur_bs, n_cands)

                guided_log_probs = torch.full_like(log_p_gen, -math.inf)
                guided_log_probs[:, 2:23] = log_p_gen[:, 2:23] + lam * log_p_cls
            else:
                guided_log_probs = log_p_gen

            probs = F.softmax(guided_log_probs, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, EOS_ID), next_tok)
            tokens = torch.cat([tokens, next_tok], dim=1)

            finished |= next_tok.squeeze(1) == EOS_ID
            if finished.all():
                break

        for row in tokens[:, 1:].cpu().tolist():
            sequences.append(tokens_to_sequence(row))
        remaining -= cur_bs

    return sequences


@torch.no_grad()
def score_family_membership(cls_model, sequences, target_family_idx, dataset_helper, device, batch_size=128):
    """Predict p(y = target_family | x) and argmax accuracy on completed generated sequences."""
    cls_model.eval()
    probs_target = []
    preds_match = []

    valid_seqs = [s for s in sequences if len(s) > 0 and set(s) <= set(AA)]
    if not valid_seqs:
        return 0.0, 0.0

    for start in range(0, len(valid_seqs), batch_size):
        chunk = valid_seqs[start : start + batch_size]
        max_l = min(max(len(s) for s in chunk), 253)
        x = torch.zeros((len(chunk), max_l + 2), dtype=torch.long, device=device)
        eos_positions = []
        for i, s in enumerate(chunk):
            s_trunc = s[:max_l]
            x[i, 0] = BOS_ID
            for j, ch in enumerate(s_trunc):
                x[i, j + 1] = dataset_helper.vocab[ch]
            x[i, len(s_trunc) + 1] = EOS_ID
            eos_positions.append(len(s_trunc) + 1)

        logits = cls_model(x)
        eos_pos_t = torch.tensor(eos_positions, dtype=torch.long, device=device)
        final_logits = logits[torch.arange(len(chunk), device=device), eos_pos_t, :]
        probs = F.softmax(final_logits, dim=-1)
        probs_target.extend(probs[:, target_family_idx].cpu().tolist())
        preds_match.extend((probs.argmax(dim=-1) == target_family_idx).float().cpu().tolist())

    return 100.0 * float(np.mean(preds_match)), float(np.mean(probs_target))


def main():
    parser = argparse.ArgumentParser(description="Run full Phase 3 CFG vs CG evaluation and generate figures.")
    parser.add_argument("--cfg-ckpt", type=str, default="checkpoints/trans_cfg.pt")
    parser.add_argument("--num-samples", type=int, default=128, help="Samples per guidance setting")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 3 evaluation on {device}...")

    train_data = ProteinDataset(str(ROOT / "data/train.csv"))
    val_data = ProteinDataset(str(ROOT / "data/val.csv"))
    test_data = ProteinDataset(str(ROOT / "data/test.csv"))

    # 1. Load Phase 1 generator & Phase 3 CFG model
    gen_model = ensure_phase1_checkpoint(device)
    cfg_model = load_cfg_model(ROOT / args.cfg_ckpt, device)

    # 2. Load/train Phase 2 frozen-backbone noisy predictor AND independent oracle classifier
    cls_proper = train_or_load_noisy_classifier(
        gen_model, train_data, val_data, device, ROOT / "checkpoints/trans_classifier_proper.pt", freeze_backbone=True, epochs=15
    )
    cls_oracle = train_or_load_noisy_classifier(
        gen_model, train_data, val_data, device, ROOT / "checkpoints/eval_oracle_classifier.pt", freeze_backbone=False, epochs=15
    )

    # Also evaluate existing repo trans_classifier_model.pt (random frozen backbone) vs fixed frozen backbone!
    orig_cls_path = ROOT / "trans_classifier_model.pt"
    partial_df_rows = []
    if orig_cls_path.exists():
        cls_orig = Transformer(23, 3, 256, 8, 6, 2048, 256, 0.1).to(device)
        cls_orig.load_state_dict(torch.load(orig_cls_path, map_location=device, weights_only=False))
        acc_orig = evaluate_partial_sequence_accuracy(cls_orig, test_data, device)
        for f, a in acc_orig.items():
            partial_df_rows.append({"model": "Original Phase 2 (random frozen backbone)", "fraction": f, "test_acc": a})

    acc_proper = evaluate_partial_sequence_accuracy(cls_proper, test_data, device)
    for f, a in acc_proper.items():
        partial_df_rows.append({"model": "Fixed Phase 2 (trained frozen backbone)", "fraction": f, "test_acc": a})
    acc_oracle_partial = evaluate_partial_sequence_accuracy(cls_oracle, test_data, device)
    for f, a in acc_oracle_partial.items():
        partial_df_rows.append({"model": "End-to-end Oracle Classifier", "fraction": f, "test_acc": a})

    out_dir = ROOT / "results/phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_df = pd.DataFrame(partial_df_rows)
    partial_df.to_csv(out_dir / "partial_sequence_accuracy.csv", index=False)
    print("\nPartial-sequence test accuracy:")
    print(partial_df.pivot(index="fraction", columns="model", values="test_acc").to_string(float_format=lambda v: f"{v:.1f}%"))

    # 3. Reference sequences and per-family held-out 3-mer distributions
    train_ref = read_reference(ROOT / "data/train.csv")
    test_df = pd.read_csv(ROOT / "data/test.csv")
    fam_3mer_ref = {
        fam: kmer_distribution(test_df[test_df["family"] == fam]["sequence"].tolist(), 3)
        for fam in FAMILIES
    }

    # Matched-size controls
    test_seqs = read_reference(ROOT / "data/test.csv")
    ctrl_real, ctrl_shuf = controls(test_seqs, n=args.num_samples, seed=0)
    write_sequences(ROOT / "results/sequences/control_real_p3.csv", ctrl_real)
    write_sequences(ROOT / "results/sequences/control_shuffled_p3.csv", ctrl_shuf)

    # 4. Generate CFG across ALL 3 families and w values, plus CG across matching lambda = 1 + w on all 3 families!
    w_values = [-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0]  # lambda = 1 + w -> [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    lam_values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    all_cfg_rows = []
    all_cg_rows = []
    summary_records = []

    # Score controls first
    for ctrl_name, ctrl_rows in [("control_real", ctrl_real), ("control_shuffled", ctrl_shuf)]:
        df_c = pd.DataFrame(ctrl_rows)
        df_c["setting"] = ctrl_name
        sm = sequence_metrics(df_c, train_ref)
        valid_s = sm[sm["valid"]]["sequence"].tolist()
        s_met = set_metrics(valid_s, train_ref)
        summary_records.append(
            {
                "method": "Control",
                "family": "All",
                "w": np.nan,
                "lambda_eq": np.nan,
                "n": len(sm),
                "frac_valid": float(sm["valid"].mean()),
                "frac_unique": float(sm["is_unique"].mean()),
                "nearest_identity_median": float(sm[sm["valid"]]["nearest_identity"].median()),
                "mean_entropy_bits": float(np.mean([entropy_bits(s) for s in valid_s])),
                "mean_longest_run": float(np.mean([longest_run(s) for s in valid_s])),
                "js_3mer_train": s_met["js_divergence_3mer"],
                "js_3mer_target_fam": np.nan,
                "guiding_cls_acc": np.nan,
                "guiding_cls_prob": np.nan,
                "oracle_cls_acc": np.nan,
                "oracle_cls_prob": np.nan,
                "seqs_per_sec": np.nan,
            }
        )

    print(f"\nSampling CFG ({len(FAMILIES)} families x {len(w_values)} w values x {args.num_samples} seqs)...")
    for fam_idx, fam_name in enumerate(FAMILIES):
        for w in w_values:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            seqs = generate_cfg_batch(cfg_model, args.num_samples, fam_idx, w=w, max_len=128, batch_size=64)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            setting = f"cfg_{fam_name}_w{w:g}"
            for s in seqs:
                all_cfg_rows.append({"setting": setting, "family": fam_name, "w": w, "lambda_eq": 1.0 + w, "sequence": s})

            df_s = pd.DataFrame({"setting": setting, "sequence": seqs})
            sm = sequence_metrics(df_s, train_ref)
            valid_s = sm[sm["valid"]]["sequence"].tolist()
            js_train = set_metrics(valid_s, train_ref)["js_divergence_3mer"] if valid_s else np.nan
            js_fam = js_divergence(kmer_distribution(valid_s, 3), fam_3mer_ref[fam_name]) if valid_s else np.nan

            g_acc, g_prob = score_family_membership(cls_proper, seqs, fam_idx, train_data, device)
            o_acc, o_prob = score_family_membership(cls_oracle, seqs, fam_idx, train_data, device)

            summary_records.append(
                {
                    "method": "CFG",
                    "family": fam_name,
                    "w": w,
                    "lambda_eq": 1.0 + w,
                    "n": len(seqs),
                    "frac_valid": float(sm["valid"].mean()),
                    "frac_unique": float(sm["is_unique"].mean()),
                    "nearest_identity_median": float(sm[sm["valid"]]["nearest_identity"].median()) if valid_s else np.nan,
                    "mean_entropy_bits": float(np.mean([entropy_bits(s) for s in valid_s])) if valid_s else np.nan,
                    "mean_longest_run": float(np.mean([longest_run(s) for s in valid_s])) if valid_s else np.nan,
                    "js_3mer_train": js_train,
                    "js_3mer_target_fam": js_fam,
                    "guiding_cls_acc": g_acc,
                    "guiding_cls_prob": g_prob,
                    "oracle_cls_acc": o_acc,
                    "oracle_cls_prob": o_prob,
                    "seqs_per_sec": len(seqs) / max(elapsed, 1e-6),
                }
            )
            print(
                f"  [CFG] {fam_name:4s} w={w:4.1f} (lam={1+w:3.1f}) | valid={sm['valid'].mean():.2f} "
                f"uniq={sm['is_unique'].mean():.2f} id={summary_records[-1]['nearest_identity_median']:.3f} | "
                f"P2-cls={g_acc:5.1f}% Oracle={o_acc:5.1f}% | {len(seqs)/elapsed:5.1f} seq/s",
                flush=True,
            )

    print(f"\nSampling CG ({len(FAMILIES)} families x {len(lam_values)} lambda values x {args.num_samples} seqs)...")
    for fam_idx, fam_name in enumerate(FAMILIES):
        for lam in lam_values:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            seqs = generate_cg_batch(gen_model, cls_proper, args.num_samples, fam_idx, lam=lam, max_len=128, batch_size=32)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            setting = f"cg_{fam_name}_lam{lam:g}"
            for s in seqs:
                all_cg_rows.append({"setting": setting, "family": fam_name, "lambda_eq": lam, "sequence": s})

            df_s = pd.DataFrame({"setting": setting, "sequence": seqs})
            sm = sequence_metrics(df_s, train_ref)
            valid_s = sm[sm["valid"]]["sequence"].tolist()
            js_train = set_metrics(valid_s, train_ref)["js_divergence_3mer"] if valid_s else np.nan
            js_fam = js_divergence(kmer_distribution(valid_s, 3), fam_3mer_ref[fam_name]) if valid_s else np.nan

            g_acc, g_prob = score_family_membership(cls_proper, seqs, fam_idx, train_data, device)
            o_acc, o_prob = score_family_membership(cls_oracle, seqs, fam_idx, train_data, device)

            summary_records.append(
                {
                    "method": "CG",
                    "family": fam_name,
                    "w": lam - 1.0,
                    "lambda_eq": lam,
                    "n": len(seqs),
                    "frac_valid": float(sm["valid"].mean()),
                    "frac_unique": float(sm["is_unique"].mean()),
                    "nearest_identity_median": float(sm[sm["valid"]]["nearest_identity"].median()) if valid_s else np.nan,
                    "mean_entropy_bits": float(np.mean([entropy_bits(s) for s in valid_s])) if valid_s else np.nan,
                    "mean_longest_run": float(np.mean([longest_run(s) for s in valid_s])) if valid_s else np.nan,
                    "js_3mer_train": js_train,
                    "js_3mer_target_fam": js_fam,
                    "guiding_cls_acc": g_acc,
                    "guiding_cls_prob": g_prob,
                    "oracle_cls_acc": o_acc,
                    "oracle_cls_prob": o_prob,
                    "seqs_per_sec": len(seqs) / max(elapsed, 1e-6),
                }
            )
            print(
                f"  [CG ] {fam_name:4s} lam={lam:3.1f}         | valid={sm['valid'].mean():.2f} "
                f"uniq={sm['is_unique'].mean():.2f} id={summary_records[-1]['nearest_identity_median']:.3f} | "
                f"P2-cls={g_acc:5.1f}% Oracle={o_acc:5.1f}% | {len(seqs)/elapsed:5.1f} seq/s",
                flush=True,
            )

    # Save sequence CSVs compatible with `eval/eval.py`
    pd.DataFrame(all_cfg_rows).to_csv(ROOT / "results/sequences/cfg_sweep.csv", index=False)
    pd.DataFrame(all_cg_rows).to_csv(ROOT / "results/sequences/cg_sweep.csv", index=False)

    # Also save representative single-setting CSVs for `hpc/eval.sh` (--fold with ESMFold)
    for w_rep in [-1.0, 0.0, 1.0, 2.0, 5.0]:
        sub = [r["sequence"] for r in all_cfg_rows if r["family"] == "HPr" and r["w"] == w_rep]
        pd.DataFrame({"sequence": sub}).to_csv(ROOT / f"results/sequences/cfg_HPr_w{w_rep:g}.csv", index=False)
    for lam_rep in [0.0, 1.0, 2.0, 4.0]:
        sub = [r["sequence"] for r in all_cg_rows if r["family"] == "HPr" and r["lambda_eq"] == lam_rep]
        pd.DataFrame({"sequence": sub}).to_csv(ROOT / f"results/sequences/cg_HPr_lam{lam_rep:g}.csv", index=False)

    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(out_dir / "guidance_summary.csv", index=False)
    print(f"\nSaved full guidance metrics table to {out_dir / 'guidance_summary.csv'}")

    make_plots(summary_df, partial_df, out_dir)


def make_plots(summary_df, partial_df, out_dir):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Training curves if history exists
    hist_path = ROOT / "checkpoints/trans_cfg_history.csv"
    if hist_path.exists():
        hist = pd.read_csv(hist_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].plot(hist["epoch"], hist["train_loss"], label="Train (p_drop=0.15)", lw=2)
        axes[0].plot(hist["epoch"], hist["val_cond_loss"], label="Val Conditional p(x|y)", lw=2)
        axes[0].plot(hist["epoch"], hist["val_uncond_loss"], label="Val Unconditional p(x|null)", lw=2, ls="--")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss (nats)")
        axes[0].set_title("CFG Transformer Training & Validation Loss")
        axes[0].legend()

        axes[1].plot(hist["epoch"], hist["val_cond_acc"], label="Val Conditional Acc", lw=2, color="tab:orange")
        axes[1].plot(hist["epoch"], hist["val_uncond_acc"], label="Val Unconditional Acc", lw=2, ls="--", color="tab:green")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Next-Residue Accuracy (%)")
        axes[1].set_title("Conditional vs Unconditional Validation Accuracy")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(out_dir / "cfg_training_curves.png", dpi=180)
        plt.close(fig)

    # 2. Main CFG vs CG Comparison (averaged across the 3 protein families)
    cfg_avg = summary_df[summary_df["method"] == "CFG"].groupby("lambda_eq", as_index=False).mean(numeric_only=True)
    cg_avg = summary_df[summary_df["method"] == "CG"].groupby("lambda_eq", as_index=False).mean(numeric_only=True)
    real_row = summary_df[summary_df["method"] == "Control"].iloc[0]
    shuf_row = summary_df[summary_df["method"] == "Control"].iloc[1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel A: Target family membership + Predictor Circularity (Guiding Cls vs Independent Oracle)
    ax = axes[0, 0]
    ax.plot(cfg_avg["lambda_eq"], cfg_avg["oracle_cls_acc"], "o-", lw=2.2, color="tab:blue", label="CFG (Independent Oracle)")
    ax.plot(cfg_avg["lambda_eq"], cfg_avg["guiding_cls_acc"], "o--", lw=1.6, color="tab:cyan", label="CFG (Phase 2 Predictor)")
    ax.plot(cg_avg["lambda_eq"], cg_avg["oracle_cls_acc"], "s-", lw=2.2, color="tab:red", label="CG (Independent Oracle)")
    ax.plot(cg_avg["lambda_eq"], cg_avg["guiding_cls_acc"], "s--", lw=1.6, color="tab:orange", label="CG (Same Guiding Predictor!)")
    ax.axhline(33.33, color="gray", ls=":", label="Random family chance (33.3%)")
    ax.set_xlabel("Effective Guidance Strength $\\lambda = 1 + w$")
    ax.set_ylabel("Predicted Target-Family Membership (%)")
    ax.set_title("A. Target-Family Steering & Predictor Circularity")
    ax.set_ylim(20, 103)
    ax.legend(fontsize=8.5)

    # Panel B: 3-mer JSD to Target Family (lower = closer to real target-family motif distribution)
    ax = axes[0, 1]
    ax.plot(cfg_avg["lambda_eq"], cfg_avg["js_3mer_target_fam"], "o-", lw=2.2, color="tab:blue", label="CFG (Phase 3)")
    ax.plot(cg_avg["lambda_eq"], cg_avg["js_3mer_target_fam"], "s-", lw=2.2, color="tab:red", label="Classifier Guidance (Phase 2)")
    ax.set_xlabel("Effective Guidance Strength $\\lambda = 1 + w$")
    ax.set_ylabel("3-mer JS Divergence to Held-out Target Family (bits) $\\downarrow$")
    ax.set_title("B. Distributional Match to Target Family (3-mer JSD)")
    ax.legend()

    # Panel C: Nearest Training Sequence Identity (Novelty vs Memorization/Collapse)
    ax = axes[1, 0]
    ax.plot(cfg_avg["lambda_eq"], cfg_avg["nearest_identity_median"], "o-", lw=2.2, color="tab:blue", label="CFG (Phase 3)")
    ax.plot(cg_avg["lambda_eq"], cg_avg["nearest_identity_median"], "s-", lw=2.2, color="tab:red", label="Classifier Guidance (Phase 2)")
    ax.axhline(real_row["nearest_identity_median"], color="tab:green", ls="--", label=f"Control: Real Test ({real_row['nearest_identity_median']:.2f})")
    ax.axhline(shuf_row["nearest_identity_median"], color="gray", ls=":", label=f"Control: Shuffled ({shuf_row['nearest_identity_median']:.2f})")
    ax.set_xlabel("Effective Guidance Strength $\\lambda = 1 + w$")
    ax.set_ylabel("Median Nearest Training Identity")
    ax.set_title("C. Sequence Novelty vs Guidance Strength")
    ax.legend(fontsize=8.5)

    # Panel D: Trade-off Curve (Sequence Entropy & Uniqueness / Plausibility vs Target Membership)
    ax = axes[1, 1]
    ax.plot(cfg_avg["mean_entropy_bits"], cfg_avg["oracle_cls_acc"], "o-", lw=2.2, color="tab:blue", label="CFG trajectory ($w=-1 \\to 5$)")
    for _, r in cfg_avg.iterrows():
        ax.annotate(f"w={r['w']:g}", (r["mean_entropy_bits"], r["oracle_cls_acc"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.plot(cg_avg["mean_entropy_bits"], cg_avg["oracle_cls_acc"], "s-", lw=2.2, color="tab:red", label="CG trajectory ($\\lambda=0 \\to 6$)")
    for _, r in cg_avg.iterrows():
        ax.annotate(f"$\\lambda$={r['lambda_eq']:g}", (r["mean_entropy_bits"], r["oracle_cls_acc"]), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.axvline(real_row["mean_entropy_bits"], color="tab:green", ls="--", label=f"Real Proteins Entropy ({real_row['mean_entropy_bits']:.2f} bits)")
    ax.set_xlabel("Mean Sequence Shannon Entropy (bits)")
    ax.set_ylabel("Target-Family Membership (Oracle %)")
    ax.set_title("D. Guidance Trade-off: Composition Diversity vs Target Fidelity")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "guidance_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Per-family CFG Breakdown
    cfg_df = summary_df[summary_df["method"] == "CFG"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = {"AcyP": "tab:purple", "HPr": "tab:blue", "HU": "tab:green"}
    for fam in FAMILIES:
        sub = cfg_df[cfg_df["family"] == fam].sort_values("w")
        axes[0].plot(sub["w"], sub["oracle_cls_acc"], "o-", lw=2, color=colors[fam], label=fam)
        axes[1].plot(sub["w"], sub["nearest_identity_median"], "o-", lw=2, color=colors[fam], label=fam)
        axes[2].plot(sub["w"], sub["frac_unique"] * 100.0, "o-", lw=2, color=colors[fam], label=fam)

    axes[0].set_title("CFG Target-Family Membership by Family")
    axes[0].set_xlabel("CFG Weight $w$ ($w=-1$: uncond, $w=0$: cond)")
    axes[0].set_ylabel("Oracle Target-Family Accuracy (%)")
    axes[0].legend()

    axes[1].axhline(real_row["nearest_identity_median"], color="black", ls="--", alpha=0.6, label="Real Test")
    axes[1].axhline(shuf_row["nearest_identity_median"], color="gray", ls=":", alpha=0.8, label="Shuffled")
    axes[1].set_title("CFG Median Nearest Identity by Family")
    axes[1].set_xlabel("CFG Weight $w$")
    axes[1].set_ylabel("Median Nearest Identity to Train")
    axes[1].legend(fontsize=8.5)

    axes[2].set_title("CFG Sample Uniqueness (%) by Family")
    axes[2].set_xlabel("CFG Weight $w$")
    axes[2].set_ylabel("Unique Sequences in Set (%)")
    axes[2].set_ylim(0, 105)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "per_family_cfg.png", dpi=180)
    plt.close(fig)

    # 4. Partial-sequence noisy predictor plot
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for model_name, grp in partial_df.groupby("model"):
        grp = grp.sort_values("fraction")
        ax.plot(grp["fraction"] * 100.0, grp["test_acc"], "o-", lw=2, label=model_name)
    ax.axhline(33.33, color="gray", ls=":", label="Random chance (33.3%)")
    ax.set_xlabel("Observed Sequence Prefix (%)")
    ax.set_ylabel("Family Classification Accuracy on Test Split (%)")
    ax.set_title("Noisy Predictor Accuracy vs Observed Sequence Context")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "partial_seq_classifier.png", dpi=180)
    plt.close(fig)
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
