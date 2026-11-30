import argparse
import math
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from protgen.data.make_data import AA, FAMILIES
from protgen.models.transformer import ConditionalTransformer

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2


def load_cfg_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cfg = ckpt.get("config", {})
        model = ConditionalTransformer(
            src_vocab_size=cfg.get("src_vocab_size", 23),
            tgt_vocab_size=cfg.get("tgt_vocab_size", 23),
            num_classes=cfg.get("num_classes", 3),
            d_model=cfg.get("d_model", 256),
            num_heads=cfg.get("num_heads", 8),
            num_layers=cfg.get("num_layers", 6),
            d_ff=cfg.get("d_ff", 2048),
            max_seq_length=cfg.get("max_seq_length", 256),
            dropout=cfg.get("dropout", 0.1),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = ConditionalTransformer().to(device)
        model.load_state_dict(ckpt)
    model.eval()
    return model


def tokens_to_sequence(token_row):
    """Convert a 1D iterable of token ids into an amino-acid string, stopping at <EOS>."""
    residues = []
    for tok in token_row:
        tok = int(tok)
        if tok == EOS_ID:
            break
        if tok >= 3:
            residues.append(AA[tok - 3])
    return "".join(residues)


@torch.no_grad()
def generate_cfg_batch(model, num_samples, family_idx, w=1.0, max_len=128, batch_size=64, temperature=1.0):
    """Generate protein sequences with Classifier-Free Guidance (Eq. 12):
        log p_tilde(x_i | x_<i, y) = (1 + w) log p(x_i | x_<i, y) - w log p(x_i | x_<i, null)

    Note:
        - w = -1.0 recovers pure unconditional sampling p(x_i | x_<i, null) (lambda = 0)
        - w =  0.0 recovers pure conditional sampling p(x_i | x_<i, y)     (lambda = 1)
        - w >  0.0 extrapolates towards target family y                     (lambda = 1 + w > 1)
    """
    device = next(model.parameters()).device
    sequences = []

    remaining = num_samples
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        tokens = torch.full((cur_bs, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(cur_bs, dtype=torch.bool, device=device)

        for _ in range(max_len):
            guided_log_probs = model.cfg_log_probs(tokens, family_idx, w=w)
            if temperature != 1.0:
                guided_log_probs = guided_log_probs / temperature

            # Forbid sampling <PAD> (0) and <BOS> (1)
            guided_log_probs[:, PAD_ID] = -math.inf
            guided_log_probs[:, BOS_ID] = -math.inf

            probs = F.softmax(guided_log_probs, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)  # (cur_bs, 1)

            # Keep padding <EOS> on already-finished sequences
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, EOS_ID), next_tok)
            tokens = torch.cat([tokens, next_tok], dim=1)

            finished |= next_tok.squeeze(1) == EOS_ID
            if finished.all():
                break

        for row in tokens[:, 1:].cpu().tolist():
            sequences.append(tokens_to_sequence(row))

        remaining -= cur_bs

    return sequences


def parse_family(fam_arg):
    if fam_arg.isdigit():
        idx = int(fam_arg)
        if 0 <= idx < len(FAMILIES):
            return idx, FAMILIES[idx]
    for idx, name in enumerate(FAMILIES):
        if name.lower() == fam_arg.lower():
            return idx, name
    raise ValueError(f"Unknown family '{fam_arg}'. Choose from {FAMILIES} or 0..{len(FAMILIES)-1}.")


def main():
    parser = argparse.ArgumentParser(description="Sample sequences with Classifier-Free Guidance (Phase 3).")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/trans_cfg.pt")
    parser.add_argument("--family", type=str, default="HPr", help="Target family name (AcyP, HPr, HU) or index (0, 1, 2)")
    parser.add_argument("--w", type=float, default=1.0, help="CFG guidance weight w (lambda = 1 + w; w=-1 is unguided, w=0 is conditional)")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Output CSV path (default: results/sequences/cfg_<family>_w<w>.csv)")
    parser.add_argument("--sweep", action="store_true", help="Run full guidance sweep across w values and families")
    parser.add_argument(
        "--w-values",
        type=float,
        nargs="+",
        default=[-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
        help="Guidance weights w to evaluate when --sweep is passed",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_cfg_model(args.checkpoint, device)

    if args.sweep:
        rows = []
        for fam_idx, fam_name in enumerate(FAMILIES):
            for w in args.w_values:
                setting = f"cfg_{fam_name}_w{w:g}"
                seqs = generate_cfg_batch(
                    model,
                    num_samples=args.num_samples,
                    family_idx=fam_idx,
                    w=w,
                    max_len=args.max_len,
                    batch_size=args.batch_size,
                    temperature=args.temperature,
                )
                for s in seqs:
                    rows.append({"setting": setting, "family": fam_name, "w": w, "lambda_eq": 1.0 + w, "sequence": s})
                print(f"Generated {len(seqs)} sequences for {setting}")

        out_path = Path(args.out or "results/sequences/cfg_sweep.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"Saved sweep ({len(rows)} total sequences) to {out_path}")
    else:
        fam_idx, fam_name = parse_family(args.family)
        seqs = generate_cfg_batch(
            model,
            num_samples=args.num_samples,
            family_idx=fam_idx,
            w=args.w,
            max_len=args.max_len,
            batch_size=args.batch_size,
            temperature=args.temperature,
        )
        out_path = Path(args.out or f"results/sequences/cfg_{fam_name}_w{args.w:g}.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"sequence": seqs}).to_csv(out_path, index=False)
        print(f"Saved {len(seqs)} sequences (family={fam_name}, w={args.w}) to {out_path}")


if __name__ == "__main__":
    main()
