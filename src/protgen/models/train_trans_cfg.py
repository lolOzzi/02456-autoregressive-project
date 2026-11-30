import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.transformer import ConditionalTransformer


@torch.no_grad()
def evaluate(model, loader, criterion, device, unconditional=False):
    model.eval()
    loss_sum, token_correct, token_total = 0.0, 0, 0
    for x, x_shifted, y, _ in loader:
        x = x.to(device)
        target = x_shifted.to(device)
        y_in = None if unconditional else y.to(device)

        logits = model(x, y_in)
        valid = target != IGNORE_INDEX
        n_valid = valid.sum().item()

        loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
        loss_sum += loss.item() * n_valid

        preds = logits.argmax(dim=-1)
        token_correct += (preds[valid] == target[valid]).sum().item()
        token_total += n_valid

    avg_loss = loss_sum / max(token_total, 1)
    acc = 100.0 * token_correct / max(token_total, 1)
    return avg_loss, math.exp(avg_loss), acc


def main():
    parser = argparse.ArgumentParser(description="Train ConditionalTransformer with label dropout for CFG (Phase 3).")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--p-drop", type=float, default=0.15, help="Label dropout probability for unconditional training")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="checkpoints/trans_cfg.pt")
    parser.add_argument("--history", type=str, default="checkpoints/trans_cfg_history.csv")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_data = ProteinDataset("data/train.csv")
    val_data = ProteinDataset("data/val.csv")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    model = ConditionalTransformer(
        src_vocab_size=train_data.vocab_size,
        tgt_vocab_size=train_data.vocab_size,
        num_classes=len(train_data.fam_to_idx),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        max_seq_length=args.max_seq_length,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ConditionalTransformer parameters: {n_params:,} | p_drop={args.p_drop}")

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_tokens = 0.0, 0, 0

        for x, x_shifted, y, _ in train_loader:
            x = x.to(device)
            target = x_shifted.to(device)
            y = y.to(device)

            # Classifier-free guidance training: drop class label to null_label with probability p_drop
            drop_mask = torch.rand(y.size(0), device=device) < args.p_drop
            y_in = y.masked_fill(drop_mask, model.null_label)

            optimizer.zero_grad()
            logits = model(x, y_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            valid = target != IGNORE_INDEX
            n_valid = valid.sum().item()
            train_loss_sum += loss.item() * n_valid
            train_correct += (logits.argmax(dim=-1)[valid] == target[valid]).sum().item()
            train_tokens += n_valid

        train_loss = train_loss_sum / max(train_tokens, 1)
        train_ppl = math.exp(train_loss)
        train_acc = 100.0 * train_correct / max(train_tokens, 1)

        val_cond_loss, val_cond_ppl, val_cond_acc = evaluate(model, val_loader, criterion, device, unconditional=False)
        val_uncond_loss, val_uncond_ppl, val_uncond_acc = evaluate(
            model, val_loader, criterion, device, unconditional=True
        )

        # Combined validation objective weighted like training (1 - p_drop) cond + p_drop uncond
        val_combined = (1.0 - args.p_drop) * val_cond_loss + args.p_drop * val_uncond_loss
        saved_marker = ""
        if val_combined < best_val_loss:
            best_val_loss = val_combined
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "src_vocab_size": train_data.vocab_size,
                        "tgt_vocab_size": train_data.vocab_size,
                        "num_classes": len(train_data.fam_to_idx),
                        "d_model": args.d_model,
                        "num_heads": args.num_heads,
                        "num_layers": args.num_layers,
                        "d_ff": args.d_ff,
                        "max_seq_length": args.max_seq_length,
                        "dropout": args.dropout,
                        "p_drop": args.p_drop,
                    },
                    "epoch": epoch,
                    "val_cond_loss": val_cond_loss,
                    "val_uncond_loss": val_uncond_loss,
                },
                out_path,
            )
            saved_marker = " *"

        print(
            f"epoch {epoch:02d} | train loss {train_loss:.4f} (acc {train_acc:.2f}%) | "
            f"val cond {val_cond_loss:.4f} (ppl {val_cond_ppl:.2f}, acc {val_cond_acc:.2f}%) | "
            f"val uncond {val_uncond_loss:.4f} (ppl {val_uncond_ppl:.2f}, acc {val_uncond_acc:.2f}%){saved_marker}",
            flush=True,
        )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_ppl": train_ppl,
                "train_acc": train_acc,
                "val_cond_loss": val_cond_loss,
                "val_cond_ppl": val_cond_ppl,
                "val_cond_acc": val_cond_acc,
                "val_uncond_loss": val_uncond_loss,
                "val_uncond_ppl": val_uncond_ppl,
                "val_uncond_acc": val_uncond_acc,
            }
        )

    with open(hist_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    print(f"Best checkpoint saved to {out_path} (combined val loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()
