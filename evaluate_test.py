import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from src.data import get_fashion_mnist_loaders
from src.model import StandardMLP
from src.utils import get_device, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate best checkpoints on Test Set & aggregate multi-seed runs")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--exps",
        nargs="*",
        default=None,
        help="نام پوشه آزمایش‌های خاص برای ارزیابی (اگر خالی باشد، همه پوشه‌های دارای best_model.pt ارزیابی می‌شوند)",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs

    return total_loss / total, correct / total


def make_group_key(cfg_args: dict) -> str:
    """ایجاد کلید یکتا برای گروه‌بندی اجراهایی که فقط در seed تفاوت دارند."""
    opt = cfg_args.get("optimizer", "sgd")
    sched = cfg_args.get("scheduler", "fixed")
    lr = cfg_args.get("lr", 0.01)
    key = f"{opt}_{sched}_lr{lr}"
    if sched == "step":
        key += f"_s{cfg_args.get('step_size')}_g{cfg_args.get('gamma')}"
    elif sched == "plateau":
        key += f"_p{cfg_args.get('patience')}_f{cfg_args.get('factor')}"
    elif sched == "warmup_cosine":
        key += f"_w{cfg_args.get('warmup_epochs')}"
    return key


def main():
    args = parse_args()
    device = get_device()
    criterion = nn.CrossEntropyLoss()

    
    _, _, test_loader, data_meta = get_fashion_mnist_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        split_seed=args.split_seed,
    )
    print(f"[INFO] Device: {device} | Test Set Size: {data_meta['test_size']}")

    
    if args.exps:
        exp_names = args.exps
    else:
        exp_names = sorted(
            d for d in os.listdir(args.results_dir)
            if os.path.isdir(os.path.join(args.results_dir, d))
        )

    per_run_results = []
    grouped = defaultdict(list)

    for exp_name in exp_names:
        exp_dir = os.path.join(args.results_dir, exp_name)
        ckpt_path = os.path.join(exp_dir, "best_model.pt")
        cfg_path = os.path.join(exp_dir, "config.json")

        if not (os.path.exists(ckpt_path) and os.path.exists(cfg_path)):
            continue

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        cfg_args = cfg.get("args", {})
        dropout = cfg_args.get("dropout", 0.0)

        model = StandardMLP(dropout=dropout).to(device)
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)

        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        row = {
            "exp_name": exp_name,
            "group": make_group_key(cfg_args),
            "optimizer": cfg_args.get("optimizer"),
            "scheduler": cfg_args.get("scheduler"),
            "lr": cfg_args.get("lr"),
            "seed": cfg_args.get("seed"),
            "best_epoch": cfg.get("best_epoch"),
            "best_val_loss": cfg.get("best_val_loss"),
            "best_val_acc": cfg.get("best_val_acc"),
            "test_loss": round(test_loss, 6),
            "test_acc": round(test_acc, 6),
        }
        per_run_results.append(row)
        grouped[row["group"]].append(row)

        print(
            f"[EVAL] {exp_name:<40} | Val Loss: {row['best_val_loss']:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%"
        )

    if not per_run_results:
        print("[WARN] هیچ پوشه‌ای با فایل best_model.pt و config.json پیدا نشد.")
        return

    
    per_run_csv = os.path.join(args.results_dir, "test_results_per_run.csv")
    with open(per_run_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_run_results[0].keys()))
        writer.writeheader()
        writer.writerows(per_run_results)

    
    summary_rows = []
    for group_name, runs in sorted(grouped.items()):
        seeds = [r["seed"] for r in runs]
        val_losses = [r["best_val_loss"] for r in runs]
        val_accs = [r["best_val_acc"] * 100 for r in runs]
        test_losses = [r["test_loss"] for r in runs]
        test_accs = [r["test_acc"] * 100 for r in runs]

        summary_rows.append({
            "config_group": group_name,
            "num_seeds": len(runs),
            "seeds": ",".join(map(str, sorted(seeds))),
            "val_loss_mean": round(float(np.mean(val_losses)), 4),
            "val_loss_std": round(float(np.std(val_losses, ddof=1)) if len(runs) > 1 else 0.0, 4),
            "val_acc_mean_%": round(float(np.mean(val_accs)), 2),
            "val_acc_std_%": round(float(np.std(val_accs, ddof=1)) if len(runs) > 1 else 0.0, 2),
            "test_loss_mean": round(float(np.mean(test_losses)), 4),
            "test_loss_std": round(float(np.std(test_losses, ddof=1)) if len(runs) > 1 else 0.0, 4),
            "test_acc_mean_%": round(float(np.mean(test_accs)), 2),
            "test_acc_std_%": round(float(np.std(test_accs, ddof=1)) if len(runs) > 1 else 0.0, 2),
        })

    # مرتب‌سازی بر اساس کمترین Test Loss
    summary_rows.sort(key=lambda x: x["test_loss_mean"])

    summary_csv = os.path.join(args.results_dir, "test_results_summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    save_json({"per_run": per_run_results, "summary": summary_rows}, os.path.join(args.results_dir, "test_results.json"))

   
    print("\n### Final Test Set Evaluation (Mean ± Std)\n")
    print("| Config | Seeds | Val Loss | Test Loss | Test Acc (%) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for s in summary_rows:
        print(
            f"| `{s['config_group']}` | {s['seeds']} | "
            f"{s['val_loss_mean']:.4f} ± {s['val_loss_std']:.4f} | "
            f"{s['test_loss_mean']:.4f} ± {s['test_loss_std']:.4f} | "
            f"**{s['test_acc_mean_%']:.2f} ± {s['test_acc_std_%']:.2f}** |"
        )

    print(f"\n[DONE] Saved per-run CSV to: {per_run_csv}")
    print(f"[DONE] Saved summary CSV to: {summary_csv}")


if __name__ == "__main__":
    main()