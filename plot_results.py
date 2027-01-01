import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate logs, plot Learning Curves & LR Schedules, and build summary table")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--plots-dir", type=str, default="./results/plots")
    parser.add_argument("--seed", type=int, default=42, help="Seed اصلی برای نمودارهای مقایسه‌ای")
    return parser.parse_args()


def load_experiments(results_dir: str):
    experiments = []
    for name in sorted(os.listdir(results_dir)):
        exp_dir = os.path.join(results_dir, name)
        csv_path = os.path.join(exp_dir, "metrics.csv")
        cfg_path = os.path.join(exp_dir, "config.json")

        if not (os.path.isdir(exp_dir) and os.path.exists(csv_path) and os.path.exists(cfg_path)):
            continue

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        df = pd.read_csv(csv_path)

        experiments.append({
            "exp_name": name,
            "cfg": cfg,
            "args": cfg.get("args", {}),
            "df": df,
        })
    return experiments


def build_summary_table(experiments, out_dir: str):
    rows = []
    for exp in experiments:
        a = exp["args"]
        df = exp["df"]
        rows.append({
            "exp_name": exp["exp_name"],
            "optimizer": a.get("optimizer"),
            "scheduler": a.get("scheduler"),
            "lr": a.get("lr"),
            "seed": a.get("seed"),
            "best_epoch": exp["cfg"].get("best_epoch"),
            "best_val_loss": exp["cfg"].get("best_val_loss"),
            "best_val_acc_%": round(exp["cfg"].get("best_val_acc", 0.0) * 100, 2),
            "final_train_loss": round(float(df["train_loss"].iloc[-1]), 4),
            "final_val_loss": round(float(df["val_loss"].iloc[-1]), 4),
            "total_time_s": round(float(df["epoch_time"].sum()), 1),
        })

    table_df = pd.DataFrame(rows).sort_values(by="best_val_loss", ascending=True)
    csv_out = os.path.join(out_dir, "all_experiments_table.csv")
    md_out = os.path.join(out_dir, "all_experiments_table.md")

    table_df.to_csv(csv_out, index=False, encoding="utf-8")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(table_df.to_markdown(index=False))

    print(f"[DONE] Quantitative table saved to: {csv_out} & {md_out}")
    return table_df


def plot_lr_schedules(best_per_method, out_dir: str):
    plt.figure(figsize=(9, 5))
    for label, exp in best_per_method.items():
        df = exp["df"]
        plt.plot(df["epoch"], df["lr"], marker="o", markersize=3, linewidth=2, label=f"{label} (init={exp['args'].get('lr')})")

    plt.title("Learning Rate Schedule Across Epochs (Best Config per Method)", fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate (Log Scale)")
    plt.yscale("log")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, "lr_schedules.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[DONE] Saved LR schedule plot: {out_path}")


def plot_best_comparison(best_per_method, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    metrics = [
        ("train_loss", "Train Loss", axes[0, 0]),
        ("val_loss", "Validation Loss", axes[0, 1]),
        ("train_acc", "Train Accuracy", axes[1, 0]),
        ("val_acc", "Validation Accuracy", axes[1, 1]),
    ]

    for col, title, ax in metrics:
        for label, exp in best_per_method.items():
            df = exp["df"]
            y = df[col] * 100 if "acc" in col else df[col]
            ax.plot(df["epoch"], y, linewidth=2, label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)" if "acc" in col else "Loss")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9)

    fig.suptitle("Learning Curves Comparison (Best Configuration per Method)", fontsize=14, y=0.98)
    plt.tight_layout()

    out_path = os.path.join(out_dir, "best_schedulers_comparison.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[DONE] Saved best comparison plot: {out_path}")


def plot_per_method_groups(experiments, out_dir: str, target_seed: int):
    groups = defaultdict(list)
    for exp in experiments:
        if exp["args"].get("seed") != target_seed:
            continue
        key = f"{exp['args'].get('optimizer')}_{exp['args'].get('scheduler')}"
        groups[key].append(exp)

    for key, exps in groups.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for exp in sorted(exps, key=lambda x: x["args"].get("lr", 0), reverse=True):
            df = exp["df"]
            label = exp["exp_name"].replace(f"_seed{target_seed}", "")
            axes[0].plot(df["epoch"], df["val_loss"], linewidth=1.8, label=label)
            axes[1].plot(df["epoch"], df["val_acc"] * 100, linewidth=1.8, label=label)

        axes[0].set_title(f"{key} - Validation Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=8)

        axes[1].set_title(f"{key} - Validation Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"curves_{key}.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"[DONE] Saved group plot: {out_path}")


def main():
    args = parse_args()
    os.makedirs(args.plots_dir, exist_ok=True)

    experiments = load_experiments(args.results_dir)
    if not experiments:
        print("[WARN] هیچ آزمایشی در پوشه results پیدا نشد.")
        return

    build_summary_table(experiments, args.plots_dir)

   
    best_per_method = {}
    for exp in experiments:
        if exp["args"].get("seed") != args.seed:
            continue
        method_key = f"{exp['args'].get('optimizer')}_{exp['args'].get('scheduler')}"
        val_loss = exp["cfg"].get("best_val_loss", float("inf"))
        if method_key not in best_per_method or val_loss < best_per_method[method_key]["cfg"].get("best_val_loss", float("inf")):
            best_per_method[method_key] = exp

    if best_per_method:
        plot_lr_schedules(best_per_method, args.plots_dir)
        plot_best_comparison(best_per_method, args.plots_dir)

    plot_per_method_groups(experiments, args.plots_dir, args.seed)


if __name__ == "__main__":
    main()