import argparse
import csv
import os
import time
import torch
import torch.nn as nn
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)

from src.data import get_fashion_mnist_loaders
from src.model import StandardMLP
from src.utils import get_device, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="MLP Learning-Rate Scheduling Experiments")
    parser.add_argument("--exp-name", type=str, default=None, help="نام پوشه خروجی آزمایش")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"])
    parser.add_argument("--lr", type=float, default=0.01, help="نرخ یادگیری اولیه")
    parser.add_argument("--momentum", type=float, default=0.9, help="مومنتوم برای SGD")
    parser.add_argument("--weight-decay", type=float, default=0.0)

    # تنظیمات زمان‌بند (برای استفاده کل اعضای گروه)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="fixed",
        choices=["fixed", "step", "cosine", "plateau", "warmup_cosine"],
    )
    parser.add_argument("--step-size", type=int, default=15, help="گام تغییر در StepLR")
    parser.add_argument("--gamma", type=float, default=0.2, help="ضریب کاهش در StepLR")
    parser.add_argument("--eta-min", type=float, default=1e-5, help="حداقل LR در Cosine")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="تعداد Epoch گرم‌کردن")
    parser.add_argument("--patience", type=int, default=5, help="صبر در ReduceLROnPlateau")
    parser.add_argument("--factor", type=float, default=0.2, help="ضریب کاهش در ReduceLROnPlateau")

    # تنظیمات ثابت آموزش
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42, help="Seed آموزش و وزن‌های اولیه")
    parser.add_argument("--split-seed", type=int, default=42, help="Seed ثابت تقسیم داده")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--results-dir", type=str, default="./results")
    return parser.parse_args()


def build_optimizer(args, model):
    if args.optimizer == "sgd":
        return SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    return Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def build_scheduler(args, optimizer):
    if args.scheduler == "fixed":
        return None
    if args.scheduler == "step":
        return StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    if args.scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
    if args.scheduler == "plateau":
        return ReduceLROnPlateau(
            optimizer, mode="min", factor=args.factor, patience=args.patience
        )
    if args.scheduler == "warmup_cosine":
        warmup = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=args.warmup_epochs,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs - args.warmup_epochs),
            eta_min=args.eta_min,
        )
        return SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs]
        )
    raise ValueError(f"Unknown scheduler: {args.scheduler}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs

    return total_loss / total, correct / total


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


def make_exp_name(args) -> str:
    if args.exp_name:
        return args.exp_name
    base = f"{args.optimizer}_{args.scheduler}_lr{args.lr}_seed{args.seed}"
    if args.scheduler == "step":
        base += f"_s{args.step_size}_g{args.gamma}"
    elif args.scheduler == "plateau":
        base += f"_p{args.patience}_f{args.factor}"
    elif args.scheduler == "warmup_cosine":
        base += f"_w{args.warmup_epochs}"
    return base


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    exp_name = make_exp_name(args)
    exp_dir = os.path.join(args.results_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    train_loader, val_loader, _, data_meta = get_fashion_mnist_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        split_seed=args.split_seed,
        train_seed=args.seed,
    )

    model = StandardMLP(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)

    csv_path = os.path.join(exp_dir, "metrics.csv")
    best_ckpt_path = os.path.join(exp_dir, "best_model.pt")

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = -1

    print(f"[INFO] Experiment: {exp_name} | Device: {device}")
    print(f"[INFO] Split -> Train: {data_meta['train_size']}, Val: {data_meta['val_size']}, Test: {data_meta['test_size']}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            current_lr = optimizer.param_groups[0]["lr"]

            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            if scheduler is not None:
                if args.scheduler == "plateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            elapsed = time.perf_counter() - t0
            writer.writerow([
                epoch,
                f"{current_lr:.8g}",
                f"{train_loss:.6f}",
                f"{train_acc:.6f}",
                f"{val_loss:.6f}",
                f"{val_acc:.6f}",
                f"{elapsed:.3f}",
            ])

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_epoch = epoch
                torch.save(model.state_dict(), best_ckpt_path)

            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(
                    f"Epoch {epoch:02d}/{args.epochs} | LR: {current_lr:.6f} | "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc*100:.2f}% | Time: {elapsed:.2f}s"
                )

    summary = {
        "exp_name": exp_name,
        "device": str(device),
        "args": vars(args),
        "data_meta": data_meta,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 6),
    }
    save_json(summary, os.path.join(exp_dir, "config.json"))
    print(f"[DONE] Best Val Loss: {best_val_loss:.4f} (Acc: {best_val_acc*100:.2f}%) at Epoch {best_epoch}")
    print(f"[DONE] Saved logs to: {csv_path}\n")


if __name__ == "__main__":
    main()