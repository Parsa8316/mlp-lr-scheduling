import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


def get_fashion_mnist_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    split_seed: int = 42,
    train_seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
):
    """
    دیتاست Fashion-MNIST را دانلود کرده و کل 70,000 نمونه را به‌صورت Stratified
    به نسبت 70% Train / 15% Validation / 15% Test تقسیم می‌کند.
    نرمال‌سازی صرفاً با آماره مجموعه Train انجام می‌شود.
    """
    raw_train = datasets.FashionMNIST(root=data_dir, train=True, download=True)
    raw_test = datasets.FashionMNIST(root=data_dir, train=False, download=True)

    all_images = torch.cat([raw_train.data, raw_test.data], dim=0)      # (70000, 28, 28)
    all_targets = torch.cat([raw_train.targets, raw_test.targets], dim=0)  # (70000,)

    # تقسیم Stratified به تفکیک هر کلاس با split_seed ثابت
    split_gen = torch.Generator().manual_seed(split_seed)
    train_idx, val_idx, test_idx = [], [], []

    num_classes = int(all_targets.max().item()) + 1
    for c in range(num_classes):
        class_indices = torch.where(all_targets == c)[0]
        perm = class_indices[torch.randperm(len(class_indices), generator=split_gen)]

        n_total = len(perm)
        n_val = int(round(n_total * val_ratio))
        n_test = int(round(n_total * test_ratio))
        n_train = n_total - n_val - n_test

        train_idx.append(perm[:n_train])
        val_idx.append(perm[n_train : n_train + n_val])
        test_idx.append(perm[n_train + n_val :])

    train_idx = torch.cat(train_idx)
    val_idx = torch.cat(val_idx)
    test_idx = torch.cat(test_idx)

    # تبدیل به بازه [0, 1] و محاسبه میانگین و انحراف معیار فقط روی Train
    x_train = all_images[train_idx].float() / 255.0
    x_val = all_images[val_idx].float() / 255.0
    x_test = all_images[test_idx].float() / 255.0

    mean = x_train.mean().item()
    std = x_train.std().item()

    x_train = ((x_train - mean) / std).unsqueeze(1)  # (N, 1, 28, 28)
    x_val = ((x_val - mean) / std).unsqueeze(1)
    x_test = ((x_test - mean) / std).unsqueeze(1)

    y_train = all_targets[train_idx].long()
    y_val = all_targets[val_idx].long()
    y_test = all_targets[test_idx].long()

    train_ds = TensorDataset(x_train, y_train)
    val_ds = TensorDataset(x_val, y_val)
    test_ds = TensorDataset(x_test, y_test)

    # کنترل ترتیب Shuffle در آموزش با train_seed
    loader_gen = torch.Generator().manual_seed(train_seed)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
        pin_memory=pin,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)

    meta = {
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_mean": round(mean, 6),
        "train_std": round(std, 6),
        "split_seed": split_seed,
    }
    return train_loader, val_loader, test_loader, meta