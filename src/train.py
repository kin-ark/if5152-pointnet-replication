import argparse
import csv
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from src.data import CloudDataset
from src.model import PointNetClassifier


def best_epoch(scores):
    return scores.index(max(scores)) + 1


def augment(points, rng):
    angle = torch.rand(len(points), generator=rng) * (2 * torch.pi)
    cosine = angle.cos()[:, None]
    sine = angle.sin()[:, None]
    x, y, z = points.unbind(-1)
    rotated = torch.stack((cosine * x + sine * z, y, -sine * x + cosine * z), -1)
    return rotated + 0.02 * torch.randn(points.shape, generator=rng)


def environment(device):
    gpu = device.type == "cuda"
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages={name: version(name) for name in ["torch", "numpy", "matplotlib"]},
                device=str(device), hardware=torch.cuda.get_device_name(device) if gpu else platform.machine(),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                vram_bytes=torch.cuda.get_device_properties(device).total_memory if gpu else None)


def run(root, transform, epochs, seed, smoke, device_name):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    train_set = CloudDataset(root, "train")
    val_set = CloudDataset(root, "val")
    order = torch.Generator().manual_seed(seed)
    aug_rng = torch.Generator().manual_seed(seed + 1)
    loader = DataLoader(train_set, batch_size=32, shuffle=True, generator=order)
    validation = DataLoader(val_set, batch_size=64)
    model = PointNetClassifier(transform == "input").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    torch.manual_seed(seed + 2)
    directory = Path("results/smoke" if smoke else "results")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints = Path("checkpoints/smoke" if smoke else "checkpoints")
    checkpoints.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, epochs=epochs, batch_size=32, learning_rate=0.001,
                  train_count=len(train_set), val_count=len(val_set), smoke=smoke)
    (directory / "environment.json").write_text(json.dumps(environment(device), indent=2) + "\n")
    if smoke:
        batch = next(iter(loader))
        loader = [batch]
        validation = [batch]
    history = []
    losses = []
    fields = ["epoch", "train_loss", "validation_accuracy", "seconds", "peak_cuda_bytes"]
    with (directory / f"train-{transform}.csv").open("w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            model.train()
            total_loss = 0.
            total = 0
            for points, labels, _ in loader:
                if not smoke:
                    points = augment(points, aug_rng)
                logits = model(points.to(device))
                loss = cross_entropy(logits, labels.to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if smoke and not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise ArithmeticError("nonfinite gradient")
                optimizer.step()
                total_loss += float(loss.detach()) * len(labels)
                total += len(labels)
            model.eval()
            correct = 0
            count = 0
            with torch.inference_mode():
                for points, labels, _ in validation:
                    correct += (model(points.to(device)).argmax(1).cpu() == labels).sum().item()
                    count += len(labels)
            history.append(correct / count)
            losses.append(total_loss / total)
            if best_epoch(history) == epoch:
                target = checkpoints / f"{transform}.pt"
                temporary = target.with_suffix(".tmp")
                torch.save(dict(state=model.state_dict(), transform=transform, config=config, epoch=epoch,
                                validation_accuracy=history[-1]), temporary)
                temporary.replace(target)
            row = dict(epoch=epoch, train_loss=losses[-1], validation_accuracy=history[-1],
                       seconds=time.perf_counter() - start,
                       peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
            writer.writerow(row)
            log.flush()
            print(f"{transform} {epoch}/{epochs} loss={losses[-1]:.4f} acc={history[-1]:.3f} "
                  f"seconds={row['seconds']:.2f}", flush=True)
    if smoke and (losses[-1] >= losses[0] or max(history) < 0.90):
        raise RuntimeError("fixed-batch overfit check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--transform", choices=["none", "input"], required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run(args.root, args.transform, args.epochs, args.seed, args.smoke, args.device)
