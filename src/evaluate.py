import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import CloudDataset, stable_seed, write_csv
from src.model import PointNetClassifier


CONDITIONS = ("clean", "shuffle", "yaw", "so3", "keep512", "keep256", "keep128")
SEEDS = range(101, 106)


def perturb(points: torch.Tensor, condition: str, seed: int, shape_id: str) -> torch.Tensor:
    if condition == "clean":
        return points
    rng = np.random.default_rng(stable_seed(seed, shape_id))
    if condition == "shuffle" or condition in ("keep128", "keep256", "keep512"):
        count = len(points) if condition == "shuffle" else int(condition[4:])
        return points[rng.permutation(len(points))[:count]]
    if condition == "yaw":
        angle = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(angle), np.sin(angle)
        matrix = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    elif condition == "so3":
        quaternion = rng.normal(size=4)
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        matrix = [[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                  [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                  [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]]
    else:
        raise ValueError(f"unknown perturbation {condition}")
    return points @ points.new_tensor(matrix)


@torch.inference_mode()
def evaluate(root, checkpoints, out, device):
    dataset = CloudDataset(root, "test")
    loader = DataLoader(dataset, batch_size=32)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["variant", "condition", "seed", "shape_id", "label", "prediction", "clean_prediction", "logit_drift"]
    metrics = []
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for variant in ("none", "input"):
            checkpoint = torch.load(checkpoints / f"{variant}.pt", map_location="cpu", weights_only=True)
            if checkpoint["transform"] != variant:
                raise ValueError("checkpoint variant mismatch")
            model = PointNetClassifier(variant == "input").to(device).eval()
            model.load_state_dict(checkpoint["state"])
            references = {}
            for condition in CONDITIONS:
                accuracies, agreements, drifts = [], [], []
                for seed in ([0] if condition == "clean" else SEEDS):
                    correct = agreed = count = 0
                    largest = 0.
                    for clouds, labels, ids in loader:
                        points = torch.stack([perturb(p, condition, seed, key) for p, key in zip(clouds, ids)])
                        logits = model(points.to(device)).cpu()
                        if condition == "clean":
                            references.update(zip(ids, logits))
                        baseline = torch.stack([references[key] for key in ids])
                        predictions = logits.argmax(1)
                        clean = baseline.argmax(1)
                        drift = (logits - baseline).abs().amax(1)
                        writer.writerows(dict(zip(fields, row)) for row in zip(
                            [variant]*len(ids), [condition]*len(ids), [seed]*len(ids), ids,
                            labels.tolist(), predictions.tolist(), clean.tolist(), drift.tolist()))
                        correct += int((predictions == labels).sum())
                        agreed += int((predictions == clean).sum())
                        count += len(labels)
                        largest = max(largest, float(drift.max()))
                    accuracies.append(100 * correct / count)
                    agreements.append(100 * agreed / count)
                    drifts.append(largest)
                metrics.append(dict(variant=variant, condition=condition, shapes=count, draws=len(accuracies),
                                    accuracy_pct=np.mean(accuracies),
                                    draw_sd_pp=np.std(accuracies, ddof=1) if len(accuracies) > 1 else 0.,
                                    agreement_pct=np.mean(agreements), max_logit_drift=max(drifts)))
    write_csv(out / "metrics.csv", list(metrics[0]), metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.root, args.checkpoints, args.out, args.device)
