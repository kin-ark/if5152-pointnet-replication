import argparse
import csv
import json
import math
from collections import defaultdict

import torch
from pathlib import Path

from src.data import CLASSES, CloudDataset, plot_cloud, plt, write_csv
from src.evaluate import perturb


def curve(rows, variant):
    series = {row["condition"]: row for row in rows if row["variant"] == variant}
    ordered = [series[key] for key in ("keep128", "keep256", "keep512", "clean")]
    return [128, 256, 512, 1024], [float(r["accuracy_pct"]) for r in ordered], [float(r["draw_sd_pp"]) for r in ordered]


def tilt_band(vertical_component):
    boundary = math.cos(math.radians(30))
    if vertical_component > boundary:
        return "0-30"
    if vertical_component < -boundary:
        return "150-180"
    return "30-150"


def tilt_summary(results):
    counts = defaultdict(lambda: [0, 0])
    up = torch.tensor([[0., 1., 0.]])
    with (results / "predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["condition"] == "so3":
                rotated = perturb(up, "so3", int(row["seed"]), row["shape_id"])
                band = tilt_band(float(rotated[0, 1]))
                pair = counts[row["variant"], band]
                pair[0] += int(row["prediction"] == row["label"])
                pair[1] += 1
    rows = [dict(variant=variant, tilt_degrees=band, correct=c, total=n, accuracy_pct=100*c/n)
            for (variant, band), (c, n) in sorted(counts.items())]
    write_csv(results / "tilt.csv", ["variant", "tilt_degrees", "correct", "total", "accuracy_pct"], rows)


def figures(root, results):
    tilt_summary(results)
    with (results / "metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    for variant, name, color, marker in (("none", "No alignment", "#193c64", "o"), ("input", "Input T-Net", "#aa4719", "s")):
        x, y, sd = curve(metrics, variant)
        ax.errorbar(x, y, yerr=sd, marker=marker, color=color, capsize=4, label=name, linewidth=2)
    ax.set(xscale="log", xlabel="Points retained per object", ylabel="Test accuracy (%)")
    ax.set_xticks(x, labels=[str(k) for k in x])
    ax.minorticks_off()
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(results / "dropout.png", dpi=180)
    plt.close(fig)
    with (results / "predictions.csv").open() as stream:
        candidates = (r for r in csv.DictReader(stream) if r["variant"] == "input"
                      and r["condition"] == "so3" and r["seed"] == "101")
        rows = list(candidates)
    row = next((r for r in rows if r["label"] == r["clean_prediction"] and r["label"] != r["prediction"]), rows[0])
    ds = CloudDataset(root, "test")
    points, label, key = ds[ds.ids.index(row["shape_id"])]
    rotated = perturb(points, row["condition"], int(row["seed"]), key)
    fig = plt.figure(figsize=(7.2, 2.8), layout="constrained")
    plot_cloud(fig.add_subplot(121, projection="3d"), points, f"Upright · {CLASSES[int(row['clean_prediction'])]}")
    plot_cloud(fig.add_subplot(122, projection="3d"), rotated, f"Rotated · {CLASSES[int(row['prediction'])]}")
    fig.savefig(results / "example.png", dpi=180)
    plt.close(fig)
    (results / "example.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    figures(args.root, args.results)
