import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["bathtub", "bed", "chair", "desk", "dresser", "monitor", "nightstand", "sofa", "table", "toilet"]


def main():
    counts = {key: np.zeros((10, 10), dtype=int) for key in ("clean", "so3")}
    with (ROOT / "results/predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            condition = row["condition"]
            if row["variant"] == "input" and condition in counts:
                counts[condition][int(row["label"]), int(row["prediction"])] += 1

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), layout="constrained")
    for ax, (condition, matrix) in zip(axes, counts.items()):
        if np.any(matrix.sum(axis=1) == 0):
            raise ValueError(f"Missing ground-truth class in {condition}")
        pct = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(10), LABELS, rotation=55, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(10), LABELS)
        ax.tick_params(length=0, pad=2)
        ax.set_xlabel("Predicted class")
    axes[0].set_ylabel("Ground truth")
    colorbar = fig.colorbar(im, ax=axes, shrink=0.72, pad=0.02, ticks=[0, 25, 50, 75, 100])
    colorbar.set_label("Within-class frequency (%)")
    fig.savefig(ROOT / "paper/orientation-confusion.pdf", bbox_inches="tight", pad_inches=0.09, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
