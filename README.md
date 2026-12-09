# PointNet robustness on ModelNet10

IF5152 individual reproducibility project, Track 3D-1. Two classification-only PointNets learn from the same 1,024-point inputs. One has an input alignment network. Both are tested on shuffled, rotated and subsampled versions of all 908 official test objects.

Read the [four-page paper](report.pdf) or edit its [LaTeX source](report.tex). The [raw predictions](results/predictions.csv) record every decision. The [summary](results/metrics.csv) reports top-1 accuracy, agreement with clean input and maximum logit drift.

## Reproduce the experiment

Run from the repository root. The recorded environment uses Linux, CPython 3.14.7 and PyTorch 2.11.0 with CUDA 12.8 on an RTX 3050 Laptop GPU. The device flag can be changed to CPU. Floating-point results and timings can vary by platform.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
python -m pytest -q
mkdir -p data
curl -fL --retry 3 -o data/ModelNet10.zip https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip
echo '9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51  data/ModelNet10.zip' | sha256sum -c -
python -m src.data --root data --seed 42 --archive data/ModelNet10.zip
python -m src.train --root data --transform input --epochs 100 --seed 42 --smoke --device cuda
python -m src.train --root data --transform none --epochs 25 --seed 42 --device cuda
python -m src.train --root data --transform input --epochs 25 --seed 42 --device cuda
python -m src.evaluate --root data --checkpoints checkpoints --out results --device cuda
python -m src.figures --root data --results results
```

If the archive is already extracted under `data/ModelNet10`, omit the download and checksum commands and run the preparation command without `--archive`. With an archive, the loader verifies the official SHA-256 digest before extraction. It checks official file counts per class and split. A malformed mesh is recorded in `results/rejected.csv` and stops preparation.

## Interpretation

- **Permutation** tests the symmetry of channelwise max pooling over shared point features. Inspect class agreement and logit drift.
- **Rotation** compares random upright yaw against uniform 3D rotation. Training includes yaw and coordinate jitter. Angular robustness is empirical.
- **Point removal** uses nested samples drawn without replacement from the original cloud. Error bars show the sample standard deviation across five perturbation draws with fixed weights.
- **Model selection** uses 399 validation shapes from the official training pool. The test set is used only for final evaluation. Training uses one seed. Interpret the model comparison within that limitation.

## Evidence and attribution

[PointNet paper](https://arxiv.org/pdf/1612.00593) · [Authors’ code](https://github.com/charlesq34/pointnet) · [Princeton ModelNet](https://modelnet.cs.princeton.edu/). The course lab supplied the compact encoder design and surface-sampling approach. This implementation adds fixed splits, the alignment ablation, training and paired evaluation. Dataset and checkpoints stay outside Git. The [AI-use audit](results/ai-audit.md) documents assistance and a verified failure.


## Build the paper

The PDF uses the standard IEEEtran conference class. With TeX Live (including IEEEtran) and latexmk installed, run the following from the repository root. All three figure assets are included.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

To regenerate the paired confusion matrices from the saved predictions, run `python paper/plot_confusions.py` before compiling.
