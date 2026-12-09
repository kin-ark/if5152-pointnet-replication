import argparse
import csv
import hashlib
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLASSES = ("bathtub", "bed", "chair", "desk", "dresser", "monitor", "night_stand", "sofa", "table", "toilet")
OFFICIAL_SHA256 = "9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51"
OFFICIAL_COUNTS = ((106, 50), (515, 100), (889, 100), (200, 86), (200, 86),
                   (465, 100), (200, 86), (680, 100), (392, 100), (344, 100))


def stable_seed(seed, key):
    return int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest()[:8], "little")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_cloud(path: Path, seed: int) -> np.ndarray:
    with path.open() as stream:
        header = stream.readline().strip()
        if not header.startswith("OFF"):
            raise ValueError("missing OFF header")
        counts = (header[3:].strip() or stream.readline()).split()
        nv, nf = map(int, counts[:2])
        vertices = np.loadtxt(stream, max_rows=nv, usecols=(0, 1, 2), ndmin=2)
        lines = stream.read().splitlines()
    if len(vertices) != nv or not np.isfinite(vertices).all() or nv < 3 or nf < 1:
        raise ValueError("invalid vertex or face count")
    faces = []
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        n = int(tokens[0])
        ids = list(map(int, tokens[1:n + 1]))
        if len(ids) != n or n < 3 or min(ids) < 0 or max(ids) >= nv:
            raise ValueError("invalid polygon")
        faces.extend((ids[0], ids[i], ids[i + 1]) for i in range(1, n - 1))
    if sum(bool(line.strip()) for line in lines) != nf:
        raise ValueError("incomplete face list")
    triangles = vertices[np.asarray(faces)]
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        raise ValueError("surface has zero area")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(area), 1024, p=area / area.sum())
    u = np.sqrt(rng.random((1024, 1)))
    v = rng.random((1024, 1))
    xyz = (1 - u) * a[indices] + u * (1 - v) * b[indices] + u * v * c[indices]
    xyz = xyz[:, [0, 2, 1]]
    xyz[:, 2] *= -1
    xyz -= xyz.mean(axis=0)
    return (xyz / np.linalg.norm(xyz, axis=1).max()).astype(np.float32)


def extract(root, source):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != OFFICIAL_SHA256:
            raise ValueError(f"ModelNet10 archive SHA-256 mismatch: {source}")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            for member in archive.infolist():
                parts = Path(member.filename).parts
                if (len(parts) == 4 and parts[0] == "ModelNet10" and parts[1] in CLASSES
                        and parts[2] in ("train", "test") and parts[3].endswith(".off")):
                    archive.extract(member, root)


def prepare(root: Path, seed: int, official=False) -> None:
    cache = root / "prepared.npz"
    records, clouds, rejected = [], [], []
    for label, name in enumerate(CLASSES):
        rng = np.random.default_rng(stable_seed(seed, name))
        for offset, source in enumerate(("train", "test")):
            paths = sorted((root / "ModelNet10" / name / source).glob("*.off"))
            if not paths or (official and len(paths) != OFFICIAL_COUNTS[label][offset]):
                raise ValueError(f"{name}/{source}: found {len(paths)} meshes, expected {OFFICIAL_COUNTS[label][offset]} for official data")
            validation = set(rng.permutation(len(paths))[:max(1, round(len(paths) * 0.1))])
            for index, path in enumerate(paths):
                shape_id = path.relative_to(root / "ModelNet10").as_posix()
                try:
                    cloud = sample_cloud(path, stable_seed(seed, shape_id))
                except (ValueError, IndexError, OSError) as error:
                    rejected.append(dict(shape_id=shape_id, reason=str(error)))
                    continue
                split = "val" if source == "train" and index in validation else source
                records.append(dict(shape_id=shape_id, label=label, category=name, split=split))
                clouds.append(cloud)
    write_csv(Path("results/rejected.csv"), ["shape_id", "reason"], rejected)
    if rejected:
        raise ValueError(f"{len(rejected)} rejected meshes; see results/rejected.csv")
    write_csv(Path("results/splits.csv"), list(records[0]), records)
    temp = cache.with_suffix(".tmp.npz")
    np.savez(temp, points=np.stack(clouds), ids=[r["shape_id"] for r in records],
             labels=[r["label"] for r in records], splits=[r["split"] for r in records])
    temp.replace(cache)


class CloudDataset(Dataset):
    def __init__(self, root: Path, split: str):
        with np.load(root / "prepared.npz") as data:
            mask = data["splits"] == split
            self.ids = data["ids"][mask].tolist()
            self.labels = data["labels"][mask].tolist()
            self.points = torch.from_numpy(data["points"][mask])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.points[index], self.labels[index], self.ids[index]


def plot_cloud(axis, points, title):
    x, y, z = np.asarray(points).T
    axis.scatter(x, -z, y, c=y, cmap="viridis", s=3)
    axis.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), title=title)
    axis.set_box_aspect((1, 1, 1))
    axis.set_axis_off()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        extract(args.root, args.archive)
    prepare(args.root, args.seed, official=True)
    ds = CloudDataset(args.root, "train")
    index = ds.labels.index(CLASSES.index("chair"))
    fig = plt.figure(figsize=(4, 4))
    plot_cloud(fig.add_subplot(projection="3d"), ds.points[index], ds.ids[index])
    fig.savefig("results/sample.png", dpi=130)
    print(f"Prepared dataset with {len(ds)} training objects.")
