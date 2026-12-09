from pathlib import Path

import numpy as np
import pytest

from src.data import CloudDataset, prepare, sample_cloud

MESH = "OFF\n4 4 0\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 2 1\n3 0 1 3\n3 0 3 2\n3 1 2 3\n"


@pytest.fixture
def root(tmp_path, monkeypatch):
    from src.data import CLASSES

    monkeypatch.chdir(tmp_path)
    root = Path("data")
    for category in CLASSES:
        for split, count in (("train", 4), ("test", 2)):
            folder = root / "ModelNet10" / category / split
            folder.mkdir(parents=True)
            for i in range(count):
                (folder / f"{category}_{split}_{i}.off").write_text(MESH)
    return root


def test_disjoint_shape_ids(root):
    prepare(root, 42)
    sets = [{item[2] for item in CloudDataset(root, split)} for split in ["train", "val", "test"]]
    assert list(map(len, sets)) == [30, 10, 20]
    assert len(set.union(*sets)) == 60


def test_bad_mesh_is_reported(root):
    path = root / "ModelNet10/chair/test/broken.off"
    path.write_text("bad")
    with pytest.raises(ValueError):
        prepare(root, 42)
    assert "broken.off" in Path("results/rejected.csv").read_text()


def test_normalized_cloud(tmp_path):
    file = tmp_path / "shape.off"
    file.write_text(MESH)
    cloud = sample_cloud(file, 42)
    assert cloud.dtype == np.float32 and cloud.shape == (1024, 3)
    assert np.isfinite(cloud).all()
    assert np.abs(cloud.mean(0)).max() < 1e-5
    assert abs(np.linalg.norm(cloud, axis=1).max() - 1) < 1e-5


def test_modified_archive_is_rejected_before_extraction(tmp_path):
    import zipfile
    from src.data import extract

    archive = tmp_path / "changed.zip"
    root = tmp_path / "output"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("ModelNet10/chair/train/chair_0001.off", MESH)
    with pytest.raises(ValueError, match="SHA-256"):
        extract(root, archive)
    assert not root.exists()
