from pathlib import Path

import torch

from src import train


def test_checkpoint_uses_best_validation_epoch():
    assert train.best_epoch([0.60, 0.80, 0.70]) == 2
    assert train.best_epoch([0.60, 0.80, 0.80]) == 2


def test_trainer_requests_only_train_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    def fixture(root, split):
        assert split in ("train", "val")
        seen.append(split)
        return [(torch.rand(128, 3), i % 2, str(i)) for i in range(8)]
    monkeypatch.setattr(train, "CloudDataset", fixture)
    train.run(Path("data"), "none", 1, 42, False, "cpu")
    assert seen == ["train", "val"]
    checkpoint = torch.load("checkpoints/none.pt")
    assert checkpoint["epoch"] == 1 and checkpoint["transform"] == "none"
