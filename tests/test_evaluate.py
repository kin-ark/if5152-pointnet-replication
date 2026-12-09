import torch

from src.evaluate import perturb


def test_rigid_rotations():
    axes = torch.eye(3)
    for condition in ("yaw", "so3"):
        rotation = perturb(axes, condition, 9, "chair")
        torch.testing.assert_close(rotation @ rotation.T, axes, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(torch.det(rotation), torch.tensor(1.), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(torch.cdist(rotation, rotation), torch.cdist(axes, axes), rtol=1e-5, atol=1e-5)
        if condition == "yaw":
            torch.testing.assert_close(axes[:, 1], rotation[:, 1])
    directions = torch.stack([perturb(axes[:1], "so3", i, "chair") for i in range(2048)])
    assert directions.mean(0).abs().max() < 0.07


def test_paired_subsets():
    points = torch.arange(3072).reshape(1024, 3).float()
    original = points.clone()
    small = perturb(points, "keep128", 101, "a")
    large = perturb(points, "keep256", 101, "a")
    assert torch.equal(small, large[:128])
    assert len(torch.unique(small[:, 0])) == 128
    assert torch.equal(small, perturb(points, "keep128", 101, "a"))
    assert torch.equal(points, original)
