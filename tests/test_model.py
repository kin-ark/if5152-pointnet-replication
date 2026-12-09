import pytest
import torch

from src.model import PointNetClassifier


@pytest.mark.parametrize("use_tnet", [True, False])
def test_permutation_preserves_logits(use_tnet):
    torch.manual_seed(7)
    model = PointNetClassifier(use_tnet).eval()
    points = torch.randn(2, 1024, 3)
    torch.testing.assert_close(model(points), model(points[:, torch.randperm(1024)]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n", [128, 1024])
def test_variable_point_count(n):
    points = torch.randn(2, n, 3)
    model = PointNetClassifier(True).eval()
    assert model(points).shape == (2, 10)
    torch.testing.assert_close(model.tnet(points.transpose(1, 2)), torch.eye(3).expand(2, 3, 3))
