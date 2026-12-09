import torch
from torch import nn


def point_layers(channels):
    layers = []
    for input_width, output_width in zip(channels, channels[1:]):
        layers.extend([nn.Conv1d(input_width, output_width, 1), nn.BatchNorm1d(output_width), nn.ReLU()])
    return nn.Sequential(*layers)


class InputTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = point_layers([3, 32, 64, 128])
        self.projection = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 9))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)
        self.register_buffer("identity", torch.eye(3))

    def forward(self, points):
        features = self.features(points).amax(dim=2)
        return self.identity + self.projection(features).reshape(-1, 3, 3)


class PointNetClassifier(nn.Module):
    def __init__(self, use_tnet: bool):
        super().__init__()
        self.features = point_layers([3, 64, 128, 128])
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 10))
        self.tnet = InputTransform() if use_tnet else None

    def forward(self, points):
        points = points.transpose(1, 2)
        if self.tnet is not None:
            points = torch.bmm(self.tnet(points), points)
        return self.classifier(self.features(points).amax(dim=2))
