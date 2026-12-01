"""Small configurable CNN for 3-grade fruit classification."""
from __future__ import annotations

import torch
from torch import nn


class FruitCNN(nn.Module):
    def __init__(self, widths=(16, 32, 64), dropout: float = 0.0, n_classes: int = 3, in_ch: int = 3):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)  # max-pooling helps with small, local defects
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        z = torch.cat([self.avg(f).flatten(1), self.max(f).flatten(1)], dim=1)
        return self.classifier(z)
