"""Short temporal grid with an optional residual attention layer."""
import torch
from torch import nn
from .bcresnet import BCResNets, BCBlockStage


class TemporalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.qkv = nn.Linear(192, 192, bias=False)
        self.out = nn.Linear(64, 192, bias=False)

    def forward(self, x):
        tokens = x.squeeze(2).transpose(1, 2)
        b, t, _ = tokens.shape
        q, k, v = self.qkv(self.norm(tokens)).reshape(b, t, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-2, -1)) * .25).softmax(-1)
        context = (weights @ v).transpose(1, 2).reshape(b, t, 64)
        return x + self.out(context).transpose(1, 2).unsqueeze(2)


class TemporalBC(BCResNets):
    def __init__(self, mode, classes):
        super().__init__(64, classes)
        self.reduce = nn.AvgPool2d((1, 3), (1, 2))
        self.mix = nn.Identity()
        if mode in ("attention", "narrow"):
            width = 144
            self.c[-2:] = [width, 192]
            self.BCBlocks[3] = BCBlockStage(4, 128, width, 3, False)
            self.classifier = nn.Sequential(
                nn.Conv2d(width, width, 5, groups=width, padding=(0, 2), bias=False),
                nn.Conv2d(width, 192, 1, groups=2, bias=False),
                nn.BatchNorm2d(192), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(192, classes, 1))
            if mode == "attention":
                self.mix = TemporalAttention()
        elif mode != "pooled":
            raise ValueError(mode)

    def forward(self, x):
        x = self.stage(1, self.stage(0, self.cnn_head(x)))
        x = self.stage(3, self.stage(2, self.reduce(x)))
        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if i == 3:
                x = self.mix(x)
        return x.flatten(1)
