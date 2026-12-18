# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All Rights Reserved.

import torch
import torch.nn.functional as F
from torch import nn

from .subspectralnorm import SubSpectralNorm


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention using TFLite builtin ops."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class TemporalAttentionPool(nn.Module):
    """Attention or attentive-statistics pooling over time for [B, C, 1, T]."""

    def __init__(self, channels: int, include_std: bool = False):
        super().__init__()
        self.include_std = include_std
        bottleneck = max(16, channels // 4)
        self.attn = nn.Sequential(
            nn.Conv2d(channels, bottleneck, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(bottleneck, 1, kernel_size=1),
        )
        if include_std:
            self.proj = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(True),
            )
        else:
            self.proj = None

    def forward(self, x):
        scores = self.attn(x)
        weights = F.softmax(scores, dim=-1)
        mean = (x * weights).sum(dim=-1, keepdim=True)
        if not self.include_std:
            return mean
        var = ((x - mean).square() * weights).sum(dim=-1, keepdim=True)
        std = torch.sqrt(var + 1e-5)
        return self.proj(torch.cat([mean, std], dim=1))


class ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_plane,
        out_plane,
        idx,
        kernel_size=3,
        stride=1,
        groups=1,
        use_dilation=False,
        activation=True,
        swish=False,
        BN=True,
        ssn=False,
    ):
        super().__init__()

        def get_padding(kernel_size, use_dilation):
            rate = 1  # dilation rate
            padding_len = (kernel_size - 1) // 2
            if use_dilation and kernel_size > 1:
                rate = int(2**self.idx)
                padding_len = rate * padding_len
            return padding_len, rate

        self.idx = idx

        # padding and dilation rate
        if isinstance(kernel_size, (list, tuple)):
            padding = []
            rate = []
            for k_size in kernel_size:
                temp_padding, temp_rate = get_padding(k_size, use_dilation)
                rate.append(temp_rate)
                padding.append(temp_padding)
        else:
            padding, rate = get_padding(kernel_size, use_dilation)

        # convbnrelu block
        layers = []
        layers.append(
            nn.Conv2d(in_plane, out_plane, kernel_size, stride, padding, rate, groups, bias=False)
        )
        if ssn:
            layers.append(SubSpectralNorm(out_plane, 5))
        elif BN:
            layers.append(nn.BatchNorm2d(out_plane))
        if swish:
            layers.append(nn.SiLU(True))
        elif activation:
            layers.append(nn.ReLU(True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BCResBlock(nn.Module):
    def __init__(self, in_plane, out_plane, idx, stride, use_se=False):
        super().__init__()
        self.transition_block = in_plane != out_plane
        kernel_size = (3, 3)

        # 2D part (f2)
        layers = []
        if self.transition_block:
            layers.append(ConvBNReLU(in_plane, out_plane, idx, 1, 1))
            in_plane = out_plane
        layers.append(
            ConvBNReLU(
                in_plane,
                out_plane,
                idx,
                (kernel_size[0], 1),
                (stride[0], 1),
                groups=in_plane,
                ssn=True,
                activation=False,
            )
        )
        self.f2 = nn.Sequential(*layers)
        self.avg_gpool = nn.AdaptiveAvgPool2d((1, None))

        # 1D part (f1)
        self.f1 = nn.Sequential(
            ConvBNReLU(
                out_plane,
                out_plane,
                idx,
                (1, kernel_size[1]),
                (1, stride[1]),
                groups=out_plane,
                swish=True,
                use_dilation=True,
            ),
            nn.Conv2d(out_plane, out_plane, 1, bias=False),
            nn.Dropout2d(0.1),
        )
        self.se = SEBlock(out_plane) if use_se else None

    def forward(self, x):
        # 2D part
        shortcut = x
        x = self.f2(x)
        aux_2d_res = x
        x = self.avg_gpool(x)

        # 1D part
        x = self.f1(x)
        x = x + aux_2d_res
        if self.se is not None:
            x = self.se(x)
        if not self.transition_block:
            x = x + shortcut
        x = F.relu(x, True)
        return x


def BCBlockStage(num_layers, last_channel, cur_channel, idx, use_stride, use_se=False):
    stage = nn.ModuleList()
    channels = [last_channel] + [cur_channel] * num_layers
    for i in range(num_layers):
        stride = (2, 1) if use_stride and i == 0 else (1, 1)
        stage.append(BCResBlock(channels[i], channels[i + 1], idx, stride, use_se=use_se))
    return stage


class BCEncoder(nn.Module):
    """Shared stem and stages. Keep the original module names for old checkpoints."""

    def __init__(self, base_c, use_se=False):
        super().__init__()
        self.use_se = bool(use_se)
        self.n = [2, 2, 4, 4]  # identical modules repeated n times
        self.c = [
            base_c * 2,
            base_c,
            int(base_c * 1.5),
            base_c * 2,
            int(base_c * 2.5),
            base_c * 4,
        ]  # num channels
        self.s = [1, 2]  # stage using stride
        # Head: (Conv-BN-ReLU)
        self.cnn_head = nn.Sequential(
            nn.Conv2d(1, self.c[0], 5, (2, 1), 2, bias=False),
            nn.BatchNorm2d(self.c[0]),
            nn.ReLU(True),
        )
        # Body: BC-ResBlocks
        self.BCBlocks = nn.ModuleList([])
        for idx, n in enumerate(self.n):
            use_stride = idx in self.s
            self.BCBlocks.append(
                BCBlockStage(n, self.c[idx], self.c[idx + 1], idx, use_stride, use_se=self.use_se)
            )

    def stage(self, index, x):
        for block in self.BCBlocks[index]:
            x = block(x)
        return x


class BCResNets(BCEncoder):
    def __init__(self, base_c, num_classes=12, use_se=False, pooling="avg"):
        if pooling not in ("avg", "attention", "attentive_stats"):
            raise ValueError(f"Unsupported pooling: {pooling}")
        super().__init__(base_c, use_se)
        self.num_classes = num_classes
        self.pooling = pooling
        if self.pooling == "avg":
            pool_layer = nn.AdaptiveAvgPool2d((1, 1))
        else:
            pool_layer = TemporalAttentionPool(
                self.c[-1], include_std=(self.pooling == "attentive_stats")
            )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Conv2d(
                self.c[-2], self.c[-2], (5, 5), bias=False, groups=self.c[-2], padding=(0, 2)
            ),
            nn.Conv2d(self.c[-2], self.c[-1], 1, bias=False),
            nn.BatchNorm2d(self.c[-1]),
            nn.ReLU(True),
            pool_layer,
            nn.Conv2d(self.c[-1], self.num_classes, 1),
        )

    def forward(self, x):
        x = self.cnn_head(x)
        for i in range(len(self.n)):
            x = self.stage(i, x)
        x = self.classifier(x)
        x = x.view(-1, x.shape[1])
        return x
