"""Two temporal scales for commands within a three-second BC-ResNet input."""
import torch
from torch import nn

from .bcresnet import BCEncoder


class ClassAttention(nn.Module):
    """Class-specific temporal pooling with a uniform floor on the weights."""

    def __init__(self, channels, num_classes):
        super().__init__()
        self.evidence = nn.Conv2d(channels, num_classes, 1)
        # A constant bias cancels in softmax over frames.
        self.scores = nn.Conv2d(channels, num_classes, 1, bias=False)
        nn.init.zeros_(self.scores.weight)

    def forward(self, x):
        evidence = self.evidence(x)
        weights = torch.softmax(self.scores(x), dim=-1)
        focused = (weights * evidence).sum(dim=-1)
        context = evidence.mean(dim=-1)
        return (0.75 * focused + 0.25 * context).squeeze(2)


class MultiScaleBCResNet(BCEncoder):
    def __init__(self, base_c, num_classes):
        super().__init__(base_c)
        # Overlapping triplets preserve both endpoints of the 301-frame input.
        self.reduce_time = nn.AvgPool2d((1, 3), stride=(1, 2))
        self.local_path = nn.Sequential(
            nn.AvgPool2d((5, 1)),
            nn.Conv2d(self.c[3], base_c, 1, bias=False),
            nn.BatchNorm2d(base_c),
            nn.ReLU(),
        )
        self.phrase_path = nn.Sequential(
            nn.Conv2d(self.c[4], self.c[4], 5, groups=self.c[4], padding=(0, 2), bias=False),
            nn.Conv2d(self.c[4], 3 * base_c, 1, bias=False),
            nn.BatchNorm2d(3 * base_c),
            nn.ReLU(),
        )
        self.classifier = ClassAttention(4 * base_c, num_classes)

    def forward(self, x):
        x = self.stage(0, self.cnn_head(x))
        x = self.reduce_time(self.stage(1, x))
        x = self.stage(2, x)
        local = self.local_path(x)                    # 83 input frames
        phrase = self.phrase_path(self.stage(3, x))   # 219 input frames
        return self.classifier(torch.cat((local, phrase), dim=1))
