import torch
import torch.nn.functional as F


class PadCropCollate:
    """Random train alignment; deterministic evaluation; never truncate commands."""

    def __init__(
        self,
        num_samples,
        command_ids,
        training=False,
        augmentation=None,
        speed_augmentation=None,
        context_augmentation=None,
        right_edge_prob=0.0,
        sample_rate=16000,
    ):
        self.num_samples = num_samples
        self.command_ids = set(command_ids)
        self.training = training
        self.augmentation = augmentation if training else None
        self.speed_augmentation = speed_augmentation if training else None
        self.context_augmentation = context_augmentation if training else None
        self.right_edge_prob = float(right_edge_prob)
        self.sample_rate = int(sample_rate)

    def __call__(self, batch):
        audio, labels = [], []
        for waveform, label in batch:
            if waveform.ndim != 1 or waveform.numel() == 0 or not torch.isfinite(waveform).all():
                raise ValueError("Expected nonempty, finite, one-dimensional waveform")
            waveform = waveform.float()
            if self.speed_augmentation is not None:
                waveform = self.speed_augmentation(waveform, label)
            if self.context_augmentation is not None:
                waveform = self.context_augmentation(waveform, label)
            difference = self.num_samples - waveform.numel()
            if difference < 0:
                if label in self.command_ids:
                    raise ValueError(
                        "Command exceeds configured window; increase window or curate the dataset explicitly"
                    )
                start = torch.randint(-difference + 1, (1,)).item() if self.training else -difference // 2
                waveform = waveform[start : start + self.num_samples]
            elif difference > 0:
                if self.training:
                    if (
                        label in self.command_ids
                        and self.right_edge_prob > 0
                        and torch.rand(()).item() < self.right_edge_prob
                    ):
                        max_gap = min(difference, round(0.35 * self.sample_rate))
                        right_gap = int(torch.randint(0, max_gap + 1, ()))
                        left = difference - right_gap
                    else:
                        left = torch.randint(difference + 1, (1,)).item()
                else:
                    left = difference // 2
                waveform = F.pad(waveform, (left, difference - left))
            if self.augmentation is not None:
                waveform = self.augmentation(waveform, label)
            audio.append(waveform)
            labels.append(label)
        return torch.stack(audio), torch.tensor(labels, dtype=torch.long)
