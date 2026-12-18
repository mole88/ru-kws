import torch
from torch import nn
import torchaudio


class LogMelFrontend(nn.Module):
    def __init__(self, sample_rate=16000, n_fft=512, win_length=480,
                 hop_length=160, n_mels=40, power=2.0, center=True,
                 log_eps=1e-6, cmvn=False, cmvn_floor=1.0):
        super().__init__()
        self.log_eps = float(log_eps)
        self.cmvn = bool(cmvn)
        self.cmvn_floor = float(cmvn_floor)
        if self.cmvn_floor <= 0:
            raise ValueError("cmvn_floor must be positive")
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, win_length=win_length,
            hop_length=hop_length, n_mels=n_mels, power=power, center=center,
            pad_mode="reflect", normalized=False, norm=None, mel_scale="htk",
        )

    def forward(self, waveforms):
        features = torch.log(self.mel(waveforms) + self.log_eps).unsqueeze(1)
        if self.cmvn:
            mean = features.mean(dim=(-2, -1), keepdim=True)
            centered = features - mean
            var = centered.square().mean(dim=(-2, -1), keepdim=True)
            features = centered * torch.rsqrt(var + self.cmvn_floor)
        return features


def build_frontend(config):
    return LogMelFrontend(config["audio"]["sample_rate"], **config["frontend"])
