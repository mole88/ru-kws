"""Training-only audio and spectrogram augmentations for live-speech KWS."""
from collections import OrderedDict
import json
import math
from pathlib import Path

import torch

from ru_kws.audio.io import load_audio


def _load_cached_audio(cache: OrderedDict, cache_size: int, path: Path, sample_rate: int) -> torch.Tensor:
    if path not in cache:
        cache[path] = load_audio(path, sample_rate)
        if len(cache) > cache_size:
            cache.popitem(last=False)
    cache.move_to_end(path)
    return cache[path]


def _active_power(waveform: torch.Tensor, frame: int = 320, hop: int = 160) -> torch.Tensor:
    """Mean squared energy across speech-active frames (fallback to whole clip)."""
    if waveform.numel() < frame:
        return waveform.square().mean()
    frames = waveform.unfold(0, frame, hop)
    rms = torch.sqrt(frames.square().mean(dim=1).clamp_min(1e-12))
    thresh = max(float(rms.max().item()) * 0.1, 1e-4)
    active = rms > thresh
    if not active.any():
        return waveform.square().mean()
    return frames[active].square().mean()


def _fit_loop_or_crop(clip: torch.Tensor, target_len: int) -> torch.Tensor:
    if clip.numel() < target_len:
        offset = int(torch.randint(clip.numel(), ()))
        return clip.repeat((target_len + offset) // clip.numel() + 1)[offset : offset + target_len]
    offset = int(torch.randint(clip.numel() - target_len + 1, ()))
    return clip[offset : offset + target_len]


def _fade_edges(clip: torch.Tensor, fade_samples: int) -> torch.Tensor:
    if fade_samples <= 0 or clip.numel() < 2 * fade_samples:
        return clip
    out = clip.clone()
    ramp = 0.5 - 0.5 * torch.cos(
        torch.linspace(0.0, math.pi, fade_samples, dtype=out.dtype, device=out.device)
    )
    out[:fade_samples] = out[:fade_samples] * ramp
    out[-fade_samples:] = out[-fade_samples:] * ramp.flip(0)
    return out


def _check_split_leakage(primary_root: Path, pool_paths: set[Path], pool_groups: set[str], splits=("val", "test")) -> None:
    from ru_kws.data.manifest import audio_path

    primary_root = Path(primary_root)
    for split in splits:
        manifest = primary_root / "splits" / f"{split}.jsonl"
        if not manifest.exists():
            continue
        heldout = [json.loads(s) for s in manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
        for r in heldout:
            p = audio_path(primary_root, r["path"])
            if p in pool_paths or r.get("source_group") in pool_groups:
                raise ValueError(f"Train source overlaps {split}; fix dataset split")


class RandomGain:
    """Change whole-mixture level, retaining SNR and avoiding hard clipping."""

    def __init__(self, probability=0.8, gain_db=(-6.0, 6.0)):
        if not 0 <= probability <= 1 or len(gain_db) != 2 or not all(math.isfinite(v) for v in gain_db) or gain_db[0] > gain_db[1]:
            raise ValueError("Invalid gain probability/range")
        self.probability, self.gain_db = probability, gain_db

    def __call__(self, waveform, label):
        if torch.rand(()).item() >= self.probability:
            return waveform
        db = self.gain_db[0] + torch.rand(()).item() * (self.gain_db[1] - self.gain_db[0])
        gain = 10 ** (db / 20)
        peak = waveform.abs().max().item()
        if peak > 0:
            gain = min(gain, 1.0 / peak)
        return waveform * gain


class RandomSpeed:
    """Bandlimited speed perturbation (also changes pitch), in 1% steps."""

    def __init__(self, num_samples, command_ids, probability=0.5, rate_range=(0.9, 1.1)):
        if not 0 <= probability <= 1 or len(rate_range) != 2 or not all(math.isfinite(v) and v > 0 for v in rate_range):
            raise ValueError("Invalid speed probability/range")
        self.low = math.ceil(rate_range[0] * 100 - 1e-9)
        self.high = math.floor(rate_range[1] * 100 + 1e-9)
        if self.low > self.high:
            raise ValueError("Speed range must contain a 1% step")
        self.num_samples, self.command_ids = num_samples, set(command_ids)
        self.probability = probability

    def __call__(self, waveform, label):
        if torch.rand(()).item() >= self.probability:
            return waveform
        low = self.low
        if label in self.command_ids:
            if waveform.numel() > self.num_samples:
                raise ValueError("Command exceeds window before speed augmentation")
            low = max(low, math.ceil(waveform.numel() * 100 / self.num_samples))
        if low > self.high:
            return waveform
        rate = int(torch.randint(low, self.high + 1, ()))
        if rate == 100:
            return waveform
        from torchaudio.functional import resample

        return resample(waveform, orig_freq=rate, new_freq=100)


def build_speed_augmentation(split, command_ids, config):
    options = config.get("augmentation", {}).get("speed", {})
    if split != "train" or not options.get("enabled", False):
        return None
    return RandomSpeed(
        round(config["audio"]["sample_rate"] * config["audio"]["window_seconds"]),
        command_ids,
        probability=options.get("probability", 0.5),
        rate_range=options.get("rate_range", [0.9, 1.1]),
    )


class RandomReverb:
    """Convolve speech with peak-aligned MIT RIRs."""

    def __init__(self, root, manifest, sample_rate=16000, probability=0.5, max_rir_seconds=1.0, excluded_ids=()):
        if not 0 <= probability <= 1 or max_rir_seconds <= 0:
            raise ValueError("Invalid reverb probability or maximum duration")
        self.probability = probability
        self.excluded_ids = set(excluded_ids)
        root = Path(root)
        manifest = root / manifest
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"Empty RIR manifest: {manifest}")
        self.kernels = []
        for row in rows:
            rir = load_audio(root / row["path"], sample_rate)
            start = int(rir.abs().argmax())
            rir = rir[start : start + max(1, round(max_rir_seconds * sample_rate))].clone()
            norm = rir.norm()
            if norm <= 1e-12:
                raise ValueError(f"Zero-energy RIR: {row['path']}")
            self.kernels.append(rir / norm)

    def __call__(self, waveform, label):
        if label in self.excluded_ids or torch.rand(()).item() >= self.probability:
            return waveform
        energy = waveform.square().sum()
        if energy <= 1e-12:
            return waveform
        rir = self.kernels[int(torch.randint(len(self.kernels), ()))]
        size = waveform.numel() + rir.numel() - 1
        fft_size = 1 << (size - 1).bit_length()
        wet = torch.fft.irfft(
            torch.fft.rfft(waveform, n=fft_size) * torch.fft.rfft(rir, n=fft_size),
            n=fft_size,
        )[: waveform.numel()]
        wet = wet * torch.sqrt(energy / wet.square().sum().clamp_min(1e-12))
        return wet / wet.abs().max().clamp_min(1.0)


class ComposeAudio:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, waveform, label):
        for transform in self.transforms:
            waveform = transform(waveform, label)
        return waveform


class BackgroundMix:
    """Train-only background pool; supports whole-window or active-speech SNR."""

    def __init__(
        self,
        root,
        sample_rate=16000,
        probability=0.8,
        snr_db=(5.0, 20.0),
        excluded_ids=(),
        cache_size=32,
        active_snr=False,
        min_noise_floor_db=None,
        extra_roots=(),
    ):
        from ru_kws.data.manifest import audio_path

        if not 0 <= probability <= 1 or len(snr_db) != 2 or not all(torch.isfinite(torch.tensor(float(v))) for v in snr_db) or snr_db[0] > snr_db[1]:
            raise ValueError("Invalid background probability/SNR")
        self.root, self.sample_rate = Path(root), sample_rate
        self.probability, self.snr_db = probability, snr_db
        self.excluded_ids = set(excluded_ids)
        self.cache, self.cache_size = OrderedDict(), cache_size
        self.active_snr = bool(active_snr)
        self.min_noise_floor_db = float(min_noise_floor_db) if min_noise_floor_db is not None else None

        roots = [Path(root)] + [Path(r) for r in extra_roots]
        self.paths = []
        groups = set()
        for r_dir in roots:
            train_path = r_dir / "splits/train.jsonl"
            if not train_path.is_file():
                continue
            train = [json.loads(s) for s in train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
            source_manifest = r_dir / "sources/background_manifest.jsonl"
            sources = {}
            if source_manifest.exists():
                for line in source_manifest.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        source = json.loads(line)
                        if source["id"] in sources:
                            raise ValueError(f"Duplicate background source: {source['id']}")
                        sources[source["id"]] = source

            def allowed(row):
                if row.get("use_for_mixing", True) is not True:
                    return False
                parent = row.get("parent_id")
                if parent in sources:
                    return sources[parent].get("use_for_mixing") is True
                if row.get("sample_kind") == "procedural_noise":
                    return True
                if parent:
                    return False
                return row.get("sample_kind") != "source_crop"

            rows = [r for r in train if r["label"] == "background" and allowed(r)]
            if any(r.get("split", "train") != "train" for r in rows):
                raise ValueError("Invalid train background pool")
            for r in rows:
                self.paths.append(audio_path(r_dir, r["path"]))
                if r.get("source_group"):
                    groups.add(r["source_group"])

        if not self.paths:
            raise ValueError("Missing or invalid train background pool")
        _check_split_leakage(self.root, set(self.paths), groups, splits=("val", "test"))

    def __call__(self, waveform, label):
        if label in self.excluded_ids:
            return waveform
        if torch.rand(()).item() >= self.probability:
            if self.min_noise_floor_db is None:
                return waveform
            floor_db = self.min_noise_floor_db - torch.rand(()).item() * 15.0
            sigma = 10 ** (floor_db / 20.0)
            mixed = waveform + torch.randn_like(waveform) * sigma
            return mixed / mixed.abs().max().clamp_min(1.0)
        power = _active_power(waveform) if self.active_snr else waveform.square().mean()
        if power <= 1e-12:
            return waveform
        path = self.paths[int(torch.randint(len(self.paths), ()))]
        noise = _fit_loop_or_crop(_load_cached_audio(self.cache, self.cache_size, path, self.sample_rate), waveform.numel())
        noise_power = noise.square().mean()
        if noise_power <= 1e-12:
            return waveform
        snr = self.snr_db[0] + torch.rand(()).item() * (self.snr_db[1] - self.snr_db[0])
        mixed = waveform + noise * torch.sqrt(power / (noise_power * 10 ** (snr / 10)))
        return mixed / mixed.abs().max().clamp_min(1.0)


class SpeechContextMix:
    """Splice train-only unknown speech before/after commands inside the training window."""

    def __init__(
        self,
        root,
        num_samples,
        command_ids,
        sample_rate=16000,
        probability=0.55,
        right_edge_prob=0.35,
        context_rel_db=(-9.0, 3.0),
        interfering_prob=0.15,
        interfering_snr_db=(10.0, 22.0),
        cache_size=64,
        extra_roots=(),
    ):
        from ru_kws.data.manifest import audio_path

        self.root = Path(root)
        self.num_samples = int(num_samples)
        self.command_ids = set(command_ids)
        self.sample_rate = int(sample_rate)
        self.probability = float(probability)
        self.right_edge_prob = float(right_edge_prob)
        self.context_rel_db = context_rel_db
        self.interfering_prob = float(interfering_prob)
        self.interfering_snr_db = interfering_snr_db
        self.cache, self.cache_size = OrderedDict(), cache_size

        self.paths = []
        groups = set()
        for r_dir in [Path(root)] + [Path(r) for r in extra_roots]:
            train_path = r_dir / "splits/train.jsonl"
            if not train_path.is_file():
                continue
            train = [json.loads(s) for s in train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
            for r in train:
                if r.get("label") == "unknown" and r.get("split", "train") == "train":
                    self.paths.append(audio_path(r_dir, r["path"]))
                    if r.get("source_group"):
                        groups.add(r["source_group"])
        if not self.paths:
            raise ValueError("Missing train unknown pool for SpeechContextMix")
        _check_split_leakage(self.root, set(self.paths), groups, splits=("val", "test"))

    def _sample_unknown_rms_matched(self, target_rms: float) -> torch.Tensor:
        path = self.paths[int(torch.randint(len(self.paths), ()))]
        unk = _load_cached_audio(self.cache, self.cache_size, path, self.sample_rate)
        unk_power = _active_power(unk)
        if unk_power <= 1e-12:
            return unk
        rel_db = self.context_rel_db[0] + torch.rand(()).item() * (self.context_rel_db[1] - self.context_rel_db[0])
        scale = (target_rms * (10 ** (rel_db / 20.0))) / math.sqrt(float(unk_power.item()))
        return unk * scale

    def __call__(self, waveform, label):
        if label not in self.command_ids or waveform.numel() > self.num_samples:
            return waveform
        if torch.rand(()).item() >= self.probability:
            return waveform

        cmd_len = waveform.numel()
        slack = self.num_samples - cmd_len
        if slack == 0:
            return waveform

        if torch.rand(()).item() < self.right_edge_prob:
            max_gap = min(slack, round(0.35 * self.sample_rate))
            right_gap = int(torch.randint(0, max_gap + 1, ()))
            cmd_start = slack - right_gap
        else:
            cmd_start = int(torch.randint(0, slack + 1, ()))
        cmd_end = cmd_start + cmd_len

        out = torch.zeros(self.num_samples, dtype=waveform.dtype)
        out[cmd_start:cmd_end] = waveform

        cmd_rms = math.sqrt(max(float(_active_power(waveform).item()), 1e-12))
        min_ctx = round(0.30 * self.sample_rate)
        fade_n = round(0.015 * self.sample_rate)
        gap_min, gap_max = round(0.04 * self.sample_rate), round(0.22 * self.sample_rate)

        if cmd_start >= min_ctx + gap_min and torch.rand(()).item() < 0.75:
            gap = int(torch.randint(gap_min, min(gap_max, cmd_start - min_ctx) + 1, ()))
            avail = cmd_start - gap
            ctx = self._sample_unknown_rms_matched(cmd_rms)
            if ctx.numel() > avail:
                ctx = ctx[-avail:]
            ctx = _fade_edges(ctx, min(fade_n, ctx.numel() // 4))
            start_pos = avail - ctx.numel()
            out[start_pos:avail] = out[start_pos:avail] + ctx

        right_avail = self.num_samples - cmd_end
        if right_avail >= min_ctx + gap_min and torch.rand(()).item() < 0.65:
            gap = int(torch.randint(gap_min, min(gap_max, right_avail - min_ctx) + 1, ()))
            pos = cmd_end + gap
            avail = self.num_samples - pos
            ctx = self._sample_unknown_rms_matched(cmd_rms)
            if ctx.numel() > avail:
                ctx = ctx[:avail]
            ctx = _fade_edges(ctx, min(fade_n, ctx.numel() // 4))
            out[pos : pos + ctx.numel()] = out[pos : pos + ctx.numel()] + ctx

        if torch.rand(()).item() < self.interfering_prob:
            path = self.paths[int(torch.randint(len(self.paths), ()))]
            interf = _fit_loop_or_crop(_load_cached_audio(self.cache, self.cache_size, path, self.sample_rate), self.num_samples)
            i_power = interf.square().mean()
            if i_power > 1e-12:
                snr = self.interfering_snr_db[0] + torch.rand(()).item() * (self.interfering_snr_db[1] - self.interfering_snr_db[0])
                out = out + interf * (cmd_rms / math.sqrt(float(i_power.item()) * (10 ** (snr / 10.0))))

        return out / out.abs().max().clamp_min(1.0)


class RandomMicEQ:
    """Simulate microphone/room spectral coloration with random HPF/LPF/tilt/shelf."""

    def __init__(self, sample_rate=16000, probability=0.65, excluded_ids=()):
        self.sample_rate = int(sample_rate)
        self.probability = float(probability)
        self.excluded_ids = set(excluded_ids)
        self._freqs_cache = {}

    def __call__(self, waveform, label):
        if label in self.excluded_ids or torch.rand(()).item() >= self.probability:
            return waveform
        energy = waveform.square().sum()
        if energy <= 1e-12:
            return waveform
        n = waveform.numel()
        if n not in self._freqs_cache:
            self._freqs_cache[n] = torch.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        freqs = self._freqs_cache[n].to(waveform.device)

        f_hp = 80.0 + torch.rand(()).item() * 270.0
        f_lp = 3200.0 + torch.rand(()).item() * 4300.0
        safe_f = freqs.clamp_min(1.0)
        hp = 1.0 / torch.sqrt(1.0 + (f_hp / safe_f).pow(4))
        hp[0] = 0.0
        lp = 1.0 / torch.sqrt(1.0 + (freqs / f_lp).pow(4))

        tilt_db = (torch.rand(()).item() * 2.0 - 1.0) * 5.0
        mid_boost_db = (torch.rand(()).item() * 2.0 - 1.0) * 4.0
        log_f = torch.log2(safe_f / 1000.0)
        tilt = 10.0 ** ((tilt_db * (log_f / 3.0)) / 20.0)
        mid_shape = torch.exp(-0.5 * ((log_f - 0.3) / 1.1).square())
        mid = 10.0 ** ((mid_boost_db * mid_shape) / 20.0)

        mag = hp * lp * tilt * mid
        spec = torch.fft.rfft(waveform) * mag
        filtered = torch.fft.irfft(spec, n=n)
        filtered = filtered * torch.sqrt(energy / filtered.square().sum().clamp_min(1e-12))
        return filtered / filtered.abs().max().clamp_min(1.0)


class RandomSoftClip:
    """Soft tanh saturation simulating cheap mic AGC or overdrive."""

    def __init__(self, probability=0.25, drive_range=(1.2, 3.0), excluded_ids=()):
        self.probability = float(probability)
        self.drive_range = drive_range
        self.excluded_ids = set(excluded_ids)

    def __call__(self, waveform, label):
        if label in self.excluded_ids or torch.rand(()).item() >= self.probability:
            return waveform
        peak = waveform.abs().max().item()
        if peak <= 1e-6:
            return waveform
        drive = self.drive_range[0] + torch.rand(()).item() * (self.drive_range[1] - self.drive_range[0])
        normed = waveform / peak
        saturated = torch.tanh(normed * drive) / math.tanh(drive)
        return saturated * peak


class SilenceBackgroundAugment:
    """Augment background class with exact silence and very quiet room-noise floors."""

    def __init__(self, background_ids, silence_prob=0.15, low_level_prob=0.35, low_db_range=(-75.0, -45.0)):
        self.background_ids = set(background_ids)
        self.silence_prob = float(silence_prob)
        self.low_level_prob = float(low_level_prob)
        self.low_db_range = low_db_range

    def __call__(self, waveform, label):
        if label not in self.background_ids:
            return waveform
        u = torch.rand(()).item()
        if u < self.silence_prob:
            if torch.rand(()).item() < 0.5:
                return torch.zeros_like(waveform)
            sigma = 10 ** (-85.0 / 20.0)
            return torch.randn_like(waveform) * sigma
        if u < self.silence_prob + self.low_level_prob:
            rms = math.sqrt(max(float(waveform.square().mean().item()), 1e-14))
            target_db = self.low_db_range[0] + torch.rand(()).item() * (self.low_db_range[1] - self.low_db_range[0])
            target_rms = 10 ** (target_db / 20.0)
            scaled = waveform * (target_rms / rms)
            return scaled / scaled.abs().max().clamp_min(1.0)
        return waveform


def build_speech_context_augmentation(root, split, command_ids, config, extra_roots=()):
    options = config.get("augmentation", {}).get("speech_context", {})
    if split != "train" or not options.get("enabled", False):
        return None
    return SpeechContextMix(
        root,
        num_samples=round(config["audio"]["sample_rate"] * config["audio"]["window_seconds"]),
        command_ids=command_ids,
        sample_rate=config["audio"]["sample_rate"],
        probability=options.get("probability", 0.55),
        right_edge_prob=options.get("right_edge_prob", 0.35),
        context_rel_db=options.get("context_rel_db", (-9.0, 3.0)),
        interfering_prob=options.get("interfering_prob", 0.15),
        interfering_snr_db=options.get("interfering_snr_db", (10.0, 22.0)),
        extra_roots=extra_roots,
    )


def build_augmentation(root, split, labels, config, extra_roots=()):
    if split != "train":
        return None
    transforms = []
    options = config.get("augmentation", {}).get("reverb", {})
    if options.get("enabled", False):
        transforms.append(
            RandomReverb(
                root,
                options.get("manifest", "augmentation/mit_rirs/manifest.jsonl"),
                sample_rate=config["audio"]["sample_rate"],
                probability=options.get("probability", 0.5),
                max_rir_seconds=options.get("max_rir_seconds", 1.0),
                excluded_ids=[labels[name] for name in options.get("exclude_labels", ["background"])],
            )
        )
    options = config.get("augmentation", {}).get("mic_eq", {})
    if options.get("enabled", False):
        transforms.append(
            RandomMicEQ(
                sample_rate=config["audio"]["sample_rate"],
                probability=options.get("probability", 0.65),
                excluded_ids=[labels[name] for name in options.get("exclude_labels", [])],
            )
        )
    options = config.get("augmentation", {}).get("soft_clip", {})
    if options.get("enabled", False):
        transforms.append(
            RandomSoftClip(
                probability=options.get("probability", 0.25),
                drive_range=options.get("drive_range", [1.2, 3.0]),
                excluded_ids=[labels[name] for name in options.get("exclude_labels", ["background"])],
            )
        )
    options = config.get("augmentation", {}).get("background", {})
    if options.get("enabled", False):
        transforms.append(
            BackgroundMix(
                root,
                sample_rate=config["audio"]["sample_rate"],
                probability=options.get("probability", 0.8),
                snr_db=options.get("snr_db", [5.0, 20.0]),
                excluded_ids=[labels[name] for name in options.get("exclude_labels", ["background"])],
                active_snr=options.get("active_snr", False),
                min_noise_floor_db=options.get("min_noise_floor_db"),
                extra_roots=extra_roots,
            )
        )
    options = config.get("augmentation", {}).get("silence_bg", {})
    if options.get("enabled", False) and "background" in labels:
        transforms.append(
            SilenceBackgroundAugment(
                background_ids=[labels["background"]],
                silence_prob=options.get("silence_prob", 0.15),
                low_level_prob=options.get("low_level_prob", 0.35),
                low_db_range=options.get("low_db_range", [-75.0, -45.0]),
            )
        )
    options = config.get("augmentation", {}).get("gain", {})
    if options.get("enabled", False):
        transforms.append(
            RandomGain(
                probability=options.get("probability", 0.8),
                gain_db=options.get("gain_db", [-6.0, 6.0]),
            )
        )
    return ComposeAudio(transforms) if transforms else None


class SpecAugment(torch.nn.Module):
    """Qualcomm mask policy, independently per item, on [B,1,F,T] log-mel."""

    def __init__(
        self,
        frequency_masking_para=7,
        time_masking_para=20,
        frequency_mask_num=2,
        time_mask_num=2,
        fill_mode="zero",
    ):
        super().__init__()
        if fill_mode not in ("zero", "mean"):
            raise ValueError("fill_mode must be 'zero' or 'mean'")
        self.fill_mode = fill_mode
        self.settings = (
            (2, frequency_masking_para, frequency_mask_num),
            (3, time_masking_para, time_mask_num),
        )
        if any(type(v) is not int or v < 0 for _, bound, count in self.settings for v in (bound, count)):
            raise ValueError("Mask parameters must be nonnegative integers")

    def forward(self, features):
        if not self.training:
            return features
        if features.ndim != 4 or features.shape[1] != 1:
            raise ValueError("Expected [B,1,F,T] log-mel")
        result = features.clone()
        fill_val = features.mean(dim=(2, 3), keepdim=True) if self.fill_mode == "mean" else 0.0
        for axis, bound, count in self.settings:
            length = features.shape[axis]
            positions = torch.arange(length, device=features.device)[None, :]
            for _ in range(count):
                if bound == 0:
                    continue
                widths = torch.randint(min(bound, length + 1), (features.shape[0], 1), device=features.device)
                starts = (torch.rand(features.shape[0], 1, device=features.device) * (length - widths + 1)).long()
                mask = (positions >= starts) & (positions < starts + widths)
                shape = [features.shape[0], 1, 1, 1]
                shape[axis] = length
                mask_t = mask.reshape(shape)
                if self.fill_mode == "mean":
                    result = torch.where(mask_t, fill_val, result)
                else:
                    result = result.masked_fill(mask_t, 0.0)
        return result


def build_specaugment(config):
    options = dict(config.get("augmentation", {}).get("specaugment", {}))
    if not options.pop("enabled", False):
        return None
    options.setdefault(
        "frequency_masking_para",
        {8: 0, 12: 1, 16: 3, 24: 5, 48: 7, 64: 7, 80: 7}[config["model"]["base_c"]],
    )
    return SpecAugment(**options)
