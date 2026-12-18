from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ru_kws.audio.io import load_audio
from ru_kws.data.augmentation import (
    build_augmentation,
    build_speech_context_augmentation,
    build_speed_augmentation,
)
from ru_kws.data.collate import PadCropCollate
from ru_kws.data.filtering import filter_long_commands
from ru_kws.data.manifest import audio_path, read_labels, read_manifest


def _heldout_keys(primary_root: Path, labels: dict, splits=("val", "test")) -> set[tuple[str, str]]:
    keys = set()
    for split in splits:
        manifest_file = Path(primary_root) / "splits" / f"{split}.jsonl"
        if not manifest_file.is_file():
            continue
        for row in read_manifest(primary_root, split, labels):
            for field in ("sha256", "speaker_group", "parent_id", "source_group"):
                val = row.get(field)
                if val is not None and val != "":
                    keys.add((field, val))
    return keys


class AudioCommandsDataset(Dataset):
    def __init__(self, root, split, labels, sample_rate=16000, window_seconds=3.0, extra_roots=()):
        self.root, self.labels, self.sample_rate = Path(root), labels, sample_rate
        primary_records, dropped = filter_long_commands(
            self.root, read_manifest(self.root, split, labels), split, window_seconds, sample_rate
        )
        self.records = [{**r, "_root": self.root} for r in primary_records]
        self.dropped_records = dropped

        if extra_roots and split != "train":
            raise ValueError("extra_roots is only permitted for the train split")
        if extra_roots:
            heldout = _heldout_keys(self.root, labels)
            for extra in extra_roots:
                extra_path = Path(extra)
                if read_labels(extra_path) != labels:
                    raise ValueError(f"Label mismatch in extra train root: {extra_path}")
                extra_rows, extra_dropped = filter_long_commands(
                    extra_path, read_manifest(extra_path, "train", labels), "train", window_seconds, sample_rate
                )
                self.dropped_records += extra_dropped
                for r in extra_rows:
                    for field in ("sha256", "speaker_group", "parent_id", "source_group"):
                        val = r.get(field)
                        if val is not None and val != "" and (field, val) in heldout:
                            raise ValueError(f"Extra train root {extra_path} overlaps heldout {field}={val}")
                    self.records.append({**r, "_root": extra_path})

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        row_root = row.get("_root", self.root)
        waveform = load_audio(audio_path(row_root, row["path"]), self.sample_rate)
        return waveform, self.labels[row["label"]]


def make_loader(root, split, labels, config):
    extra_roots = tuple(config.get("data", {}).get("extra_train_roots", []) if split == "train" else ())
    dataset = AudioCommandsDataset(
        root,
        split,
        labels,
        config["audio"]["sample_rate"],
        config["audio"]["window_seconds"],
        extra_roots=extra_roots,
    )
    command_ids = {idx for name, idx in labels.items() if name not in {"unknown", "background"}}

    sampler = None
    shuffle = split == "train"
    if split == "train" and config.get("training", {}).get("class_balanced_sampling", False):
        counts = Counter(r["label"] for r in dataset.records)
        power = float(config["training"].get("balance_power", 0.5))
        weights = torch.tensor([1.0 / (counts[r["label"]] ** power) for r in dataset.records], dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        shuffle = False

    right_edge_prob = float(config.get("augmentation", {}).get("right_edge_prob", 0.0))
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config["training"].get("num_workers", 0),
        collate_fn=PadCropCollate(
            round(config["audio"]["sample_rate"] * config["audio"]["window_seconds"]),
            command_ids,
            training=split == "train",
            augmentation=build_augmentation(root, split, labels, config, extra_roots=extra_roots),
            speed_augmentation=build_speed_augmentation(split, command_ids, config),
            context_augmentation=build_speech_context_augmentation(
                root, split, command_ids, config, extra_roots=extra_roots
            ),
            right_edge_prob=right_edge_prob,
            sample_rate=config["audio"]["sample_rate"],
        ),
    )
