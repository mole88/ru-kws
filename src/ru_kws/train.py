"""Run: python -m ru_kws.train --help."""
import argparse
from collections import Counter
import csv
import json
import platform
from pathlib import Path
import subprocess

import torch
import torchaudio
import yaml

from ru_kws.audio.frontend import build_frontend
from ru_kws.checkpoint import save_checkpoint, write_json
from ru_kws.config import choose_device, load_config, seed_everything
from ru_kws.data.augmentation import build_specaugment
from ru_kws.data.dataset import make_loader
from ru_kws.data.manifest import manifest_hash, read_labels
from ru_kws.data.validate import validate_dataset
from ru_kws.models.factory import build_model
from ru_kws.training.engine import ModelEMA, build_scheduler, run_epoch


def _load_teacher_logits(path: Path, dataset, num_classes: int):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "logits_by_id" in payload:
        by_id = payload["logits_by_id"]
        tensor = torch.stack([by_id[r["id"]].float() for r in dataset.records])
    elif isinstance(payload, dict) and "logits" in payload:
        tensor = payload["logits"].float()
    elif torch.is_tensor(payload):
        tensor = payload.float()
    else:
        raise ValueError(f"Unsupported teacher logits format in {path}")
    if tensor.shape != (len(dataset), num_classes):
        raise ValueError(f"Teacher logits shape {tuple(tensor.shape)} != ({len(dataset)}, {num_classes})")
    return tensor


class _TeacherWrappedDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, teacher_logits):
        self.base_dataset = base_dataset
        self.teacher_logits = teacher_logits
        self.records = base_dataset.records
        self.dropped_records = base_dataset.dropped_records

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        waveform, label = self.base_dataset[index]
        return waveform, label, self.teacher_logits[index]


def _wrap_teacher_loader(loader, teacher_logits):
    wrapped_ds = _TeacherWrappedDataset(loader.dataset, teacher_logits)
    base_collate = loader.collate_fn

    def kd_collate(batch):
        audio, labels = base_collate([(w, lbl) for w, lbl, _ in batch])
        t_logits = torch.stack([t for _, _, t in batch])
        return audio, labels, t_logits

    is_random = loader.sampler is None or isinstance(loader.sampler, torch.utils.data.RandomSampler)
    return torch.utils.data.DataLoader(
        wrapped_ds,
        batch_size=loader.batch_size,
        shuffle=is_random,
        sampler=None if is_random else loader.sampler,
        num_workers=loader.num_workers,
        collate_fn=kd_collate,
    )


def _compute_class_weights(settings: dict, dataset, labels: dict, device) -> torch.Tensor | None:
    cw = settings.get("class_weights")
    if not cw:
        return None
    names = sorted(labels, key=labels.get)
    if cw == "balanced":
        counts = Counter(r["label"] for r in dataset.records)
        power = float(settings.get("class_weight_power", 0.5))
        raw = [1.0 / (max(counts.get(name, 1), 1) ** power) for name in names]
    elif isinstance(cw, dict):
        raw = [float(cw.get(name, 1.0)) for name in names]
    else:
        raise ValueError("training.class_weights must be null, 'balanced', or {label: float}")
    t = torch.tensor(raw, dtype=torch.float32, device=device)
    return t / t.mean()


def main():
    parser = argparse.ArgumentParser(description="Train BC-ResNet on a JSONL command dataset")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    args = parser.parse_args()
    config = load_config(args.config)
    labels = read_labels(args.data_root)
    device = choose_device(args.device)
    seed_everything(config["seed"])
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("run-dir must be empty; choose a new directory")

    validation = validate_dataset(args.data_root, config["audio"]["window_seconds"], splits=("train", "val"))
    train_loader = make_loader(args.data_root, "train", labels, config)
    val_loader = make_loader(args.data_root, "val", labels, config)

    settings = config["training"]
    teacher_path = settings.get("teacher_logits_path")
    if teacher_path:
        t_logits = _load_teacher_logits(Path(teacher_path), train_loader.dataset, len(labels))
        train_loader = _wrap_teacher_loader(train_loader, t_logits)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("metadata", "checkpoints", "training"):
        (args.run_dir / folder).mkdir()
    write_json(args.run_dir / "metadata" / "validation.json", validation)
    (args.run_dir / "metadata" / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(args.run_dir / "metadata" / "labels.json", labels)
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    write_json(
        args.run_dir / "metadata" / "environment.json",
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchaudio": str(torchaudio.__version__),
            "device": str(device),
            "git_revision": revision,
        },
    )
    fingerprints = {s: manifest_hash(args.data_root, s) for s in ("train", "val")}
    write_json(
        args.run_dir / "metadata" / "dataset_summary.json",
        {
            "data_root": str(args.data_root.resolve()),
            "extra_train_roots": [str(Path(p).resolve()) for p in config.get("data", {}).get("extra_train_roots", [])],
            "manifest_sha256": fingerprints,
            "train_count": len(train_loader.dataset),
            "val_count": len(val_loader.dataset),
            "dropped_records": {
                "train": train_loader.dataset.dropped_records,
                "val": val_loader.dataset.dropped_records,
            },
        },
    )

    model = build_model(config, len(labels)).to(device)
    frontend = build_frontend(config).to(device)
    specaugment = build_specaugment(config)
    if specaugment is not None:
        specaugment = specaugment.to(device)

    opt_name = settings.get("optimizer", "adam").lower()
    if opt_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=settings["learning_rate"],
            weight_decay=float(settings.get("weight_decay", 0.0)),
        )
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings["learning_rate"],
            weight_decay=float(settings.get("weight_decay", 1e-2)),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    class_weights = _compute_class_weights(settings, train_loader.dataset, labels, device)
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=settings["label_smoothing"],
    )
    sched_kind, scheduler = build_scheduler(optimizer, settings)
    ema_decay = float(settings.get("ema_decay", 0.0))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    grad_clip = settings.get("grad_clip_norm")
    use_amp = bool(settings.get("amp", False))
    mixup_alpha = float(settings.get("mixup_alpha", 0.0))
    mixup_prob = float(settings.get("mixup_prob", 0.0))
    kd_alpha = float(settings.get("kd_alpha", 0.0))
    kd_temp = float(settings.get("kd_temperature", 2.0))

    best_loss, stale = float("inf"), 0
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    with (args.run_dir / "training" / "history.csv").open("w", newline="", encoding="utf-8") as history:
        writer = csv.DictWriter(
            history,
            fieldnames=["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "next_lr"],
        )
        writer.writeheader()
        for epoch in range(1, settings["max_epochs"] + 1):
            train_metrics = run_epoch(
                model,
                frontend,
                train_loader,
                criterion,
                device,
                optimizer,
                specaugment,
                ema=ema,
                grad_clip_norm=grad_clip,
                use_amp=use_amp,
                mixup_alpha=mixup_alpha,
                mixup_prob=mixup_prob,
                label_smoothing=settings["label_smoothing"],
                class_weights=class_weights,
                kd_alpha=kd_alpha,
                kd_temperature=kd_temp,
            )
            eval_model = ema.ema if ema is not None else model
            val_metrics = run_epoch(eval_model, frontend, val_loader, criterion, device)
            if sched_kind == "plateau":
                scheduler.step(val_metrics["loss"])
            else:
                scheduler.step()
            improved = val_metrics["loss"] < best_loss
            if improved:
                best_loss, stale = val_metrics["loss"], 0
            else:
                stale += 1
            payload = {
                "format_version": 1,
                "epoch": epoch,
                "config": config,
                "labels": labels,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_loss,
                "val_metrics": val_metrics,
                "manifest_sha256": fingerprints,
            }
            save_checkpoint(args.run_dir / "checkpoints" / "last.pt", payload)
            if improved:
                save_checkpoint(args.run_dir / "checkpoints" / "best.pt", payload)
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "next_lr": optimizer.param_groups[0]["lr"],
                }
            )
            history.flush()
            print(
                f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}; "
                f"val loss={val_metrics['loss']:.4f}; val accuracy={val_metrics['accuracy']:.4f}"
                + (" [best]" if improved else ""),
                flush=True,
            )
            if stale >= settings["early_stopping_patience"]:
                print("Early stopping", flush=True)
                break
    print(f"Best checkpoint: {args.run_dir / 'checkpoints' / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
