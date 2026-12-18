"""Evaluate v004 clips with argmax, including three paired conditions for one speaker."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ru_kws.audio.frontend import build_frontend
from ru_kws.audio.io import load_audio
from ru_kws.checkpoint import load_checkpoint, write_json
from ru_kws.config import choose_device
from ru_kws.data.collate import PadCropCollate
from ru_kws.data.manifest import audio_path, manifest_hash, read_labels, read_manifest
from ru_kws.evaluation.clips import classification_metrics
from ru_kws.models.factory import build_model


def false_commands(rows, predictions, commands):
    """Fraction of negative clips predicted as any command, regardless of confidence."""
    groups = {name: [] for name in ("unknown", "background", "f5_hardunk")}
    for row, pred in zip(rows, predictions, strict=True):
        if row["label"] not in ("unknown", "background"):
            continue
        is_command = pred in commands
        groups[row["label"]].append(is_command)
        if row["id"].startswith("f5_hardunk_"):
            groups["f5_hardunk"].append(is_command)
    return {key: {"count": sum(flags), "total": len(flags),
                  "rate": sum(flags) / len(flags) if flags else None}
            for key, flags in groups.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.data_root
    ckpt = load_checkpoint(args.checkpoint)
    config, labels = ckpt["config"], read_labels(root)
    if labels != ckpt["labels"]:
        parser.error("Dataset label mapping differs from checkpoint")
    device = choose_device(args.device)
    model = build_model(config, len(labels))
    state = "ema_state_dict" if ckpt.get("ema_state_dict") else "model_state_dict"
    model.load_state_dict(ckpt[state])
    network = torch.nn.Sequential(build_frontend(config), model).to(device).eval()
    report = evaluate_network(network, root, config, labels, device)
    report.update(checkpoint=str(args.checkpoint), epoch=ckpt["epoch"], weights=state,
                  training_manifest_sha256=ckpt.get("manifest_sha256"))
    write_json(args.output, report)


@torch.inference_mode()
def evaluate_network(network, root, config, labels, device, *, predictions_out=None):
    """Evaluate an eight-class waveform classifier under the shared argmax protocol."""
    commands = {v for k, v in labels.items() if k not in ("unknown", "background")}
    path = root / "evaluation" / "vanya_test.jsonl"
    vanya = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    if len(vanya) != 60 or any(labels[r["label"]] not in commands for r in vanya):
        raise ValueError("Expected 60 command recordings in vanya_test.jsonl")
    test = read_manifest(root, "test", labels)
    rate = config["audio"]["sample_rate"]
    samples = round(rate * config["audio"]["window_seconds"])
    collate = PadCropCollate(samples, commands)
    report = dict(config=config, decision="argmax", device=str(device),
                  test_sha256=manifest_hash(root, "test"),
                  vanya_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    for name in ("test", "vanya_center", "vanya_quarter", "vanya_right"):
        rows = test if name == "test" else vanya
        confusion = torch.zeros(len(labels), len(labels), dtype=torch.long)
        predictions = []
        for start in range(0, len(rows), 32):
            batch = []
            for row in rows[start:start + 32]:
                wav = load_audio(audio_path(root, row["path"]), rate)
                if name == "vanya_right" and wav.numel() < samples:
                    wav = torch.nn.functional.pad(wav, (samples - wav.numel(), 0))
                batch.append((wav, labels[row["label"]]))
            waves, truth = collate(batch)
            if name == "vanya_quarter":
                waves *= 0.25
            scores = network(waves.to(device))
            if scores.shape != (len(batch), len(labels)) or not torch.isfinite(scores).all():
                raise ValueError(f"Invalid logits for {name} at row {start}")
            pred = scores.argmax(1).cpu()
            predictions.extend(pred.tolist())
            confusion += torch.bincount(truth * len(labels) + pred,
                                       minlength=len(labels)**2).reshape_as(confusion)
        metrics = classification_metrics(confusion, labels)
        if predictions_out is not None:
            predictions_out[name] = [
                dict(path=r["path"], truth=r["label"], prediction=metrics["class_order"][p])
                for r, p in zip(rows, predictions, strict=True)
            ]
        if name == "test":
            metrics["false_commands"] = false_commands(rows, predictions, commands)
        else:
            # The speaker diagnostic has no negatives. An eight-class macro-F1 would penalize absent classes.
            del metrics["macro_f1"]
        report[name] = metrics
        print(f"{name}: {int(confusion.trace())}/{len(rows)} ({metrics['accuracy']:.2%})")
    for key, group in report["test"]["false_commands"].items():
        print(f"false commands, {key}: {group['count']}/{group['total']}")
    return report


if __name__ == "__main__":
    main()
