"""Train two BC-ResNet classifiers on exactly the same augmented batches."""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ru_kws.audio.frontend import build_frontend
from ru_kws.checkpoint import load_checkpoint, save_checkpoint, write_json
from ru_kws.config import choose_device, load_config, seed_everything
from ru_kws.data.augmentation import build_specaugment
from ru_kws.data.dataset import make_loader
from ru_kws.data.manifest import manifest_hash, read_labels
from ru_kws.data.validate import validate_dataset
from ru_kws.models.factory import build_model
from ru_kws.training.engine import build_scheduler


class Trial:
    def __init__(self, cfg, labels, device):
        seed_everything(cfg["seed"])
        self.config = cfg
        self.model = build_model(cfg, len(labels)).to(device)
        settings = cfg["training"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=settings["learning_rate"],
                                           weight_decay=settings["weight_decay"])
        kind, self.scheduler = build_scheduler(self.optimizer, settings)
        if kind != "cosine" or settings["optimizer"] != "adamw":
            raise ValueError("This comparison uses AdamW with cosine decay")
        self.amp = settings["amp"] and device.type == "cuda"
        self.dtype = torch.bfloat16 if self.amp and torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp and self.dtype == torch.float16)
        self.loss = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
        self.best = None

    def snapshot(self):
        return {key: getattr(self, key).state_dict() for key in ("model", "optimizer", "scheduler", "scaler")}

    def restore(self, state):
        for key in ("model", "optimizer", "scheduler", "scaler"):
            getattr(self, key).load_state_dict(state[key])
        self.best = state["best"]

    def step(self, features, labels):
        train = self.model.training
        if train:
            self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(features.device.type, dtype=self.dtype, enabled=train and self.amp):
            logits = self.model(features)
            loss = self.loss(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        if train:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config["training"]["grad_clip_norm"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
        return loss.item() * len(labels), int((logits.argmax(1) == labels).sum())


def epoch_pass(trials, frontend, masks, loader, device, train):
    totals = {name: [0., 0] for name in trials}
    for trial in trials.values():
        trial.model.train(train)
    n = 0
    start = time.monotonic()
    with torch.set_grad_enabled(train):
        for i, (wave, target) in enumerate(loader, 1):
            # One fp32 frontend and one realization of SpecAugment for both models.
            x = frontend(wave.to(device))
            if train and masks is not None:
                x = masks(x)
            y = target.to(device)
            n += len(y)
            for name, trial in trials.items():
                loss, correct = trial.step(x, y)
                totals[name][0] += loss
                totals[name][1] += correct
            if train and (i == 25 or i % 100 == 0):
                eta = (time.monotonic() - start) * (len(loader) / i - 1)
                print(f"{i}/{len(loader)} · validation in ~{eta/60:.1f} min", flush=True)
    return {k: {"loss": loss/n, "accuracy": correct/n} for k, (loss, correct) in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/multiscale.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["pair", "control", "multiscale"], default="pair")
    parser.add_argument("--minutes", type=float, default=0, help="Soft budget per session, zero for all epochs")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["model"]["name"] != "bcresnet_multiscale" or args.minutes < 0:
        parser.error("Use multiscale.yaml and a nonnegative time budget")
    root, run = args.data_root, args.run_dir
    settings = cfg["training"]
    labels = read_labels(root)
    device = choose_device(args.device)
    control = copy.deepcopy(cfg)
    control["model"]["name"] = "bcresnet"
    trials = {key: Trial(c, labels, device) for key, c in (("control", control), ("multiscale", cfg))
              if args.mode in ("pair", key)}
    fingerprints = {s: manifest_hash(root, s) for s in ("train", "val", "test")}
    identity = dict(config=cfg, labels=labels, manifest_sha256=fingerprints, mode=args.mode)
    run.mkdir(parents=True, exist_ok=True)
    last = run / "pair_last.pt"
    history = []
    if last.exists():
        payload = load_checkpoint(last)
        if payload["identity"] != identity:
            raise ValueError("Different data or configuration. Choose a new run directory.")
        history = payload["history"]
        for name, trial in trials.items():
            trial.restore(payload["states"][name])
        del payload
        print("Restored epochs", len(history), flush=True)
    elif any(run.iterdir()):
        raise ValueError("Run directory is not empty and has no pair_last.pt")
    def publish():
        for name, trial in trials.items():
            save_checkpoint(run / f"{name}_best.pt", trial.best)
        write_json(run / "history.json", history)

    def done():
        return len(history) >= settings["max_epochs"] or all(
            len(history) - t.best["epoch"] >= settings["early_stopping_patience"] for t in trials.values()
        )

    if history:
        publish()
        if done():
            return
    validate_dataset(root, cfg["audio"]["window_seconds"])
    train, val = [make_loader(root, s, labels, cfg) for s in ("train", "val")]
    frontend = build_frontend(cfg).to(device).eval()
    masks = build_specaugment(cfg)
    if masks is not None:
        masks.to(device)
    start = time.monotonic()
    for epoch in range(len(history)+1, settings["max_epochs"]+1):
        seed_everything(cfg["seed"] + epoch)
        tick = time.monotonic()
        lr = next(iter(trials.values())).optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch} · {device} · lr={lr:.6f}", flush=True)
        training = epoch_pass(trials, frontend, masks, train, device, True)
        validation = epoch_pass(trials, frontend, masks, val, device, False)
        for name, trial in trials.items():
            trial.scheduler.step()
            metrics = validation[name]
            if trial.best is None or metrics["loss"] < trial.best["best_val_loss"]:
                trial.best = dict(format_version=1, config=trial.config, labels=labels, epoch=epoch,
                                  manifest_sha256=fingerprints, val_metrics=metrics, best_val_loss=metrics["loss"],
                                  model_state_dict={k: v.detach().cpu().clone() for k, v in trial.model.state_dict().items()})
            print(f"{name:10}  val loss {metrics['loss']:.4f}  accuracy {metrics['accuracy']:.2%}  "
                  f"best epoch {trial.best['epoch']}", flush=True)
        history.append(dict(epoch=epoch, lr=lr, train=training, val=validation, seconds=time.monotonic()-tick))
        states = {name: {**t.snapshot(), "best": t.best} for name, t in trials.items()}
        save_checkpoint(last, dict(format_version=1, identity=identity, history=history, states=states))
        publish()
        elapsed = time.monotonic() - tick
        print(f"Checkpoint saved · {elapsed/60:.1f} min", flush=True)
        if done() or (args.minutes and time.monotonic() - start + elapsed > args.minutes * 60):
            break


if __name__ == "__main__":
    main()
