"""Short-context multilingual Whisper teacher and paired BC-ResNet fine-tuning."""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import whisper
from whisper.audio import mel_filters
from whisper.model import AudioEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_commands import evaluate_network
from ru_kws.audio.frontend import build_frontend
from ru_kws.checkpoint import load_checkpoint, save_checkpoint, write_json
from ru_kws.config import seed_everything
from ru_kws.data.augmentation import build_specaugment
from ru_kws.data.dataset import make_loader
from ru_kws.data.manifest import manifest_hash, read_labels
from ru_kws.evaluation.clips import classification_metrics
from ru_kws.models.factory import build_model


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Teacher(nn.Module):
    def __init__(self, encoder, classes):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        encoder.positional_embedding = encoder.positional_embedding[:150].clone()
        encoder.blocks[-2:].requires_grad_(True)
        encoder.ln_post.requires_grad_(True)
        width = encoder.positional_embedding.shape[-1]
        self.attention = nn.Linear(width, 1, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.15), nn.Linear(width, classes))
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.register_buffer("filters", mel_filters("cpu", 80), persistent=False)

    def features(self, wave):
        # Whisper's dynamic range limit is local to each clip, including in batches.
        with torch.autocast(wave.device.type, enabled=False):
            spec = torch.stft(wave.float(), 400, 160, window=self.window, return_complex=True)
            log = (self.filters @ spec[..., :-1].abs().square()).clamp_min(1e-10).log10()
            return (torch.maximum(log, log.amax((-2, -1), keepdim=True) - 8) + 4) / 4

    def forward(self, wave):
        frames = self.encoder(self.features(wave))
        weights = self.attention(frames).float().softmax(dim=1)
        return self.head((frames.float() * weights).sum(dim=1))


def load_teacher(path, classes):
    if sha(path) != whisper._MODELS["small"].split("/")[-2]:
        raise ValueError("Invalid Whisper Small weights")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    # Only instantiate the audio encoder. The decoder never enters GPU memory.
    encoder = AudioEncoder(80, 1500, 768, 12, 12)
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in payload["model_state_dict"].items()
                             if k.startswith("encoder.")})
    return Teacher(encoder, classes)


def objective(logits, y, weights, soft=None, temperature=3., alpha=.6):
    ce = F.cross_entropy(logits.float(), y, weight=weights)
    if soft is None:
        return ce
    kl = F.kl_div(F.log_softmax(logits.float()/temperature, dim=1),
                  F.softmax(soft.float()/temperature, dim=1), reduction="batchmean")
    return (1-alpha)*ce + alpha*temperature**2*kl


def snapshot(model):
    if isinstance(model, Teacher):
        state = {k: v for k, v in model.named_parameters() if v.requires_grad}
    else:
        state = model.state_dict()
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def restore(model, state):
    if isinstance(model, Teacher):
        if set(state) != {k for k, v in model.named_parameters() if v.requires_grad}:
            raise ValueError("Incomplete teacher delta")
        model.load_state_dict(state, strict=False)
    else:
        model.load_state_dict(state)


def input_rng(device, state=None):
    if device.type == "cuda":
        if state is None:
            return torch.cuda.get_rng_state(device)
        torch.cuda.set_rng_state(state, device)
    elif state is None:
        return torch.get_rng_state()
    else:
        torch.set_rng_state(state)


def train_epoch(models, optimizers, scalers, loader, device, weights, teacher, frontend, masks):
    paired = "kd" in models
    for model in models.values():
        model.train()
    totals = dict.fromkeys(models, 0.)
    start = time.monotonic()
    count = 0
    for i, (wave, y) in enumerate(loader, 1):
        wave, y = wave.to(device), y.to(device)
        soft = None
        x = wave
        if paired:
            with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
                soft = teacher(wave).float()
            x = frontend(wave)
            if masks is not None:
                x = masks(x)
            rng = input_rng(device)
        for name, model in models.items():
            optimizer, scaler = optimizers[name], scalers[name]
            optimizer.zero_grad(set_to_none=True)
            if paired:
                input_rng(device, rng)  # Match dropout across both students.
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = objective(logits, y, weights, soft if name == "kd" else None)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {name} loss at batch {i}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            totals[name] += loss.item()*len(y)
        count += len(y)
        if i in (1, 25) or i % 100 == 0:
            minutes = (time.monotonic()-start)*(len(loader)/i-1)/60
            print(f"  {i}/{len(loader)} · validation in ~{minutes:.1f} min")
    return {k: v/count for k, v in totals.items()}


@torch.inference_mode()
def validate(network, loader, labels, device):
    network.eval()
    n = len(labels)
    cm = torch.zeros(n, n, dtype=torch.long)
    total = 0.
    for wave, y in loader:
        logits = network(wave.to(device)).float().cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation logits")
        total += F.cross_entropy(logits, y, reduction="sum").item()
        cm += torch.bincount(y*n + logits.argmax(1), minlength=n*n).view(n, n)
    result = classification_metrics(cm, labels)
    neg = [labels[c] for c in ("unknown", "background")]
    pos = sorted(set(range(n)) - set(neg))
    return dict(loss=total/int(cm.sum()), macro_f1=result["macro_f1"], accuracy=result["accuracy"],
                command_recall=float(cm.diag()[pos].sum()/cm[pos].sum()),
                false_commands=float(cm[neg][:, pos].sum()/cm[neg].sum()))


def fit(stage, models, teacher, frontend, cfg, identity, root, run, device):
    epochs = identity[stage + "_epochs"]
    labels = identity["labels"]
    last = run / (stage + "_last.pt")
    optimizers, schedulers, scalers = {}, {}, {}
    for name, model in models.items():
        if name == "teacher":
            params = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
            groups = [{"params": [p for k, p in params if k.startswith("encoder.") == enc], "lr": lr}
                      for enc, lr in [(True, 1e-5), (False, 5e-4)]]
        else:
            groups = [{"params": model.parameters(), "lr": 1e-4}]
        optimizers[name] = torch.optim.AdamW(groups, weight_decay=.01)
        schedulers[name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[name], epochs)
        scalers[name] = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best = [], {}

    def publish():
        for name, record in best.items():
            save_checkpoint(run / (name+"_best.pt"), record)
        write_json(run / (stage+"_history.json"), history)

    if last.exists():
        saved = load_checkpoint(last)
        if saved["identity"] != identity:
            raise ValueError("Incompatible checkpoint. Start a separate run.")
        history, best = saved["history"], saved["best"]
        for name, model in models.items():
            restore(model, saved["current"][name])
            for key, objects in (("optim", optimizers), ("schedule", schedulers), ("scale", scalers)):
                objects[name].load_state_dict(saved[key][name])
        del saved
        print("Restored completed epochs", len(history))
        publish()
        if len(history) == epochs:
            return
    train, val = [make_loader(root, s, labels, cfg) for s in ("train", "val")]
    masks = build_specaugment(cfg) if stage == "students" else None
    if masks is not None:
        masks.to(device)
    weights = torch.ones(len(labels), device=device)
    weights[labels["unknown"]] = .423
    for epoch in range(len(history)+1, epochs+1):
        seed_everything(cfg["seed"] + epoch)
        start = time.monotonic()
        lr = [p["lr"] for p in next(iter(optimizers.values())).param_groups]
        print(f"{stage} · epoch {epoch}/{epochs} · lr {lr}")
        losses = train_epoch(models, optimizers, scalers, train, device, weights, teacher, frontend, masks)
        scores = {}
        for name, model in models.items():
            schedulers[name].step()
            net = model if stage == "teacher" else nn.Sequential(frontend, model)
            scores[name] = v = validate(net, val, labels, device)
            if name not in best or v["loss"] < best[name]["val_metrics"]["loss"]:
                key = "teacher_delta" if name == "teacher" else "model_state_dict"
                best[name] = dict(format_version=1, epoch=epoch, labels=labels, identity=identity,
                                  manifest_sha256=identity["manifests"], val_metrics=v, best_val_loss=v["loss"],
                                  config=cfg if name != "teacher" else {"audio": cfg["audio"], "model": "Whisper Small"},
                                  **{key: snapshot(model)})
            print(f"{name} · val CE {v['loss']:.4f} · macro-F1 {v['macro_f1']:.2%} · "
                  f"command recall {v['command_recall']:.2%} · false commands {v['false_commands']:.2%} · "
                  f"best epoch {best[name]['epoch']}")
        history.append(dict(epoch=epoch, lr=lr, train_loss=losses, val=scores, seconds=time.monotonic()-start))
        def states(objects):
            return {k: obj.state_dict() for k, obj in objects.items()}
        save_checkpoint(last, dict(format_version=1, identity=identity, history=history, best=best,
                                   current={k: snapshot(m) for k, m in models.items()},
                                   optim=states(optimizers), schedule=states(schedulers), scale=states(scalers)))
        publish()
        print(f"Saved · {(time.monotonic()-start)/60:.1f} min")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("teacher", "students", "test", "teacher-test"))
    for name in ("data", "run", "base", "whisper"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--teacher-epochs", type=int, default=4)
    p.add_argument("--student-epochs", type=int, default=5)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    root, run, device = args.data, args.run, torch.device(args.device)
    if min(args.batch, args.teacher_epochs, args.student_epochs) < 1:
        p.error("Batch size and epoch counts must be positive")
    run.mkdir(parents=True, exist_ok=True)
    base = load_checkpoint(args.base)
    cfg = copy.deepcopy(base["config"])
    cfg["training"].update(batch_size=args.batch, max_epochs=args.student_epochs, learning_rate=.0001,
                           label_smoothing=0., warmup_epochs=0, grad_clip_norm=1., min_lr=0.)
    seed_everything(cfg["seed"])
    labels = read_labels(root)
    hashes = {s: manifest_hash(root, s) for s in ("train", "val", "test")}
    if labels != base["labels"] or hashes != base["manifest_sha256"] or cfg["model"]["name"] != "bcresnet":
        raise ValueError("Check the baseline, label order and split fingerprints")
    identity = dict(labels=labels, manifests=hashes, base=sha(args.base), whisper=whisper._MODELS["small"],
                    batch=args.batch, teacher_epochs=args.teacher_epochs, students_epochs=args.student_epochs,
                    worker=sha(Path(__file__)), unknown_weight=.423, temperature=3., alpha=.6)
    record = run/"experiment.json"
    if record.exists() and json.loads(record.read_text()) != identity:
        raise ValueError("Different experiment in the same folder")
    write_json(record, identity)
    teacher = load_teacher(args.whisper, len(labels)).to(device)
    print("Teacher parameters", sum(p.numel() for p in teacher.parameters()),
          "· trainable", sum(p.numel() for p in teacher.parameters() if p.requires_grad))
    frontend = build_frontend(cfg).to(device).eval()

    def student(checkpoint):
        model = build_model(cfg, len(labels))
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device)

    def selected(name):
        checkpoint = load_checkpoint(run / (name+"_best.pt"))
        if checkpoint["identity"] != identity:
            raise ValueError("Incompatible selected weights")
        return checkpoint

    def complete(stage):
        path = run / (stage+"_history.json")
        if not path.exists() or len(json.loads(path.read_text())) != identity[stage+"_epochs"]:
            raise RuntimeError(f"Finish the {stage} stage first")

    if args.stage == "teacher":
        fit("teacher", {"teacher": teacher}, teacher, frontend, cfg, identity, root, run, device)
        baseline = validate(nn.Sequential(frontend, student(base)), make_loader(root, "val", labels, cfg),
                            labels, device)
        write_json(run/"validation.json", {"original": baseline, "teacher": selected("teacher")["val_metrics"]})
        return

    complete("teacher")
    best = selected("teacher")
    restore(teacher, best["teacher_delta"])
    teacher.requires_grad_(False).eval()
    if args.stage == "students":
        models = {k: student(base) for k in ("ce", "kd")}
        fit("students", models, teacher, frontend, cfg, identity, root, run, device)
        return

    checkpoints = {"original": base, "teacher": best}
    if args.stage == "test":
        complete("students")
        checkpoints.update(ce=selected("ce"), kd=selected("kd"))
    for name, checkpoint in checkpoints.items():
        network = teacher if name == "teacher" else nn.Sequential(frontend, student(checkpoint)).eval()
        predictions = {}
        print(name)
        result = evaluate_network(network, root, checkpoint["config"], labels, device, predictions_out=predictions)
        result.update(epoch=checkpoint["epoch"], parameters=sum(p.numel() for p in network.parameters()),
                      training_manifest_sha256=hashes)
        write_json(run/(name+"_test.json"), result)
        write_json(run/(name+"_predictions.json"), predictions)


if __name__ == "__main__":
    main()
