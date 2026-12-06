import copy
import math

import torch
import torch.nn.functional as F


class ModelEMA:
    """Exponential moving average of model weights and floating buffers."""

    def __init__(self, model, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1)")
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model) -> None:
        d = self.decay
        for ema_p, mod_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(d).add_(mod_p.detach(), alpha=1.0 - d)
        for ema_b, mod_b in zip(self.ema.buffers(), model.buffers()):
            if torch.is_floating_point(ema_b):
                ema_b.mul_(d).add_(mod_b.detach(), alpha=1.0 - d)
            else:
                ema_b.copy_(mod_b)


def soft_cross_entropy(logits, soft_targets, class_weights=None):
    log_probs = F.log_softmax(logits, dim=-1)
    if class_weights is not None:
        loss_per_sample = -(soft_targets * log_probs * class_weights.unsqueeze(0)).sum(dim=-1)
    else:
        loss_per_sample = -(soft_targets * log_probs).sum(dim=-1)
    return loss_per_sample.mean()


def _one_hot_smoothed(targets, num_classes: int, label_smoothing: float):
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    if label_smoothing > 0:
        one_hot = one_hot * (1.0 - label_smoothing) + (label_smoothing / num_classes)
    return one_hot


def _sample_beta(alpha: float) -> float:
    gamma1 = torch.empty(()).exponential_(1.0) if alpha == 1.0 else torch._standard_gamma(torch.tensor(alpha))
    gamma2 = torch.empty(()).exponential_(1.0) if alpha == 1.0 else torch._standard_gamma(torch.tensor(alpha))
    denom = float((gamma1 + gamma2).clamp_min(1e-8).item())
    return float(gamma1.item()) / denom


def run_epoch(
    model,
    frontend,
    loader,
    criterion,
    device,
    optimizer=None,
    specaugment=None,
    ema=None,
    grad_clip_norm=None,
    use_amp: bool = False,
    mixup_alpha: float = 0.0,
    mixup_prob: float = 0.0,
    label_smoothing: float = 0.0,
    class_weights=None,
    kd_alpha: float = 0.0,
    kd_temperature: float = 2.0,
):
    training = optimizer is not None
    model.train(training)
    frontend.train(training)
    if specaugment is not None:
        specaugment.train(training)
    amp_enabled = bool(use_amp and training and torch.device(device).type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            if len(batch) == 3:
                waveforms, targets, teacher_logits = batch
                teacher_logits = teacher_logits.to(device)
            else:
                waveforms, targets = batch
                teacher_logits = None
            waveforms, targets = waveforms.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                features = frontend(waveforms)
                did_mixup = (
                    training
                    and mixup_alpha > 0
                    and mixup_prob > 0
                    and waveforms.shape[0] > 1
                    and torch.rand(()).item() < mixup_prob
                )
                if did_mixup:
                    lam = _sample_beta(mixup_alpha)
                    perm = torch.randperm(features.shape[0], device=device)
                    features = lam * features + (1.0 - lam) * features[perm]
                if training and specaugment is not None:
                    features = specaugment(features)
                logits = model(features)

                if did_mixup:
                    num_classes = logits.shape[-1]
                    y1 = _one_hot_smoothed(targets, num_classes, label_smoothing)
                    y2 = _one_hot_smoothed(targets[perm], num_classes, label_smoothing)
                    soft_targets = lam * y1 + (1.0 - lam) * y2
                    ce_loss = soft_cross_entropy(logits, soft_targets, class_weights=class_weights)
                else:
                    ce_loss = criterion(logits, targets)

                if training and teacher_logits is not None and kd_alpha > 0:
                    t = float(kd_temperature)
                    t_probs = F.softmax(teacher_logits / t, dim=-1)
                    if did_mixup:
                        t_probs = lam * t_probs + (1.0 - lam) * t_probs[perm]
                    kd_loss = F.kl_div(
                        F.log_softmax(logits / t, dim=-1),
                        t_probs,
                        reduction="batchmean",
                    ) * (t * t)
                    loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss
                else:
                    loss = ce_loss

            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss; inspect audio and training parameters")
            if training:
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if grad_clip_norm is not None and grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm is not None and grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                if ema is not None:
                    ema.update(model)

            size = targets.numel()
            total_loss += float(loss.item()) * size
            correct += int((logits.argmax(1) == targets).sum().item())
            count += size
    if not count:
        raise ValueError("Empty data loader")
    return {"loss": total_loss / count, "accuracy": correct / count, "count": count}


def build_scheduler(optimizer, settings: dict):
    sched_name = settings.get("scheduler", "plateau")
    min_lr = float(settings.get("min_lr", 1e-6))
    if sched_name == "plateau":
        return (
            "plateau",
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=settings.get("scheduler_patience", 2),
                min_lr=min_lr,
            ),
        )
    if sched_name == "cosine":
        max_epochs = int(settings["max_epochs"])
        warmup_epochs = max(0, int(settings.get("warmup_epochs", 0)))
        base_lr = float(settings["learning_rate"])
        min_ratio = min_lr / max(base_lr, 1e-12)

        def lr_lambda(epoch_idx: int) -> float:
            # epoch_idx starts at 0 after 1st epoch step -> corresponds to 1-based next epoch
            if warmup_epochs > 0 and epoch_idx < warmup_epochs:
                return float(epoch_idx + 1) / float(warmup_epochs)
            progress = (epoch_idx - warmup_epochs) / max(1, max_epochs - warmup_epochs)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return "cosine", torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    raise ValueError(f"Unsupported scheduler: {sched_name}")
