"""Paired CPU benchmark for two KWS classifiers on identical precomputed log-mels."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ru_kws.audio.frontend import build_frontend
from ru_kws.config import load_config
from ru_kws.models.factory import build_model


def cpu_name():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def profile(model, example, classes):
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        # A filter contains in_channels/groups * kernel_size weights for a grouped conv.
        macs += output.numel() * layer.weight[0].numel()

    layers = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)
    handles = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, layers)]
    try:
        logits = model(example)
        if logits.shape != (1, classes) or not torch.isfinite(logits).all():
            raise ValueError(f"Expected finite logits shaped [1, {classes}]")
    finally:
        for handle in handles:
            handle.remove()
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "conv_linear_macs": macs,
    }


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    paths = [args.baseline, args.candidate]
    configs = [load_config(path) for path in paths]
    if any(configs[0][key] != configs[1][key] for key in ("audio", "frontend")):
        raise ValueError("Both configurations must use the same audio and frontend settings")
    audio = configs[0]["audio"]
    samples = round(audio["sample_rate"] * audio["window_seconds"])
    frontend = build_frontend(configs[0]).cpu().eval()
    generator = torch.Generator().manual_seed(args.seed)
    features = [
        frontend(0.01 * torch.randn(1, samples, generator=generator)).contiguous()
        for _ in range(max(args.warmup, args.repeats))
    ]

    models, results = [], []
    for path, config in zip(paths, configs):
        torch.manual_seed(args.seed)
        model = build_model(config, args.classes).cpu().float().eval()
        models.append(model)
        results.append({
            "config": path.as_posix(),
            "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model": config["model"],
            **profile(model, features[0], args.classes),
        })

    timings = [[], []]
    for i in range(-args.warmup, args.repeats):
        x = features[i if i >= 0 else i + args.warmup]
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = time.perf_counter_ns()
            models[j](x)
            elapsed = time.perf_counter_ns() - start
            if i >= 0:
                timings[j].append(elapsed / 1e6)
    for result, times in zip(results, timings):
        result["median_ms"] = round(float(np.median(times)), 4)
        result["p95_ms"] = round(float(np.percentile(times, 95)), 4)
        result["samples_ms"] = times

    return {
        "scope": "PyTorch eager FP32 CPU, eval, random weights, classifier only. "
                 "MACs count nn.Conv1d/2d/3d and nn.Linear, excluding bias.",
        "environment": {
            "cpu": cpu_name(), "os": platform.platform(), "torch": torch.__version__,
            "python": platform.python_version(), "numpy": np.__version__,
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "mkldnn": torch.backends.mkldnn.enabled,
        },
        "protocol": {
            "order": "AB/BA alternating, same log-mel per pair, Gaussian waveform std=0.01",
            "seed": args.seed, "classes": args.classes, "warmup_per_model": args.warmup,
            "repeats_per_model": args.repeats, "input_shape": list(features[0].shape),
            "audio": audio, "frontend": configs[0]["frontend"],
        },
        "baseline": results[0], "candidate": results[1],
        "candidate_delta_percent": {
            k: round(100 * (results[1][k] / results[0][k] - 1), 3)
            for k in ("parameters", "conv_linear_macs", "median_ms", "p95_ms")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.classes, args.warmup, args.repeats) < 1:
        parser.error("threads, classes, warmup and repeats must be positive")
    report = json.dumps(compare(args), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
