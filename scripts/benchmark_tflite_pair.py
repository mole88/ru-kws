"""Interleaved batch-one TFLite CPU benchmark including the built-in frontend."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
from importlib.metadata import version

from ai_edge_litert.interpreter import Interpreter
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if min(args.threads, args.repeats, args.warmup) < 1:
        parser.error("Use positive threads, repeats and warmup")
    models, results = [], []
    for path in (args.control, args.candidate):
        engine = Interpreter(model_path=str(path), num_threads=args.threads)
        engine.allocate_tensors()
        inp, = engine.get_input_details()
        out, = engine.get_output_details()
        if (tuple(inp["shape"]) != (1, 48000) or tuple(out["shape"]) != (1, 8)
                or inp["dtype"] != np.float32 or out["dtype"] != np.float32):
            raise ValueError(f"Expected FP32 [1,48000] -> [1,8] for {path}")
        models.append((engine, inp["index"], out["index"]))
        results.append(dict(file=path.name, bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), samples_ms=[]))
    rng = np.random.default_rng(42)
    for i in range(-args.warmup, args.repeats):
        audio = rng.normal(0, 0.01, (1, 48000)).astype("float32")
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            engine, inp, out = models[j]
            engine.set_tensor(inp, audio)
            start = time.perf_counter_ns()
            engine.invoke()
            elapsed = time.perf_counter_ns() - start
            if not np.isfinite(engine.get_tensor(out)).all():
                raise ValueError("Non-finite logits")
            if i >= 0:
                results[j]["samples_ms"].append(elapsed/1e6)
    for row in results:
        row["median_ms"], row["p95_ms"] = np.percentile(row["samples_ms"], [50, 95]).tolist()
        print(row["file"], row["bytes"], "bytes, median/p95 ms", row["median_ms"], row["p95_ms"])
    report = dict(platform=platform.platform(), cpu=platform.processor(), runtime=version("ai-edge-litert"),
                  threads=args.threads, warmup=args.warmup, repeats=args.repeats, control=results[0],
                  candidate=results[1], protocol="FP32 CPU invoke only, AB/BA, same 3 s noise per pair")
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
