"""One CPU-only export per subprocess, with independent parity checks and batch-one timing."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from ru_kws.export.tflite import export_checkpoint_to_tflite, _default_test_signals
from ru_kws.checkpoint import write_json, load_checkpoint
from ru_kws.models.factory import build_model
from ru_kws.audio.frontend import build_frontend


def main(run,k):
    src = run/(k+"_best.pt")
    dest = run/(k+".tflite")
    torch.set_num_threads(2)
    try:
        export_checkpoint_to_tflite(src,dest)
    except AssertionError as error:
        # Keep the exported graph for a full diagnostic, including the failing signal.
        if not dest.exists() or "Not equal to tolerance" not in str(error):
            raise
    ck = load_checkpoint(src)
    net = build_model(ck["config"],8)
    net.load_state_dict(ck["model_state_dict"])
    network = torch.nn.Sequential(build_frontend(ck["config"]),net).eval()
    rt = Interpreter(model_path=str(dest),num_threads=2)
    rt.allocate_tensors()
    inp, = rt.get_input_details()
    out, = rt.get_output_details()
    assert tuple(inp["shape"])==(1,48000) and tuple(out["shape"])==(1,8)
    assert inp["dtype"]==out["dtype"]==np.float32
    ops = {op["op_name"] for op in rt._get_ops_details()}
    assert not any(op=="CUSTOM" or op.startswith("Flex") for op in ops)
    diffs=[]; flips=0; failed=[]
    with torch.inference_mode():
        for group, waves in _default_test_signals(16000,48000).items():
            for wave in waves:
                rt.set_tensor(inp["index"],wave[None].numpy())
                rt.invoke()
                actual=rt.get_tensor(out["index"])
                expected=network(wave[None]).numpy()
                assert np.isfinite(actual).all() and np.isfinite(expected).all()
                diffs.append(float(np.abs(actual-expected).max()))
                flips+=int(actual.argmax()!=expected.argmax())
                if not np.allclose(actual,expected,atol=.001,rtol=.001):
                    failed.append(group)
    samples=[]
    rng=np.random.default_rng(42)
    for i in range(-10,100):
        rt.set_tensor(inp["index"],rng.normal(0,.01,(1,48000)).astype("float32"))
        start=time.perf_counter_ns()
        rt.invoke()
        if i>=0:
            samples.append((time.perf_counter_ns()-start)*1e-6)
    report=dict(bytes=dest.stat().st_size,median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples,95)),over_100ms=sum(x>100 for x in samples),
                max_logit_delta=max(diffs),top1_changes=flips,failed_signals=failed,
                status="review" if failed or flips else "passed",timings=samples,ops=sorted(ops))
    write_json(run/(k+"_export.json"),report)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
