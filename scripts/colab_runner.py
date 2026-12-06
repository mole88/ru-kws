"""Modular Colab runner for autonomous live-speech RU KWS training, mining, KD, and export."""
import argparse
import collections
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

REPO = Path(__file__).resolve().parents[1]
DRIVE_BASE = Path("/content/drive/MyDrive/russian_commands")
JOBS_DIR = Path("/content/jobs")
WORK_SSD = Path("/content/local-scratch") if (
    Path("/content/local-scratch").is_dir()
    and shutil.disk_usage("/content/local-scratch").free > shutil.disk_usage("/content").free
) else Path("/content")


def _ensure_drive() -> None:
    if not Path("/content/drive/MyDrive").is_dir():
        from google.colab import drive
        drive.mount("/content/drive")


def _sync_dir(src: Path, dst: Path, subdirs=("progress", "plans", "staged", "sources", "mining", "audio", "augmentation")) -> int:
    copied = 0
    for sub in subdirs:
        s_sub = src / sub
        if not s_sub.exists():
            continue
        for item in s_sub.rglob("*"):
            if not item.is_file():
                continue
            target = dst / item.relative_to(src)
            if target.exists() and target.stat().st_size == item.stat().st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied += 1
    return copied


def _run_inventory() -> None:
    import torch
    import litert_torch
    from ru_kws.audio.frontend import LogMelFrontend
    from ru_kws.export.tflite import AudioCommandModel, ExportableLogMelFrontend, verify_tflite_equivalence
    from ru_kws.models.bcresnet import BCResNets

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"ENV | torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={gpu_name} | WORK_SSD={WORK_SSD}", flush=True)

    ref_fe = LogMelFrontend(cmvn=True, cmvn_floor=1.0).cpu().float().eval()
    exp_fe = ExportableLogMelFrontend(ref_fe).cpu().float().eval()
    clf = BCResNets(base_c=64, num_classes=8, use_se=True, pooling="attentive_stats").cpu().float().eval()
    mod = AudioCommandModel(exp_fe, clf).eval()
    ex = torch.randn(1, 48000) * 0.05
    with torch.no_grad():
        edge = litert_torch.convert(mod, (ex,))
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "probe.tflite"
        edge.export(str(tp))
        rep = verify_tflite_equivalence(tp, clf, ref_fe, 16000, 48000, 8, atol=1e-3, rtol=1e-3, strict=True)
        print(
            f"V5 TFLITE PROBE OK | size={tp.stat().st_size / 1048576:.2f} MiB | "
            f"max_diff={rep['max_logit_difference']:.6f} | flex_ops={rep['custom_or_flex_ops']}",
            flush=True,
        )

    mydrive = Path("/content/drive/MyDrive")
    print("\n=== MyDrive top-level ===", flush=True)
    for p in sorted(mydrive.iterdir()):
        print(" ", p.name, "(dir)" if p.is_dir() else f"({p.stat().st_size / 1048576:.1f} MiB)")
    print("=== SETUP_AND_INVENTORY_DONE ===", flush=True)


def cmd_setup(_args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    _ensure_drive()

    if shutil.which("ffmpeg") is None:
        subprocess.run(["apt-get", "-qq", "update"], check=True)
        subprocess.run(["apt-get", "-qq", "install", "-y", "ffmpeg"], check=True)

    pkgs = [
        "numpy>=1.24", "soundfile>=0.12", "PyYAML>=6", "matplotlib>=3.6", "packaging",
        "pandas", "scipy", "scikit-learn", "tqdm", "ai-edge-litert", "litert-torch",
        "datasets>=3.0", "huggingface_hub", "faster-whisper", "f5-tts",
        "transformers>=4.45", "accelerate", "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
    ]
    if sys.version_info >= (3, 13):
        pkgs.append("audioop-lts")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "--no-deps"], check=True)
    _run_inventory()


def cmd_inventory(_args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    _ensure_drive()
    _run_inventory()


def cmd_inspect_v4(args) -> None:
    _ensure_drive()
    ck = DRIVE_BASE / "_v4_checkpoints" / args.dataset_name
    if not ck.is_dir():
        raise FileNotFoundError(ck)
    for name in ["staged/mined_commands.jsonl", "staged/real_unknown.jsonl", "staged/f5tts.jsonl", "plans/f5tts_plan.jsonl"]:
        p = ck / name
        if not p.is_file():
            print(name, "MISSING")
            continue
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        counts = collections.Counter((r.get("split"), r.get("label")) for r in rows)
        print(f"\n=== {name} (total={len(rows)}) ===")
        for (sp, lbl), c in sorted(counts.items()):
            print(f"  ({sp}, {lbl}): {c}")
        if name == "plans/f5tts_plan.jsonl" and rows:
            print("  sample ref_path:", rows[0].get("ref_path"), "| exists:", Path(rows[0].get("ref_path", "")).exists())
    refs_dir = ck / "sources" / "f5_refs"
    print("\nf5_refs wav count:", sum(1 for _ in refs_dir.rglob("*.wav")) if refs_dir.is_dir() else 0)


def cmd_launch(args) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job = args.job
    log_path = JOBS_DIR / f"{job}.log"
    pid_path = JOBS_DIR / f"{job}.pid"
    rc_path = JOBS_DIR / f"{job}.rc"
    if rc_path.exists():
        rc_path.unlink()

    child_cmd = [sys.executable, "-u", str(REPO / "scripts" / "colab_runner.py"), *args.rest]
    wrapper = (
        "import subprocess, sys; "
        f"rc = subprocess.run({child_cmd!r}).returncode; "
        f"open({str(rc_path)!r}, 'w').write(str(rc)); "
        "sys.exit(rc)"
    )
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", wrapper],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(2.0)
    alive = Path(f"/proc/{proc.pid}").exists()
    print(f"LAUNCHED job={job} pid={proc.pid} alive={alive} log={log_path}", flush=True)
    if log_path.is_file():
        print("--- initial log ---", flush=True)
        print(log_path.read_text(encoding="utf-8", errors="ignore")[-2000:], flush=True)


def cmd_status(args) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    print("GPU:", smi.stdout.strip() if smi.returncode == 0 else smi.stderr.strip(), flush=True)
    names = [args.job] if args.job else sorted({p.stem for p in JOBS_DIR.glob("*.pid")})
    for name in names:
        pid_p, rc_p, log_p = JOBS_DIR / f"{name}.pid", JOBS_DIR / f"{name}.rc", JOBS_DIR / f"{name}.log"
        pid = int(pid_p.read_text().strip()) if pid_p.is_file() else None
        rc = rc_p.read_text().strip() if rc_p.is_file() else None
        alive = Path(f"/proc/{pid}").exists() if pid else False
        print(f"\n=== JOB {name} | pid={pid} | alive={alive} | rc={rc} ===", flush=True)
        if log_p.is_file():
            lines = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()
            print("\n".join(lines[-args.tail:]), flush=True)


def _rewrite_plan_ref_paths(work_dir: Path) -> int:
    plan_path = work_dir / "plans" / "f5tts_plan.jsonl"
    if not plan_path.is_file():
        return 0
    rows = [json.loads(l) for l in plan_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    changed = 0
    for r in rows:
        rp = r.get("ref_path", "")
        if rp and not Path(rp).is_file():
            marker = "sources/f5_refs/"
            if marker in rp.replace("\\", "/"):
                rel = marker + rp.replace("\\", "/").split(marker, 1)[1]
                cand = work_dir / rel
                if cand.is_file():
                    r["ref_path"] = str(cand)
                    changed += 1
    if changed:
        plan_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return changed


def cmd_prune_f5_plan(args) -> None:
    """Prune remaining F5-TTS plan to skip historical failures and cap counts for time budget."""
    work_dir = Path(args.work_dir)
    plan_path = work_dir / "plans" / "f5tts_plan.jsonl"
    done_path = work_dir / "progress" / "f5tts_done.jsonl"
    err_path = work_dir / "progress" / "f5tts_errors.jsonl"

    plan_rows = [json.loads(l) for l in plan_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    done_ids = {json.loads(l)["id"] for l in done_path.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("status", "ok") == "ok"} if done_path.is_file() else set()
    err_ids = {json.loads(l)["id"] for l in err_path.read_text(encoding="utf-8").splitlines() if l.strip()} if err_path.is_file() else set()

    caps = {
        ("train", "time_left"): args.train_time_left,
        ("val", "time_left"): args.eval_time_left,
        ("test", "time_left"): args.eval_time_left,
        ("train", "unknown"): args.train_hard_unk,
        ("val", "unknown"): args.eval_hard_unk,
        ("test", "unknown"): args.eval_hard_unk,
    }
    counts = collections.Counter()
    for r in plan_rows:
        if r["id"] in done_ids:
            counts[(r["split"], r["label"])] += 1

    kept = []
    todo_counts = collections.Counter()
    for r in plan_rows:
        key = (r["split"], r["label"])
        if r["id"] in done_ids:
            kept.append(r)
            continue
        if r["id"] in err_ids:
            continue
        cap = caps.get(key)
        if cap is not None and counts[key] >= cap:
            continue
        # For already-saturated commands (next/back/repeat/start_timer), skip leftover stray retries if >=1800 in train
        if r["label"] in ("next", "back", "repeat", "start_timer") and r["split"] == "train" and counts[key] >= 1800:
            continue
        kept.append(r)
        counts[key] += 1
        todo_counts[key] += 1

    plan_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"Pruned plan: {len(plan_rows)} -> {len(kept)} | remaining todo={sum(todo_counts.values())}", flush=True)
    for k, v in sorted(todo_counts.items()):
        print(f"  todo {k}: {v} (final={counts[k]})", flush=True)


def cmd_prepare_data(args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    _ensure_drive()
    pipe = REPO / "scripts" / "v4_data_pipeline.py"
    name = args.dataset_name
    work_dir = WORK_SSD / "v4_work" / name
    final_dir = WORK_SSD / "v4_final" / name
    drive_ckpt = DRIVE_BASE / "_v4_checkpoints" / name
    out_zip = DRIVE_BASE / f"{name}.zip"

    if not (final_dir / "quality_report.json").is_file():
        if out_zip.is_file():
            dst = WORK_SSD / "v4_extracted" / name
            if not (dst / ".ok").is_file():
                dst.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(out_zip) as zf:
                    zf.extractall(dst)
                (dst / ".ok").write_text("ok", encoding="utf-8")
            roots = [p.parent for p in dst.rglob("labels.json") if (p.parent / "splits/train.jsonl").is_file()]
            assert len(roots) == 1
            final_dir = roots[0]
        else:
            if drive_ckpt.is_dir():
                restored = _sync_dir(drive_ckpt, work_dir)
                print(f"Restored {restored} files from {drive_ckpt}", flush=True)
            rewritten = _rewrite_plan_ref_paths(work_dir)
            if rewritten:
                print(f"Updated {rewritten} F5-TTS plan ref_paths to {work_dir}", flush=True)

            if not args.skip_mine:
                subprocess.run([
                    sys.executable, str(pipe), "mine-corpora", "--root", str(work_dir),
                    "--max-scan-per-split", str(args.max_scan),
                    "--max-candidates-per-cmd", str(args.max_cands),
                    "--real-unknown-total", str(args.real_unknown),
                    "--refs-train", str(args.refs_train),
                    "--refs-val", str(args.refs_val),
                    "--refs-test", str(args.refs_test),
                ], check=True)
                _sync_dir(work_dir, drive_ckpt)

            if not args.skip_align:
                subprocess.run([
                    sys.executable, str(pipe), "align-mined", "--root", str(work_dir),
                    "--whisper-model", "large-v3-turbo", "--device", "auto",
                ], check=True)
                _sync_dir(work_dir, drive_ckpt)

            if not args.skip_f5:
                f5_cmd = [
                    sys.executable, str(pipe), "generate-f5tts", "--root", str(work_dir),
                    "--per-command", str(args.f5_per_command),
                    "--hard-unknown", str(args.f5_hard_unknown),
                    "--nfe-step", str(args.nfe_step),
                    "--asr-qc", "--whisper-model", "large-v3-turbo", "--device", "auto",
                ]
                last_sync = time.monotonic()
                with subprocess.Popen(f5_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        if time.monotonic() - last_sync >= 180:
                            n = _sync_dir(work_dir, drive_ckpt, subdirs=("progress", "plans", "staged", "sources", "audio/f5tts"))
                            print(f"[Drive sync] +{n} files", flush=True)
                            last_sync = time.monotonic()
                    if proc.wait() != 0:
                        raise RuntimeError("generate-f5tts failed")
                _sync_dir(work_dir, drive_ckpt)

            subprocess.run([
                sys.executable, str(pipe), "build-backgrounds", "--root", str(work_dir),
                "--audioset-total", str(args.audioset_total),
                "--babble-total", str(args.babble_total),
                "--procedural-total", str(args.procedural_total),
            ], check=True)
            _sync_dir(work_dir, drive_ckpt, subdirs=("staged", "sources", "audio/real_bg", "augmentation"))

            fin_cmd = [sys.executable, str(pipe), "finalize", "--root", str(work_dir), "--out-dir", str(final_dir), "--window-seconds", "3.0"]
            for flag, fn in [("--sergey-zip", "sergey_training_bundle.zip"), ("--vanya-zip", "recordings_vanya.zip")]:
                p = DRIVE_BASE / fn
                if p.is_file():
                    fin_cmd.extend([flag, str(p)])
            subprocess.run(fin_cmd, check=True)
            shutil.make_archive(str(DRIVE_BASE / name), "zip", root_dir=final_dir.parent, base_dir=final_dir.name)
            print("Saved dataset ZIP:", out_zip, flush=True)

    # Build leak-free 45-min real-speech negative continuous WAV
    import numpy as np
    import soundfile as sf

    neg_wav = WORK_SSD / "continuous_negative_real.wav"
    test_rows = [json.loads(l) for l in (final_dir / "splits" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    real_neg = [r for r in test_rows if r.get("label") == "unknown" and r.get("engine") == "real_corpus"]
    rng = random.Random(42)
    rng.shuffle(real_neg)
    chunks, total = [], 0
    max_n = 45 * 60 * 16000
    for r in real_neg:
        y, sr = sf.read(final_dir / r["path"], dtype="float32")
        if sr != 16000:
            continue
        gap = np.zeros(rng.randint(4800, 19200), dtype="float32")
        chunks.extend([y, gap])
        total += len(y) + len(gap)
        if total >= max_n:
            break
    if chunks:
        sf.write(neg_wav, np.concatenate(chunks), 16000, subtype="PCM_16")
        shutil.copy2(neg_wav, DRIVE_BASE / "continuous_negative_real.wav")
        print(f"Negative continuous WAV: {neg_wav} ({total / 16000 / 60:.1f} min)", flush=True)
    print("FINAL_DATA_ROOT:", final_dir, flush=True)
    print("=== PREPARE_DATA_DONE ===", flush=True)


def cmd_build_silero_extra(args) -> None:
    """Build a train-only Silero v4 Russian TTS extra root for multi-vocoder diversity."""
    os.environ["PYTHONUNBUFFERED"] = "1"
    import numpy as np
    from scipy.signal import resample_poly
    import torch
    sys.path.insert(0, str(REPO / "scripts"))
    import v4_data_pipeline as v4

    out_dir = Path(args.out_dir)
    if (out_dir / "splits" / "train.jsonl").is_file():
        print("Silero extra already built:", out_dir, flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits").mkdir(exist_ok=True)
    (out_dir / "labels.json").write_text(json.dumps(v4.LABELS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = torch.hub.load(repo_or_dir="snakers4/silero-models", model="silero_tts", language="ru", speaker="v4_ru")
    model.to(device)
    voices = ["aidar", "baya", "eugene", "kseniya", "xenia"]
    rng = random.Random(args.seed)
    rows = []

    def synth_one(rec_id: str, label: str, text: str, voice: str) -> None:
        wav = model.apply_tts(text=text, speaker=voice, sample_rate=48000, put_accent=True, put_yo=True)
        y48 = wav.detach().cpu().numpy().astype("float32")
        y16 = resample_poly(y48, 1, 3).astype("float32")
        y_clean, meta = v4.clean_speech_audio(y16, min_s=0.35, max_s=2.60, margin_ms=150)
        rel = f"audio/silero_v4/{rec_id}.wav"
        sha = v4.save_wav16(out_dir / rel, y_clean)
        rows.append({
            "id": rec_id,
            "path": rel,
            "label": label,
            "split": "train",
            "engine": "silero_v4",
            "sample_kind": "tts",
            "speaker_group": f"silero_v4:{voice}",
            "parent_id": f"silero_v4_{rec_id}",
            "source_group": f"silero_v4_train_{voice}",
            "text": text,
            "sha256": sha,
            **meta,
        })

    for label, phrases in v4.STRESSED_COMMANDS.items():
        for i in range(args.per_command):
            voice = voices[i % len(voices)]
            text = rng.choice(phrases)
            try:
                synth_one(f"sil_{label}_{i:04d}", label, text, voice)
            except ValueError:
                pass

    for i in range(args.hard_unknown):
        voice = voices[i % len(voices)]
        text = v4.HARD_NEGATIVE_STRESSED_PHRASES[i % len(v4.HARD_NEGATIVE_STRESSED_PHRASES)]
        try:
            synth_one(f"sil_unk_{i:04d}", "unknown", text, voice)
        except ValueError:
            pass

    (out_dir / "splits" / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"Built Silero v4 train extra: {len(rows)} clips at {out_dir}", flush=True)


def _evaluate_exported_tflite(tflite_path: Path, data_root: Path, eval_root: Path, neg_wav: Path | None) -> dict:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    labels_path = data_root / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    bg_idx = labels["background"]

    interp = Interpreter(model_path=str(tflite_path), num_threads=2)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

    def infer_probs(x):
        interp.set_tensor(inp["index"], np.ascontiguousarray(x, dtype=np.float32))
        interp.invoke()
        sc = interp.get_tensor(out["index"])[0].astype(np.float64)
        ex = np.exp(sc - sc.max())
        return ex / ex.sum()

    p_zero_bg = float(infer_probs(np.zeros((1, 48000), dtype=np.float32))[bg_idx])
    rng = np.random.default_rng(42)
    low_x = rng.standard_normal((1, 48000)).astype(np.float32) * (10 ** (-60 / 20))
    p_low_bg = float(infer_probs(low_x)[bg_idx])
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        infer_probs(low_x)
        ts.append((time.perf_counter() - t0) * 1000.0)

    summary = {
        "tflite_path": str(tflite_path),
        "size_mib": round(tflite_path.stat().st_size / 1048576.0, 3),
        "cpu_ms_med": round(float(np.median(ts)), 2),
        "silence_zeros_p_bg": round(p_zero_bg, 4),
        "noise_60dbfs_p_bg": round(p_low_bg, 4),
    }

    for view, manifest, split in [
        ("val", data_root / "splits" / "val.jsonl", "val"),
        ("synthetic_test", data_root / "evaluation" / "synthetic_test.jsonl", "test"),
        ("real_mined_test", data_root / "evaluation" / "real_mined_test.jsonl", "test"),
        ("vanya_test", data_root / "evaluation" / "vanya_test.jsonl", "test"),
    ]:
        if manifest.is_file() and manifest.stat().st_size > 0:
            odir = eval_root / view
            if not (odir / "metrics.json").is_file():
                subprocess.run([
                    sys.executable, str(REPO / "scripts" / "evaluate_tflite.py"),
                    "--model", str(tflite_path), "--dataset-root", str(data_root),
                    "--manifest", str(manifest), "--labels", str(labels_path),
                    "--split", split, "--long-commands", "error", "--label-smoothing", "0",
                    "--output-dir", str(odir),
                ], cwd=REPO, check=True)
            m = json.loads((odir / "metrics.json").read_text(encoding="utf-8"))
            summary[f"{view}_acc"] = round(m["accuracy"], 4)
            summary[f"{view}_macro_f1"] = round(m["classification_report"]["macro avg"]["f1-score"], 4)

    if neg_wav is not None and neg_wav.is_file():
        neg_dir = eval_root / "negative_real"
        if not (neg_dir / "metrics.json").is_file():
            subprocess.run([
                sys.executable, str(REPO / "scripts" / "evaluate_continuous_tflite.py"),
                "--model", str(tflite_path), "--wav", str(neg_wav),
                "--labels", str(labels_path), "--negative-only", "--output-dir", str(neg_dir),
            ], cwd=REPO, check=True)
        nm = json.loads((neg_dir / "metrics.json").read_text(encoding="utf-8"))
        summary["neg_real_fa_per_hr"] = round(nm["false_positives_per_hour"], 2)
        summary["neg_real_fp"] = nm["fp"]
    return summary


def cmd_train_eval(args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    _ensure_drive()
    import yaml
    from ru_kws.export.tflite import export_checkpoint_to_tflite

    data_root = Path(args.data_root)
    run_dir = DRIVE_BASE / "runs" / args.run_name
    cfg = yaml.safe_load((REPO / "configs" / args.config).read_text(encoding="utf-8"))
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.max_epochs:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.learning_rate:
        cfg["training"]["learning_rate"] = args.learning_rate
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.base_c:
        cfg["model"]["base_c"] = args.base_c
    if args.extra_train_roots:
        cfg["data"] = {"extra_train_roots": args.extra_train_roots}
    if args.teacher_logits:
        cfg["training"]["teacher_logits_path"] = args.teacher_logits
        cfg["training"]["kd_alpha"] = args.kd_alpha
        cfg["training"]["kd_temperature"] = args.kd_temperature

    tmp_cfg = WORK_SSD / f"{args.run_name}_cfg.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    if not (run_dir / "checkpoints" / "best.pt").is_file():
        if run_dir.exists() and any(run_dir.iterdir()):
            run_dir = DRIVE_BASE / "runs" / f"{args.run_name}_{int(time.time())}"
        subprocess.run([
            sys.executable, "-u", "-m", "ru_kws.train",
            "--config", str(tmp_cfg), "--data-root", str(data_root),
            "--run-dir", str(run_dir), "--device", "auto",
        ], cwd=REPO, check=True)

    ckpt = run_dir / "checkpoints" / "best.pt"
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    neg_wav = WORK_SSD / "continuous_negative_real.wav"
    if not neg_wav.is_file() and (DRIVE_BASE / "continuous_negative_real.wav").is_file():
        neg_wav = DRIVE_BASE / "continuous_negative_real.wav"

    all_summaries = {}
    for quant in ("fp32", "dynamic_int8"):
        tflite_path = export_dir / f"{args.run_name}_{quant}.tflite"
        if not tflite_path.is_file():
            try:
                eq = export_checkpoint_to_tflite(ckpt, tflite_path, quantization=quant, use_ema=True)
                print(f"[Export] {tflite_path.name} OK | flex={eq['custom_or_flex_ops']} | diff={eq['max_logit_difference']:.6f}", flush=True)
            except Exception as exc:
                print(f"[Export WARN] {quant} skipped: {exc}", flush=True)
                continue
        all_summaries[quant] = _evaluate_exported_tflite(tflite_path, data_root, run_dir / "eval" / quant, neg_wav)

    summary_path = run_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"=== TRAIN_EVAL_DONE: {args.run_name} ===", flush=True)
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2), flush=True)


def cmd_teacher_kd(args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    _ensure_drive()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import yaml
    from transformers import AutoFeatureExtractor, WhisperModel

    from ru_kws.config import load_config, seed_everything
    from ru_kws.data.augmentation import build_augmentation, build_speech_context_augmentation, build_speed_augmentation
    from ru_kws.data.collate import PadCropCollate
    from ru_kws.data.dataset import AudioCommandsDataset
    from ru_kws.data.manifest import read_labels

    data_root = Path(args.data_root)
    teacher_dir = DRIVE_BASE / "runs" / args.teacher_name
    teacher_dir.mkdir(parents=True, exist_ok=True)
    logits_path = teacher_dir / "teacher_logits.pt"

    cfg = yaml.safe_load((REPO / "configs" / args.config).read_text(encoding="utf-8"))
    if args.extra_train_roots:
        cfg["data"] = {"extra_train_roots": args.extra_train_roots}
    tmp_cfg = WORK_SSD / f"{args.teacher_name}_cfg.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cfg = load_config(tmp_cfg)

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = read_labels(data_root)
    names = sorted(labels, key=labels.get)
    num_classes = len(labels)

    class WhisperKWS(nn.Module):
        def __init__(self, model_id="openai/whisper-small", n_cls=8):
            super().__init__()
            self.encoder = WhisperModel.from_pretrained(model_id).encoder
            dim = self.encoder.config.d_model
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.head = nn.Linear(dim, n_cls)

        def forward(self, input_features):
            h = self.encoder(input_features=input_features).last_hidden_state[:, :150, :]
            w = torch.softmax(self.attn(h), dim=1)
            return self.head((h * w).sum(dim=1))

    if not logits_path.is_file():
        feat_ext = AutoFeatureExtractor.from_pretrained(args.model_id)
        teacher = WhisperKWS(args.model_id, n_cls=num_classes).to(device)
        command_ids = {idx for name, idx in labels.items() if name not in {"unknown", "background"}}
        extra_roots = tuple(cfg.get("data", {}).get("extra_train_roots", []))
        tr_ds = AudioCommandsDataset(data_root, "train", labels, 16000, 3.0, extra_roots=extra_roots)
        va_ds = AudioCommandsDataset(data_root, "val", labels, 16000, 3.0)
        tr_collate = PadCropCollate(
            48000, command_ids, training=True,
            augmentation=build_augmentation(data_root, "train", labels, cfg, extra_roots=extra_roots),
            speed_augmentation=build_speed_augmentation("train", command_ids, cfg),
            context_augmentation=build_speech_context_augmentation(data_root, "train", command_ids, cfg, extra_roots=extra_roots),
            right_edge_prob=0.35, sample_rate=16000,
        )
        va_collate = PadCropCollate(48000, command_ids, training=False)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=tr_collate)
        va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=va_collate)

        opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=0.01)
        amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
        best_acc, best_sd = 0.0, None

        for ep in range(1, args.epochs + 1):
            teacher.train()
            tr_loss = tr_n = 0
            for waves, ys in tr_loader:
                inputs = feat_ext(list(waves.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                ys = ys.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = teacher(inputs)
                    loss = F.cross_entropy(logits, ys, label_smoothing=0.05)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                    opt.step()
                tr_loss += float(loss.item()) * len(ys)
                tr_n += len(ys)

            teacher.eval()
            correct = total = 0
            with torch.inference_mode():
                for waves, ys in va_loader:
                    inputs = feat_ext(list(waves.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits = teacher(inputs)
                    correct += int((logits.argmax(1).cpu() == ys).sum())
                    total += len(ys)
            acc = correct / max(total, 1)
            print(f"[Teacher] Epoch {ep}/{args.epochs}: train_loss={tr_loss / max(tr_n, 1):.4f} val_acc={acc:.4f}", flush=True)
            if acc >= best_acc:
                best_acc = acc
                best_sd = {k: v.cpu() for k, v in teacher.state_dict().items()}

        teacher.load_state_dict(best_sd)
        teacher.eval()

        # Evaluate teacher on val, synthetic_test, real_mined_test
        from ru_kws.audio.io import load_audio
        from sklearn.metrics import classification_report
        eval_metrics = {"val_acc": best_acc}
        for view, manifest in [
            ("synthetic_test", data_root / "evaluation" / "synthetic_test.jsonl"),
            ("real_mined_test", data_root / "evaluation" / "real_mined_test.jsonl"),
        ]:
            if manifest.is_file() and manifest.stat().st_size > 0:
                rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
                truth, preds = [], []
                for start in range(0, len(rows), 32):
                    batch_rows = rows[start : start + 32]
                    waves = [load_audio(data_root / r["path"], 16000) for r in batch_rows]
                    padded, _ = va_collate([(w, labels[r["label"]]) for w, r in zip(waves, batch_rows)])
                    inputs = feat_ext(list(padded.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        lg = teacher(inputs).argmax(1).cpu().tolist()
                    truth.extend([labels[r["label"]] for r in batch_rows])
                    preds.extend(lg)
                rep = classification_report(truth, preds, labels=list(range(num_classes)), target_names=names, output_dict=True, zero_division=0)
                eval_metrics[f"{view}_acc"] = round(sum(t == p for t, p in zip(truth, preds)) / len(truth), 4)
                eval_metrics[f"{view}_macro_f1"] = round(rep["macro avg"]["f1-score"], 4)
        (teacher_dir / "teacher_metrics.json").write_text(json.dumps(eval_metrics, indent=2) + "\n", encoding="utf-8")
        print("Teacher eval:", eval_metrics, flush=True)

        # Cache clean teacher logits aligned to train dataset IDs
        clean_loader = DataLoader(tr_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=va_collate)
        all_logits = []
        with torch.inference_mode():
            for waves, _ in clean_loader:
                inputs = feat_ext(list(waves.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    all_logits.append(teacher(inputs).float().cpu())
        logits_cat = torch.cat(all_logits, dim=0)
        by_id = {r["id"]: logits_cat[i] for i, r in enumerate(tr_ds.records)}
        torch.save({"logits_by_id": by_id, "teacher_metrics": eval_metrics}, logits_path)
        print("Saved teacher logits:", logits_path, flush=True)
    print(f"=== TEACHER_KD_READY: {logits_path} ===", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("inventory")

    iv4 = sub.add_parser("inspect-v4")
    iv4.add_argument("--dataset-name", default="russian_commands_v004_real_f5tts")

    pf = sub.add_parser("prune-f5-plan")
    pf.add_argument("--work-dir", default=str(WORK_SSD / "v4_work" / "russian_commands_v004_real_f5tts"))
    pf.add_argument("--train-time-left", type=int, default=1800)
    pf.add_argument("--eval-time-left", type=int, default=350)
    pf.add_argument("--train-hard-unk", type=int, default=1600)
    pf.add_argument("--eval-hard-unk", type=int, default=350)

    ln = sub.add_parser("launch")
    ln.add_argument("--job", required=True)
    ln.add_argument("rest", nargs=argparse.REMAINDER)

    st = sub.add_parser("status")
    st.add_argument("--job", default="")
    st.add_argument("--tail", type=int, default=35)

    pd = sub.add_parser("prepare-data")
    pd.add_argument("--dataset-name", default="russian_commands_v004_real_f5tts")
    pd.add_argument("--max-scan", type=int, default=25000)
    pd.add_argument("--max-cands", type=int, default=500)
    pd.add_argument("--real-unknown", type=int, default=15000)
    pd.add_argument("--refs-train", type=int, default=600)
    pd.add_argument("--refs-val", type=int, default=120)
    pd.add_argument("--refs-test", type=int, default=120)
    pd.add_argument("--f5-per-command", type=int, default=3000)
    pd.add_argument("--f5-hard-unknown", type=int, default=4000)
    pd.add_argument("--nfe-step", type=int, default=16)
    pd.add_argument("--audioset-total", type=int, default=1800)
    pd.add_argument("--babble-total", type=int, default=800)
    pd.add_argument("--procedural-total", type=int, default=400)
    pd.add_argument("--skip-mine", action="store_true")
    pd.add_argument("--skip-align", action="store_true")
    pd.add_argument("--skip-f5", action="store_true")

    se = sub.add_parser("build-silero-extra")
    se.add_argument("--out-dir", default="/content/silero_train_extra")
    se.add_argument("--per-command", type=int, default=350)
    se.add_argument("--hard-unknown", type=int, default=1000)
    se.add_argument("--seed", type=int, default=42)

    te = sub.add_parser("train-eval")
    te.add_argument("--config", required=True)
    te.add_argument("--run-name", required=True)
    te.add_argument("--data-root", required=True)
    te.add_argument("--extra-train-roots", nargs="*", default=[])
    te.add_argument("--batch-size", type=int, default=0)
    te.add_argument("--max-epochs", type=int, default=0)
    te.add_argument("--learning-rate", type=float, default=0.0)
    te.add_argument("--num-workers", type=int, default=None)
    te.add_argument("--base-c", type=int, default=0)
    te.add_argument("--teacher-logits", default="")
    te.add_argument("--kd-alpha", type=float, default=0.5)
    te.add_argument("--kd-temperature", type=float, default=2.5)

    tk = sub.add_parser("teacher-kd")
    tk.add_argument("--config", default="live_speech_v5.yaml")
    tk.add_argument("--teacher-name", default="v5_whisper_teacher")
    tk.add_argument("--model-id", default="openai/whisper-small")
    tk.add_argument("--data-root", required=True)
    tk.add_argument("--extra-train-roots", nargs="*", default=[])
    tk.add_argument("--batch-size", type=int, default=24)
    tk.add_argument("--epochs", type=int, default=6)
    tk.add_argument("--lr", type=float, default=3e-5)

    args = p.parse_args()
    if args.cmd == "launch" and args.rest and args.rest[0] == "--":
        args.rest = args.rest[1:]
    dispatch = {
        "setup": cmd_setup,
        "inventory": cmd_inventory,
        "inspect-v4": cmd_inspect_v4,
        "prune-f5-plan": cmd_prune_f5_plan,
        "launch": cmd_launch,
        "status": cmd_status,
        "prepare-data": cmd_prepare_data,
        "build-silero-extra": cmd_build_silero_extra,
        "train-eval": cmd_train_eval,
        "teacher-kd": cmd_teacher_kd,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
