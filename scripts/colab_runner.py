"""Modular Colab runner for autonomous live-speech RU KWS training, mining, KD, and export."""
import argparse
import collections
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import zipfile

REPO = Path(__file__).resolve().parents[1]
DRIVE_BASE = Path("/content/drive/MyDrive/russian_commands")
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

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"ENV | torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={gpu_name}", flush=True)

    # Quick TFLite exportability smoke check for v5 CMVN + SE + Attentive-Stats Pooling
    from ru_kws.audio.frontend import LogMelFrontend
    from ru_kws.export.tflite import AudioCommandModel, ExportableLogMelFrontend, verify_tflite_equivalence
    from ru_kws.models.bcresnet import BCResNets
    import litert_torch
    import tempfile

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

    rc_dir = DRIVE_BASE
    rc_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== russian_commands tree (depth<=3) ===", flush=True)
    for p in sorted(rc_dir.rglob("*")):
        rel = p.relative_to(rc_dir)
        if len(rel.parts) <= 3:
            if p.is_file():
                print(f"  {rel} ({p.stat().st_size / 1048576:.2f} MiB)")
            else:
                print(f"  {rel}/")

    print("\n=== Relevant archives/WAVs across MyDrive (depth<=4) ===", flush=True)
    keywords = ("russian_commands", "v001", "v002", "v003", "v004", "sergey", "vanya", "continuous", "podcast", "ru_kws", "bcresnet")
    for p in sorted(mydrive.rglob("*")):
        try:
            rel = p.relative_to(mydrive)
        except Exception:
            continue
        if len(rel.parts) > 4:
            continue
        low = p.name.lower()
        if any(k in low for k in keywords) and p.is_file():
            print(f"  {rel} ({p.stat().st_size / 1048576:.2f} MiB)")

    ck_root = rc_dir / "_v4_checkpoints"
    if ck_root.is_dir():
        for ck in sorted(ck_root.iterdir()):
            if not ck.is_dir():
                continue
            print(f"\n=== Checkpoint: {ck.name} ===", flush=True)
            for sub in ["progress", "plans", "staged", "sources", "mining"]:
                sp = ck / sub
                if sp.is_dir():
                    for f in sorted(sp.iterdir()):
                        if f.is_file():
                            if f.suffix == ".jsonl":
                                n = sum(1 for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
                                print(f"  {sub}/{f.name}: {n} lines")
                            else:
                                print(f"  {sub}/{f.name}: {f.read_text(encoding='utf-8', errors='ignore')[:400]}")
            audio_dir = ck / "audio"
            if audio_dir.is_dir():
                for d in sorted(audio_dir.iterdir()):
                    if d.is_dir():
                        cnt = sum(1 for _ in d.rglob("*.wav"))
                        print(f"  audio/{d.name}: {cnt} wavs")

    for zname in sorted(rc_dir.glob("*.zip")):
        print(f"\n=== ZIP inspection: {zname.name} ===", flush=True)
        with zipfile.ZipFile(zname) as zf:
            for n in zf.namelist():
                if n.endswith(("quality_report.json", "labels.json")):
                    print(" ", n, zf.read(n).decode("utf-8", errors="ignore")[:1000])

    print("=== SETUP_AND_INVENTORY_DONE ===", flush=True)


def cmd_setup(_args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    _ensure_drive()

    print("REPO HEAD:", subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip(), flush=True)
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

    print("Installing dependencies...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "--no-deps"], check=True)
    _run_inventory()


def cmd_inventory(_args) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    _ensure_drive()
    _run_inventory()


def _find_extracted_root(parent: Path) -> Path | None:
    roots = [p.parent for p in parent.rglob("labels.json") if (p.parent / "splits/train.jsonl").is_file() and "__MACOSX" not in p.parts]
    return roots[0] if len(roots) == 1 else None


def _ensure_zip_extracted(zip_path: Path, dst_dir: Path) -> Path | None:
    if not zip_path.is_file():
        return None
    marker = dst_dir / ".ok"
    if not marker.is_file():
        dst_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dst_dir)
        marker.write_text("ok", encoding="utf-8")
    return _find_extracted_root(dst_dir)


def cmd_prepare_data(args) -> None:
    _ensure_drive()
    pipe = REPO / "scripts" / "v4_data_pipeline.py"
    name = args.dataset_name
    work_dir = WORK_SSD / "v4_work" / name
    final_dir = WORK_SSD / "v4_final" / name
    drive_ckpt = DRIVE_BASE / "_v4_checkpoints" / name
    out_zip = DRIVE_BASE / f"{name}.zip"

    if args.from_zip and Path(args.from_zip).is_file() and not out_zip.is_file():
        root = _ensure_zip_extracted(Path(args.from_zip), WORK_SSD / "v4_existing")
        if root is not None:
            print(f"Using existing dataset root: {root}", flush=True)
            final_dir = root

    if not (final_dir / "quality_report.json").is_file():
        if out_zip.is_file():
            root = _ensure_zip_extracted(out_zip, WORK_SSD / "v4_extracted" / name)
            assert root is not None
            final_dir = root
        else:
            if drive_ckpt.is_dir():
                restored = _sync_dir(drive_ckpt, work_dir)
                print(f"Restored {restored} files from {drive_ckpt}", flush=True)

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
                sergey_zip = DRIVE_BASE / "sergey_training_bundle.zip"
                if sergey_zip.is_file():
                    f5_cmd.extend(["--sergey-zip", str(sergey_zip)])
                last_sync = time.monotonic()
                with subprocess.Popen(f5_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        if time.monotonic() - last_sync >= 300:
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

    # Build leak-free negative continuous benchmark from test real_unknown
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
        gap = np.zeros(rng.randint(4800, 19200), dtype=np.float32)
        chunks.extend([y, gap])
        total += len(y) + len(gap)
        if total >= max_n:
            break
    if chunks:
        sf.write(neg_wav, np.concatenate(chunks), 16000, subtype="PCM_16")
        print(f"Negative continuous WAV: {neg_wav} ({total / 16000 / 60:.1f} min)", flush=True)
    print("FINAL_DATA_ROOT:", final_dir, flush=True)
    print("=== PREPARE_DATA_DONE ===", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("inventory")
    pd = sub.add_parser("prepare-data")
    pd.add_argument("--dataset-name", default="russian_commands_v004_real_f5tts")
    pd.add_argument("--from-zip", default="")
    pd.add_argument("--max-scan", type=int, default=25000)
    pd.add_argument("--max-cands", type=int, default=500)
    pd.add_argument("--real-unknown", type=int, default=15000)
    pd.add_argument("--refs-train", type=int, default=600)
    pd.add_argument("--refs-val", type=int, default=120)
    pd.add_argument("--refs-test", type=int, default=120)
    pd.add_argument("--f5-per-command", type=int, default=1500)
    pd.add_argument("--f5-hard-unknown", type=int, default=2500)
    pd.add_argument("--nfe-step", type=int, default=16)
    pd.add_argument("--audioset-total", type=int, default=1800)
    pd.add_argument("--babble-total", type=int, default=800)
    pd.add_argument("--procedural-total", type=int, default=400)
    pd.add_argument("--skip-mine", action="store_true")
    pd.add_argument("--skip-align", action="store_true")
    pd.add_argument("--skip-f5", action="store_true")

    args = p.parse_args()
    if args.cmd == "setup":
        cmd_setup(args)
    elif args.cmd == "inventory":
        cmd_inventory(args)
    elif args.cmd == "prepare-data":
        cmd_prepare_data(args)


if __name__ == "__main__":
    main()
