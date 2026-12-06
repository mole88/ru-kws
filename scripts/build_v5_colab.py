"""Build the self-contained v5 overnight Colab notebook for live-speech RU KWS."""
import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUT_NOTEBOOK = ROOT / "notebooks" / "ru_kws_v5_overnight_colab.ipynb"


def to_lines(text: str) -> list[str]:
    text = dedent(text).strip("\n")
    lines = text.splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def md_cell(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": to_lines(text),
    }


def code_cell(cell_id: str, code: str) -> dict:
    src = to_lines(code)
    meta = {"cellView": "form"} if any("#@param" in ln for ln in src) else {}
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": src,
    }


def build_notebook() -> Path:
    cells = [
        md_cell(
            "v5-00-intro",
            r"""# Russian KWS v5: Autonomous Live-Speech Training, Distillation & Android TFLite

Полный автономный пайплайн улучшения качества распознавания команд на живой речи при сохранении совместимости с Android (`[1, 48000] -> [1, 8]` float32, pure TFLite builtin ops):
1. **Данные (`v4_data_pipeline.py`)**: майнинг реальных команд и сложных `unknown` из 4 открытых русских корпусов + синтез на 600–1400+ живых голосах (`Misha24-10/F5-TTS_RUSSIAN`) с ASR-контролем (`faster-whisper large-v3-turbo`) + реальные фоны (`AudioSet` + `babble`) и `MIT RIR`.
2. **Честный непрерывный тест на ложные срабатывания (`continuous_negative_real.wav`)**: до 45 минут реальной русской речи из held-out `test`-сплитов без команд (метрика **FA/hour**).
3. **Улучшенный фронтенд и архитектура (`exp/live-speech-overnight`)**: Clamped Per-Window CMVN, Temporal Attentive-Statistics Pooling, Squeeze-and-Excitation, SpeechContextMix, Active-Speech SNR, MicEQ, SoftClip, Silence-BG, EMA, Cosine Warmup, Mixup.
4. **Teacher -> Student дистилляция**: дообучение `openai/whisper-small` encoder как Teacher на том же train-сплите и дистилляция мягких логитов в Android `BC-ResNet-Attn-SE` (`base_c=64` и компактный `base_c=48`).
5. **Экспорт TFLite (`FP32` / `FP16` / `dynamic_int8`) + калибровка порогов + полный отчёт на Drive.**""",
        ),
        code_cell(
            "v5-01-drive-gpu",
            r"""#@title 1. Проверка GPU и подключение Google Drive
import os
import shutil
import subprocess
from google.colab import drive

smi = subprocess.run(["nvidia-smi"], text=True, capture_output=True)
if smi.returncode != 0:
    raise RuntimeError("GPU не обнаружен! Выберите Runtime -> Change runtime type -> A100 / L4 / H100 / T4.")
print(smi.stdout.strip())

drive.mount("/content/drive")
for label, path in [("Local /content", "/content"), ("Scratch", "/content/local-scratch"), ("Google Drive", "/content/drive/MyDrive")]:
    if os.path.exists(path):
        du = shutil.disk_usage(path)
        print(f"{label:16s}: {du.free / (1024**3):.1f} GiB free / {du.total / (1024**3):.1f} GiB")
""",
        ),
        code_cell(
            "v5-02-setup",
            r"""#@title 2. Настройки запуска, синхронизация ветки и установка зависимостей
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/mole88/ru-kws.git"  #@param {type:"string"}
REPO_REF = "exp/live-speech-overnight"  #@param {type:"string"}
DRIVE_BASE = Path("/content/drive/MyDrive/russian_commands")
DRIVE_REPO_TAR = DRIVE_BASE / "ru_kws_exp_live_speech_overnight.tar.gz"

DATASET_PRESET = "Production (~40K clips)"  #@param ["Smoke (~350 clips)", "Production (~40K clips)", "Max Quality (~70K clips)"]
RUN_PREFIX = "v5_overnight"  #@param {type:"string"}
ENABLE_TEACHER_KD = True  #@param {type:"boolean"}
TRAIN_COMPACT_C48 = True  #@param {type:"boolean"}
MERGE_V003_AND_SERGEY = True  #@param {type:"boolean"}
HF_TOKEN = ""  #@param {type:"string"}

if HF_TOKEN.strip():
    os.environ["HF_TOKEN"] = HF_TOKEN.strip()
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

SSD_ROOT = Path("/content/local-scratch") if (Path("/content/local-scratch").is_dir() and shutil.disk_usage("/content/local-scratch").free > shutil.disk_usage("/content").free) else Path("/content")
REPO = SSD_ROOT / "ru-kws"
if REPO.exists():
    shutil.rmtree(REPO)

cloned = False
try:
    subprocess.run(["git", "clone", "--branch", REPO_REF, "--depth", "1", REPO_URL, str(REPO)], check=True)
    cloned = True
except subprocess.CalledProcessError:
    if DRIVE_REPO_TAR.is_file():
        REPO.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(DRIVE_REPO_TAR), "-C", str(REPO)], check=True)
        cloned = True
    else:
        print(f"Ветка {REPO_REF} не найдена на origin и нет {DRIVE_REPO_TAR}; клонируем dev.")
        subprocess.run(["git", "clone", "--branch", "dev", "--depth", "1", REPO_URL, str(REPO)], check=True)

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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "--no-deps"], check=True)

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

RUNS_ROOT = DRIVE_BASE / "runs"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)
print("Repo ready:", REPO, "| cloned target branch:", cloned)
""",
        ),
        code_cell(
            "v5-03-data-v4",
            r"""#@title 3. Сборка / загрузка датасета v4 и построение leak-free continuous_negative_real.wav
import importlib.util
import json
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf

V4_NAME = "russian_commands_v004_real_f5tts"
V4_ZIP = DRIVE_BASE / f"{V4_NAME}.zip"
V4_WORK = SSD_ROOT / "v4_work" / V4_NAME
V4_FINAL = SSD_ROOT / "v4_final" / V4_NAME
DRIVE_CKPT = DRIVE_BASE / "_v4_checkpoints" / V4_NAME
SERGEY_ZIP = DRIVE_BASE / "sergey_training_bundle.zip"
VANYA_ZIP = DRIVE_BASE / "recordings_vanya.zip"
V003_ZIP = DRIVE_BASE / "russian_commands_v003_clean.zip"

PRESET_CFG = {
    "Smoke (~350 clips)": dict(scan=2000, cand=15, unk=150, rt=30, rv=10, rts=10, cmd=20, hunk=40, aset=40, bab=20, proc=15),
    "Production (~40K clips)": dict(scan=25000, cand=500, unk=15000, rt=600, rv=120, rts=120, cmd=3000, hunk=4000, aset=1800, bab=800, proc=400),
    "Max Quality (~70K clips)": dict(scan=60000, cand=1200, unk=25000, rt=1000, rv=200, rts=200, cmd=5500, hunk=8000, aset=2500, bab=1200, proc=500),
}[DATASET_PRESET]

def sync_dir(src: Path, dst: Path, subdirs=("progress", "plans", "staged", "sources", "mining", "audio", "augmentation")):
    copied = 0
    for sub in subdirs:
        s_sub = src / sub
        if not s_sub.exists():
            continue
        for item in s_sub.rglob("*"):
            if item.is_file():
                target = dst / item.relative_to(src)
                if not (target.exists() and target.stat().st_size == item.stat().st_size):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, target)
                    copied += 1
    return copied

if V4_ZIP.is_file():
    print("Найден готовый архив на Drive:", V4_ZIP)
    extract_dir = SSD_ROOT / "extracted_v4"
    if not (V4_FINAL / "quality_report.json").is_file():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(V4_ZIP) as zf:
            zf.extractall(extract_dir)
        roots = [p.parent for p in extract_dir.rglob("labels.json") if (p.parent / "splits/train.jsonl").is_file()]
        assert len(roots) == 1, f"Unexpected v4 roots: {roots}"
        V4_FINAL = roots[0]
else:
    if DRIVE_CKPT.exists():
        print("Restored checkpoint files:", sync_dir(DRIVE_CKPT, V4_WORK))
    pipe = REPO / "scripts" / "v4_data_pipeline.py"
    subprocess.run([sys.executable, str(pipe), "mine-corpora", "--root", str(V4_WORK),
                    "--max-scan-per-split", str(PRESET_CFG["scan"]),
                    "--max-candidates-per-cmd", str(PRESET_CFG["cand"]),
                    "--real-unknown-total", str(PRESET_CFG["unk"]),
                    "--refs-train", str(PRESET_CFG["rt"]),
                    "--refs-val", str(PRESET_CFG["rv"]),
                    "--refs-test", str(PRESET_CFG["rts"])], check=True)
    sync_dir(V4_WORK, DRIVE_CKPT)
    subprocess.run([sys.executable, str(pipe), "align-mined", "--root", str(V4_WORK),
                    "--whisper-model", "large-v3-turbo", "--device", "auto"], check=True)
    sync_dir(V4_WORK, DRIVE_CKPT)
    f5_cmd = [sys.executable, str(pipe), "generate-f5tts", "--root", str(V4_WORK),
              "--per-command", str(PRESET_CFG["cmd"]), "--hard-unknown", str(PRESET_CFG["hunk"]),
              "--nfe-step", "16", "--asr-qc", "--whisper-model", "large-v3-turbo", "--device", "auto"]
    if SERGEY_ZIP.is_file():
        f5_cmd.extend(["--sergey-zip", str(SERGEY_ZIP)])
    last_sync = time.monotonic()
    with subprocess.Popen(f5_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if time.monotonic() - last_sync >= 300:
                sync_dir(V4_WORK, DRIVE_CKPT, subdirs=("progress", "plans", "staged", "sources", "audio/f5tts"))
                last_sync = time.monotonic()
        if proc.wait() != 0:
            raise RuntimeError("generate-f5tts failed")
    sync_dir(V4_WORK, DRIVE_CKPT)
    subprocess.run([sys.executable, str(pipe), "build-backgrounds", "--root", str(V4_WORK),
                    "--audioset-total", str(PRESET_CFG["aset"]),
                    "--babble-total", str(PRESET_CFG["bab"]),
                    "--procedural-total", str(PRESET_CFG["proc"])], check=True)
    fin_cmd = [sys.executable, str(pipe), "finalize", "--root", str(V4_WORK), "--out-dir", str(V4_FINAL), "--window-seconds", "3.0"]
    if SERGEY_ZIP.is_file():
        fin_cmd.extend(["--sergey-zip", str(SERGEY_ZIP)])
    if VANYA_ZIP.is_file():
        fin_cmd.extend(["--vanya-zip", str(VANYA_ZIP)])
    subprocess.run(fin_cmd, check=True)
    shutil.make_archive(str(DRIVE_BASE / V4_NAME), "zip", root_dir=V4_FINAL.parent, base_dir=V4_FINAL.name)

# Построим честный command-free тест длительностью до 45 минут только из test real_unknown
NEG_WAV = SSD_ROOT / "continuous_negative_real.wav"
test_rows = [json.loads(l) for l in (V4_FINAL / "splits" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
real_neg_rows = [r for r in test_rows if r.get("label") == "unknown" and r.get("engine") == "real_corpus"]
rng = random.Random(42)
rng.shuffle(real_neg_rows)
chunks = []
total_samples = 0
max_samples = 45 * 60 * 16000
for r in real_neg_rows:
    y, sr = sf.read(V4_FINAL / r["path"], dtype="float32")
    assert sr == 16000
    gap = np.zeros(rng.randint(4800, 19200), dtype=np.float32)
    chunks.extend([y, gap])
    total_samples += len(y) + len(gap)
    if total_samples >= max_samples:
        break
if chunks:
    sf.write(NEG_WAV, np.concatenate(chunks), 16000, subtype="PCM_16")
    print(f"Leak-free negative test WAV: {NEG_WAV} ({total_samples / 16000 / 60:.1f} min, {len(chunks)//2} clips)")
""",
        ),
        code_cell(
            "v5-04-merge-train",
            r"""#@title 4. Подготовка объединённого конфига и обучение Student моделей (C64 + Compact C48)
import yaml
import zipfile

EXTRA_ROOTS = []
if MERGE_V003_AND_SERGEY:
    for name, zpath in [("v003", V003_ZIP), ("sergey", SERGEY_ZIP)]:
        if zpath.is_file():
            dst = SSD_ROOT / f"extra_{name}"
            if not dst.exists():
                dst.mkdir(parents=True)
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(dst)
            found = [p.parent for p in dst.rglob("labels.json") if (p.parent / "splits/train.jsonl").is_file()]
            if len(found) == 1:
                EXTRA_ROOTS.append(str(found[0]))
print("Extra train roots:", EXTRA_ROOTS)

def make_cfg(base_name: str, out_name: str):
    cfg = yaml.safe_load((REPO / "configs" / base_name).read_text(encoding="utf-8"))
    if EXTRA_ROOTS:
        cfg["data"] = {"extra_train_roots": EXTRA_ROOTS}
    out_path = SSD_ROOT / out_name
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path

CFG_C64 = make_cfg("live_speech_v5.yaml", "live_speech_v5_merged.yaml")
RUN_C64 = RUNS_ROOT / f"{RUN_PREFIX}_c64"
if not (RUN_C64 / "checkpoints" / "best.pt").is_file():
    subprocess.run([sys.executable, "-m", "ru_kws.train", "--config", str(CFG_C64),
                    "--data-root", str(V4_FINAL), "--run-dir", str(RUN_C64), "--device", "auto"],
                   cwd=REPO, check=True)

RUN_C48 = None
if TRAIN_COMPACT_C48:
    CFG_C48 = make_cfg("live_speech_v5_compact.yaml", "live_speech_v5_compact_merged.yaml")
    RUN_C48 = RUNS_ROOT / f"{RUN_PREFIX}_c48"
    if not (RUN_C48 / "checkpoints" / "best.pt").is_file():
        subprocess.run([sys.executable, "-m", "ru_kws.train", "--config", str(CFG_C48),
                        "--data-root", str(V4_FINAL), "--run-dir", str(RUN_C48), "--device", "auto"],
                       cwd=REPO, check=True)
""",
        ),
        code_cell(
            "v5-05-teacher-kd",
            r"""#@title 5. Fine-tune Whisper-small Teacher -> Cache Logits -> Distill into Android Student
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoFeatureExtractor, WhisperModel
from ru_kws.config import load_config, seed_everything
from ru_kws.data.dataset import AudioCommandsDataset
from ru_kws.data.collate import PadCropCollate
from ru_kws.data.manifest import read_labels
from ru_kws.data.augmentation import build_augmentation, build_speech_context_augmentation, build_speed_augmentation

RUN_KD = None
if ENABLE_TEACHER_KD:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = read_labels(V4_FINAL)
    num_classes = len(labels)
    cfg = load_config(CFG_C64)
    TEACHER_DIR = RUNS_ROOT / f"{RUN_PREFIX}_whisper_teacher"
    TEACHER_DIR.mkdir(parents=True, exist_ok=True)
    TEACHER_LOGITS_PATH = TEACHER_DIR / "teacher_logits.pt"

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
            pooled = (h * w).sum(dim=1)
            return self.head(pooled)

    if not TEACHER_LOGITS_PATH.is_file():
        feat_ext = AutoFeatureExtractor.from_pretrained("openai/whisper-small")
        teacher = WhisperKWS(n_cls=num_classes).to(device)
        command_ids = {idx for name, idx in labels.items() if name not in {"unknown", "background"}}
        extra_roots = tuple(cfg.get("data", {}).get("extra_train_roots", []))
        tr_ds = AudioCommandsDataset(V4_FINAL, "train", labels, 16000, 3.0, extra_roots=extra_roots)
        va_ds = AudioCommandsDataset(V4_FINAL, "val", labels, 16000, 3.0)
        tr_collate = PadCropCollate(
            48000, command_ids, training=True,
            augmentation=build_augmentation(V4_FINAL, "train", labels, cfg, extra_roots=extra_roots),
            speed_augmentation=build_speed_augmentation("train", command_ids, cfg),
            context_augmentation=build_speech_context_augmentation(V4_FINAL, "train", command_ids, cfg, extra_roots=extra_roots),
            right_edge_prob=0.35, sample_rate=16000,
        )
        va_collate = PadCropCollate(48000, command_ids, training=False)
        tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=2, collate_fn=tr_collate)
        va_loader = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=2, collate_fn=va_collate)
        opt = torch.optim.AdamW(teacher.parameters(), lr=3e-5, weight_decay=0.01)
        best_acc = 0.0
        best_sd = None
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        for ep in range(1, 7):
            teacher.train()
            for waves, ys in tr_loader:
                inputs = feat_ext(list(waves.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                ys = ys.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = teacher(inputs)
                    loss = F.cross_entropy(logits, ys, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                opt.step()
            teacher.eval()
            correct = total = 0
            with torch.inference_mode():
                for waves, ys in va_loader:
                    inputs = feat_ext(list(waves.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = teacher(inputs)
                    correct += int((logits.argmax(1).cpu() == ys).sum())
                    total += len(ys)
            acc = correct / max(total, 1)
            print(f"[Teacher] Epoch {ep}: val_acc={acc:.4f}", flush=True)
            if acc >= best_acc:
                best_acc = acc
                best_sd = {k: v.cpu() for k, v in teacher.state_dict().items()}
        teacher.load_state_dict(best_sd)
        teacher.eval()
        # Cache clean teacher logits aligned to train dataset IDs
        clean_loader = DataLoader(tr_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=va_collate)
        all_logits = []
        with torch.inference_mode():
            for waves, _ in clean_loader:
                inputs = feat_ext(list(waves.numpy()), sampling_rate=16000, return_tensors="pt").input_features.to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    all_logits.append(teacher(inputs).float().cpu())
        logits_cat = torch.cat(all_logits, dim=0)
        by_id = {r["id"]: logits_cat[i] for i, r in enumerate(tr_ds.records)}
        torch.save({"logits_by_id": by_id, "teacher_val_acc": best_acc}, TEACHER_LOGITS_PATH)
        print("Saved teacher logits:", TEACHER_LOGITS_PATH)

    kd_cfg = yaml.safe_load(CFG_C64.read_text(encoding="utf-8"))
    kd_cfg["training"]["teacher_logits_path"] = str(TEACHER_LOGITS_PATH)
    kd_cfg["training"]["kd_alpha"] = 0.5
    kd_cfg["training"]["kd_temperature"] = 2.5
    CFG_KD = SSD_ROOT / "live_speech_v5_kd.yaml"
    CFG_KD.write_text(yaml.safe_dump(kd_cfg, sort_keys=False), encoding="utf-8")
    RUN_KD = RUNS_ROOT / f"{RUN_PREFIX}_kd_c64"
    if not (RUN_KD / "checkpoints" / "best.pt").is_file():
        subprocess.run([sys.executable, "-m", "ru_kws.train", "--config", str(CFG_KD),
                        "--data-root", str(V4_FINAL), "--run-dir", str(RUN_KD), "--device", "auto"],
                       cwd=REPO, check=True)
""",
        ),
        code_cell(
            "v5-06-export-eval",
            r"""#@title 6. Экспорт Android TFLite (FP32 / FP16 / INT8), бенчмарки и калибровка порогов
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter
from ru_kws.export.tflite import export_checkpoint_to_tflite

CANDIDATE_RUNS = [("v5_c64", RUN_C64)]
if RUN_C48 is not None:
    CANDIDATE_RUNS.append(("v5_c48_compact", RUN_C48))
if RUN_KD is not None:
    CANDIDATE_RUNS.append(("v5_kd_c64", RUN_KD))

LABELS_PATH = V4_FINAL / "labels.json"
BG_IDX = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["background"]
SERGEY_CONT_WAV = DRIVE_BASE / "continuous_sergey" / "continuous.wav"
SERGEY_CONT_ANN = DRIVE_BASE / "continuous_sergey" / "continuous.json"

summary_rows = []
for name, run_dir in CANDIDATE_RUNS:
    ckpt = run_dir / "checkpoints" / "best.pt"
    if not ckpt.is_file():
        continue
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    for quant in ("fp32", "dynamic_int8"):
        tflite_path = export_dir / f"{name}_{quant}.tflite"
        if not tflite_path.is_file():
            try:
                eq = export_checkpoint_to_tflite(ckpt, tflite_path, quantization=quant, use_ema=True)
                print(f"[Export] {tflite_path.name}: size={eq['size_bytes']/1048576:.2f} MiB | diff={eq['max_logit_difference']:.5f} | flex_ops={eq['custom_or_flex_ops']}")
            except Exception as exc:
                print(f"[Export WARN] {name} ({quant}) skipped: {exc}")
                continue
        if quant != "fp32" and not tflite_path.is_file():
            continue

        # Silence & latency probe
        interp = Interpreter(model_path=str(tflite_path), num_threads=2)
        interp.allocate_tensors()
        inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
        def infer_probs(x):
            interp.set_tensor(inp["index"], np.ascontiguousarray(x, dtype=np.float32))
            interp.invoke()
            sc = interp.get_tensor(out["index"])[0].astype(np.float64)
            ex = np.exp(sc - sc.max())
            return ex / ex.sum()
        p_zero_bg = float(infer_probs(np.zeros((1, 48000), dtype=np.float32))[BG_IDX])
        rng = np.random.default_rng(42)
        low_x = rng.standard_normal((1, 48000)).astype(np.float32) * (10 ** (-60 / 20))
        p_low_bg = float(infer_probs(low_x)[BG_IDX])
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            infer_probs(low_x)
            ts.append((time.perf_counter() - t0) * 1000.0)

        eval_root = run_dir / "eval" / quant
        row = {
            "model": f"{name}_{quant}",
            "path": str(tflite_path),
            "size_mib": round(tflite_path.stat().st_size / 1048576.0, 3),
            "cpu_ms_med": round(float(np.median(ts)), 2),
            "silence_zeros_p_bg": round(p_zero_bg, 4),
            "noise_60dbfs_p_bg": round(p_low_bg, 4),
        }
        for view, manifest in [
            ("val", V4_FINAL / "splits" / "val.jsonl"),
            ("synthetic_test", V4_FINAL / "evaluation" / "synthetic_test.jsonl"),
            ("real_mined_test", V4_FINAL / "evaluation" / "real_mined_test.jsonl"),
            ("vanya_test", V4_FINAL / "evaluation" / "vanya_test.jsonl"),
        ]:
            if manifest.is_file() and manifest.stat().st_size > 0:
                odir = eval_root / view
                if not (odir / "metrics.json").is_file():
                    subprocess.run([sys.executable, str(REPO / "scripts/evaluate_tflite.py"),
                                    "--model", str(tflite_path), "--dataset-root", str(V4_FINAL),
                                    "--manifest", str(manifest), "--labels", str(LABELS_PATH),
                                    "--split", "val" if view == "val" else "test",
                                    "--long-commands", "error", "--label-smoothing", "0", "--output-dir", str(odir)],
                                   cwd=REPO, check=True)
                m = json.loads((odir / "metrics.json").read_text(encoding="utf-8"))
                row[f"{view}_acc"] = round(m["accuracy"], 4)
                row[f"{view}_macro_f1"] = round(m["classification_report"]["macro avg"]["f1-score"], 4)

        if NEG_WAV.is_file():
            neg_dir = eval_root / "negative_real"
            if not (neg_dir / "metrics.json").is_file():
                subprocess.run([sys.executable, str(REPO / "scripts/evaluate_continuous_tflite.py"),
                                "--model", str(tflite_path), "--wav", str(NEG_WAV),
                                "--labels", str(LABELS_PATH), "--negative-only", "--output-dir", str(neg_dir)],
                               cwd=REPO, check=True)
            nm = json.loads((neg_dir / "metrics.json").read_text(encoding="utf-8"))
            row["neg_real_fa_per_hr"] = round(nm["false_positives_per_hour"], 2)

        if SERGEY_CONT_WAV.is_file() and SERGEY_CONT_ANN.is_file():
            cont_dir = eval_root / "continuous_sergey"
            if not (cont_dir / "metrics.json").is_file():
                subprocess.run([sys.executable, str(REPO / "scripts/evaluate_continuous_tflite.py"),
                                "--model", str(tflite_path), "--wav", str(SERGEY_CONT_WAV),
                                "--annotations", str(SERGEY_CONT_ANN), "--labels", str(LABELS_PATH),
                                "--allow-draft", "--resample", "--output-dir", str(cont_dir)],
                               cwd=REPO, check=True)
            cm = json.loads((cont_dir / "metrics.json").read_text(encoding="utf-8"))
            row["cont_sergey_f1"] = round(cm["f1"], 4) if cm["f1"] is not None else None
            # Calibrate per-class thresholds
            cal_json = eval_root / "calibrated_thresholds.json"
            cal_cmd = [sys.executable, str(REPO / "scripts/calibrate_thresholds.py"),
                       "--windows", str(cont_dir / "windows.csv"),
                       "--annotations", str(SERGEY_CONT_ANN),
                       "--wav", str(SERGEY_CONT_WAV),
                       "--labels", str(LABELS_PATH), "--allow-draft",
                       "--output-thresholds", str(cal_json),
                       "--output-summary", str(eval_root / "calibration_summary.json")]
            if NEG_WAV.is_file():
                cal_cmd.extend(["--negative-windows", str(eval_root / "negative_real" / "windows.csv")])
            subprocess.run(cal_cmd, cwd=REPO, check=True)

        summary_rows.append(row)

df = pd.DataFrame(summary_rows)
display(df)
OUT_SUMMARY = RUNS_ROOT / f"{RUN_PREFIX}_summary.csv"
df.to_csv(OUT_SUMMARY, index=False)
print("Saved summary:", OUT_SUMMARY)
""",
        ),
    ]

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    OUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    OUT_NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    parsed = json.loads(OUT_NOTEBOOK.read_text(encoding="utf-8"))
    for idx, c in enumerate(parsed["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"Generated and AST-verified {OUT_NOTEBOOK}")
    return OUT_NOTEBOOK


if __name__ == "__main__":
    build_notebook()
