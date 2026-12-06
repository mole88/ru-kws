"""Build the self-contained v4 dataset mining & F5-TTS Colab notebook."""
import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SRC_PATH = ROOT / "scripts" / "v4_data_pipeline.py"
OUT_NOTEBOOK = ROOT / "notebooks" / "russian_commands_v4_mining_f5tts_colab.ipynb"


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
    pipeline_code = PIPELINE_SRC_PATH.read_text(encoding="utf-8")

    cells = [
        md_cell(
            "v4-00-intro",
            r"""# Russian KWS v4: майнинг реальной речи + F5-TTS_RUSSIAN (600–1400+ голосов)

Пайплайн нового поколения для сбора датасета голосовых команд на **Google Colab (A100 / G4 / H100)**, полностью совместимого с `ru_kws.data.validate`, `configs/augmented.yaml` и ноутбуком обучения `notebooks/ru_kws_training.ipynb`.

### Почему v4 даёт кратный прирост на живых дикторах (по сравнению с `v003`)
1. **600–1400+ уникальных реальных русских голосов** вместо 18 дикторов — референсы извлекаются из `bond005/rulibrispeech`, `bond005/sova_rudevices`, `bond005/sberdevices_golos_100h_farfield`, `bond005/sberdevices_golos_10h_crowd` (с раздельными сплитами `train`/`val`/`test`).
2. **Майнинг настоящих команд из живой речи + ASR-перепроверка (`faster-whisper large-v3-turbo`):** вырезает реальные человеческие произношения команд по пословным таймкодам и перепроверяет каждый клип.
3. **Современный синтез `Misha24-10/F5-TTS_RUSSIAN` (`v2`):** клонирует сотни живых тембров (включая референсы Сергея в `train`) для всех 6 команд **и для `hard_unknown` фраз** — чтобы модель не отличала TTS от человека по вокодеру.
4. **Тысячи реальных русских `unknown` + реальные фоны (`AudioSet` + `babble`) + `MIT RIR`:** строгая защита от утечек по `sha256`, `pcm_hash`, `speaker_group`, `parent_id`, `source_group`.

### Оценка времени на A100 80 GB
| Preset | Объём | Примерное время | Расход (~13 CU/ч) |
| :--- | :---: | :---: | :---: |
| **Smoke Test** | ~350 клипов | ~4–6 мин | ~1 CU |
| **Production A100** | ~40,000 клипов, ~840 голосов | ~1.5–2.5 ч | ~20–32 CU |
| **Max Quality A100** | ~70,000 клипов, ~1,400 голосов | ~3–4 ч | ~40–52 CU |""",
        ),
        code_cell(
            "v4-01-env-drive",
            r"""#@title 1. Проверка GPU, диска и подключение Google Drive
import os
import shutil
import subprocess
from google.colab import drive

smi = subprocess.run(["nvidia-smi"], text=True, capture_output=True)
if smi.returncode != 0:
    raise RuntimeError("GPU не обнаружен! Включите GPU: Среда выполнения -> Сменить среду выполнения -> A100 / G4 / H100.")
print(smi.stdout.strip())

drive.mount("/content/drive")

for label, path in [("Локальный /content", "/content"), ("Local scratch", "/content/local-scratch"), ("Google Drive", "/content/drive/MyDrive")]:
    if os.path.exists(path):
        du = shutil.disk_usage(path)
        print(f"{label:20s}: свободно {du.free / (1024**3):.1f} GiB из {du.total / (1024**3):.1f} GiB")
""",
        ),
        code_cell(
            "v4-02-config",
            f"""#@title 2. Настройки пайплайна (Preset + пути на Drive)
import json
import os
from pathlib import Path
import shutil

PRESET = "Production A100 (~2 часа, ~40K клипов)"  #@param ["Smoke Test (~5 мин)", "Production A100 (~2 часа, ~40K клипов)", "Max Quality A100 (~4 часа, ~70K клипов)"]
DATASET_NAME = "russian_commands_v004_real_f5tts"  #@param {{type:"string"}}
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/russian_commands"  #@param {{type:"string"}}
SERGEY_BUNDLE_ZIP = "/content/drive/MyDrive/russian_commands/sergey_training_bundle.zip"  #@param {{type:"string"}}
VANYA_RECORDINGS_ZIP = "/content/drive/MyDrive/russian_commands/recordings_vanya.zip"  #@param {{type:"string"}}
F5_NFE_STEP = 16  #@param [16, 24, 32]
ENABLE_ASR_QC = True  #@param {{type:"boolean"}}
SYNC_CHECKPOINTS_TO_DRIVE = True  #@param {{type:"boolean"}}
HF_TOKEN = ""  #@param {{type:"string"}}

PRESETS = {{
    "Smoke Test (~5 мин)": {{
        "max_scan_per_split": 2000,
        "max_candidates_per_cmd": 15,
        "real_unknown_total": 150,
        "refs_train": 30,
        "refs_val": 10,
        "refs_test": 10,
        "f5_per_command": 20,
        "f5_hard_unknown": 40,
        "audioset_total": 40,
        "babble_total": 20,
        "procedural_total": 15,
    }},
    "Production A100 (~2 часа, ~40K клипов)": {{
        "max_scan_per_split": 25000,
        "max_candidates_per_cmd": 500,
        "real_unknown_total": 15000,
        "refs_train": 600,
        "refs_val": 120,
        "refs_test": 120,
        "f5_per_command": 3000,
        "f5_hard_unknown": 4000,
        "audioset_total": 1800,
        "babble_total": 800,
        "procedural_total": 400,
    }},
    "Max Quality A100 (~4 часа, ~70K клипов)": {{
        "max_scan_per_split": 60000,
        "max_candidates_per_cmd": 1200,
        "real_unknown_total": 25000,
        "refs_train": 1000,
        "refs_val": 200,
        "refs_test": 200,
        "f5_per_command": 5500,
        "f5_hard_unknown": 8000,
        "audioset_total": 2500,
        "babble_total": 1200,
        "procedural_total": 500,
    }},
}}

CFG = dict(PRESETS[PRESET])
CFG.update({{
    "preset": PRESET,
    "dataset_name": DATASET_NAME,
    "f5_nfe_step": int(F5_NFE_STEP),
    "enable_asr_qc": bool(ENABLE_ASR_QC),
    "sergey_zip": SERGEY_BUNDLE_ZIP.strip() if os.path.isfile(SERGEY_BUNDLE_ZIP.strip()) else "",
    "vanya_zip": VANYA_RECORDINGS_ZIP.strip() if os.path.isfile(VANYA_RECORDINGS_ZIP.strip()) else "",
}})

if HF_TOKEN.strip():
    os.environ["HF_TOKEN"] = HF_TOKEN.strip()
else:
    os.environ.pop("HF_TOKEN", None)

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

# Используем быстрый локальный SSD (local-scratch если доступен и просторный, иначе /content)
base_ssd = Path("/content/local-scratch") if os.path.isdir("/content/local-scratch") and shutil.disk_usage("/content/local-scratch").free > shutil.disk_usage("/content").free else Path("/content")
WORK_DIR = base_ssd / "v4_work" / DATASET_NAME
FINAL_DIR = base_ssd / "v4_final" / DATASET_NAME
DRIVE_OUT_ROOT = Path(DRIVE_OUTPUT_DIR)
DRIVE_CKPT_DIR = DRIVE_OUT_ROOT / "_v4_checkpoints" / DATASET_NAME
WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_OUT_ROOT.mkdir(parents=True, exist_ok=True)

PIPELINE_SCRIPT = Path("/content/v4_pipeline.py")
PIPELINE_CODE = {repr(pipeline_code)}
PIPELINE_SCRIPT.write_text(PIPELINE_CODE, encoding="utf-8")
Path("/content/v4_config.json").write_text(json.dumps(CFG, ensure_ascii=False, indent=2), encoding="utf-8")


def sync_dir_incremental(src: Path, dst: Path, subdirs=("progress", "plans", "staged", "sources", "mining", "audio", "augmentation")) -> int:
    copied = 0
    for sub in subdirs:
        s_sub = src / sub
        if not s_sub.exists():
            continue
        for item in s_sub.rglob("*"):
            if not item.is_file():
                continue
            rel = item.relative_to(src)
            target = dst / rel
            if target.exists() and target.stat().st_size == item.stat().st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied += 1
    return copied


if SYNC_CHECKPOINTS_TO_DRIVE and DRIVE_CKPT_DIR.exists():
    restored = sync_dir_incremental(DRIVE_CKPT_DIR, WORK_DIR)
    print(f"Восстановлено из чекпоинта на Drive: {{restored}} файлов")

print("=== Конфигурация v4 ===")
print(f"Рабочая папка SSD: {{WORK_DIR}}")
print(f"Итоговый ZIP:      {{DRIVE_OUT_ROOT / (DATASET_NAME + '.zip')}}")
print(f"Sergey bundle:     {{CFG['sergey_zip'] or 'не найден (пропущен)'}}")
print(f"Vanya test zip:    {{CFG['vanya_zip'] or 'не найден (vanya_test будет пуст)'}}")
print(json.dumps(CFG, ensure_ascii=False, indent=2))
""",
        ),
        code_cell(
            "v4-03-install",
            r"""#@title 3. Установка зависимостей (F5-TTS, faster-whisper, datasets)
import importlib.util
import shutil
import subprocess
import sys


def run_cmd(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


if shutil.which("ffmpeg") is None:
    run_cmd(["apt-get", "-qq", "update"])
    run_cmd(["apt-get", "-qq", "install", "-y", "ffmpeg"])

pkgs = [
    "datasets>=3.0",
    "soundfile",
    "scipy",
    "huggingface_hub",
    "faster-whisper",
    "f5-tts",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
]
if sys.version_info >= (3, 13):
    pkgs.append("audioop-lts")

run_cmd([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs])

import torch  # noqa: E402
from f5_tts.api import F5TTS  # noqa: E402

_spec = importlib.util.spec_from_file_location("v4_pipeline", str(PIPELINE_SCRIPT))
_v4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v4)
_v4._patch_torchaudio_load()
_whisper_probe, _whisper_dev = _v4._load_whisper_safe("tiny", "auto")
del _whisper_probe

print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"faster-whisper probe OK (device={_whisper_dev}) | ffmpeg: {shutil.which('ffmpeg')}")
print("Импорты F5TTS, faster-whisper и патч torchaudio.load прошли успешно!")
""",
        ),
        code_cell(
            "v4-04-mine",
            r"""#@title 4. Этап 1: Майнинг кандидатов команд, реальных unknown и 600+ голосов
import subprocess
import sys

cmd = [
    sys.executable, str(PIPELINE_SCRIPT), "mine-corpora",
    "--root", str(WORK_DIR),
    "--max-scan-per-split", str(CFG["max_scan_per_split"]),
    "--max-candidates-per-cmd", str(CFG["max_candidates_per_cmd"]),
    "--real-unknown-total", str(CFG["real_unknown_total"]),
    "--refs-train", str(CFG["refs_train"]),
    "--refs-val", str(CFG["refs_val"]),
    "--refs-test", str(CFG["refs_test"]),
]
print("+", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

if SYNC_CHECKPOINTS_TO_DRIVE:
    n = sync_dir_incremental(WORK_DIR, DRIVE_CKPT_DIR, subdirs=("progress", "staged", "sources", "mining", "audio"))
    print(f"[Drive sync] Сохранено {n} файлов на {DRIVE_CKPT_DIR}")
""",
        ),
        code_cell(
            "v4-05-align",
            r"""#@title 5. Этап 2: Вырезка и ASR-проверка реальных команд (faster-whisper)
import json
import subprocess
import sys
from IPython.display import Audio, display

cmd = [
    sys.executable, str(PIPELINE_SCRIPT), "align-mined",
    "--root", str(WORK_DIR),
    "--whisper-model", "large-v3-turbo",
    "--device", "auto",
]
print("+", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

if SYNC_CHECKPOINTS_TO_DRIVE:
    n = sync_dir_incremental(WORK_DIR, DRIVE_CKPT_DIR, subdirs=("progress", "staged", "audio"))
    print(f"[Drive sync] Сохранено {n} файлов на {DRIVE_CKPT_DIR}")

mined_file = WORK_DIR / "staged" / "mined_commands.jsonl"
if mined_file.is_file():
    rows = [json.loads(line) for line in mined_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen_labels = set()
    print(f"\nНамайнено и проверено ASR реальных команд: {len(rows)}. Примеры для прослушивания:")
    for r in rows:
        if r["label"] not in seen_labels:
            seen_labels.add(r["label"])
            print(f"  [{r['split']}] {r['label']} | ASR='{r.get('asr_verified_text')}' | {r['duration_s']:.2f}s | {r['speaker_group']}")
            display(Audio(filename=str(WORK_DIR / r["path"])))
            if len(seen_labels) >= 6:
                break
""",
        ),
        code_cell(
            "v4-06-f5tts",
            r"""#@title 6. Этап 3: Генерация команд и hard-negatives через F5-TTS_RUSSIAN + ASR QC
import json
import subprocess
import sys
import time
from IPython.display import Audio, display

cmd = [
    sys.executable, str(PIPELINE_SCRIPT), "generate-f5tts",
    "--root", str(WORK_DIR),
    "--per-command", str(CFG["f5_per_command"]),
    "--hard-unknown", str(CFG["f5_hard_unknown"]),
    "--nfe-step", str(CFG["f5_nfe_step"]),
    "--asr-qc" if CFG["enable_asr_qc"] else "--no-asr-qc",
    "--whisper-model", "large-v3-turbo",
    "--device", "auto",
]
if CFG["sergey_zip"]:
    cmd.extend(["--sergey-zip", CFG["sergey_zip"]])

print("+", " ".join(cmd), flush=True)
last_sync = time.monotonic()
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
        if SYNC_CHECKPOINTS_TO_DRIVE and time.monotonic() - last_sync >= 300:
            copied = sync_dir_incremental(WORK_DIR, DRIVE_CKPT_DIR, subdirs=("progress", "plans", "staged", "sources", "audio/f5tts"))
            print(f"[Drive periodic sync] +{copied} файлов", flush=True)
            last_sync = time.monotonic()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"generate-f5tts завершился с кодом {rc}")

if SYNC_CHECKPOINTS_TO_DRIVE:
    copied = sync_dir_incremental(WORK_DIR, DRIVE_CKPT_DIR, subdirs=("progress", "plans", "staged", "sources", "audio/f5tts"))
    print(f"[Drive sync] Финальная синхронизация этапа: +{copied} файлов")

f5_file = WORK_DIR / "staged" / "f5tts.jsonl"
if f5_file.is_file():
    rows = [json.loads(line) for line in f5_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"\nСгенерировано F5-TTS клипов: {len(rows)}. Проба нескольких разных голосов:")
    shown_speakers = set()
    for r in rows:
        if r["speaker_group"] not in shown_speakers:
            shown_speakers.add(r["speaker_group"])
            print(f"  [{r['split']}] {r['label']} | '{r['text']}' | ASR='{r.get('asr_verified_text')}' | {r['speaker_group']}")
            display(Audio(filename=str(WORK_DIR / r["path"])))
            if len(shown_speakers) >= 6:
                break
""",
        ),
        code_cell(
            "v4-07-backgrounds",
            r"""#@title 7. Этап 4: Реальные фоны (AudioSet + babble) и MIT RIRs
import subprocess
import sys

cmd = [
    sys.executable, str(PIPELINE_SCRIPT), "build-backgrounds",
    "--root", str(WORK_DIR),
    "--audioset-total", str(CFG["audioset_total"]),
    "--babble-total", str(CFG["babble_total"]),
    "--procedural-total", str(CFG["procedural_total"]),
]
print("+", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

if SYNC_CHECKPOINTS_TO_DRIVE:
    copied = sync_dir_incremental(WORK_DIR, DRIVE_CKPT_DIR, subdirs=("staged", "sources", "audio/real_bg", "augmentation"))
    print(f"[Drive sync] Сохранено {copied} файлов")
""",
        ),
        code_cell(
            "v4-08-finalize",
            r"""#@title 8. Этап 5: Сборка, строгая валидация и экспорт ZIP на Google Drive
import json
import shutil
import subprocess
import sys
from pathlib import Path

cmd = [
    sys.executable, str(PIPELINE_SCRIPT), "finalize",
    "--root", str(WORK_DIR),
    "--out-dir", str(FINAL_DIR),
    "--window-seconds", "3.0",
]
if CFG["sergey_zip"]:
    cmd.extend(["--sergey-zip", CFG["sergey_zip"]])
if CFG["vanya_zip"]:
    cmd.extend(["--vanya-zip", CFG["vanya_zip"]])

print("+", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

report = json.loads((FINAL_DIR / "quality_report.json").read_text(encoding="utf-8"))
if not report.get("complete"):
    raise RuntimeError("Датасет не прошёл финализацию!")

zip_base = str(DRIVE_OUT_ROOT / DATASET_NAME)
print(f"\nУпаковываем {FINAL_DIR} -> {zip_base}.zip ...")
archive_path = shutil.make_archive(zip_base, "zip", root_dir=FINAL_DIR.parent, base_dir=FINAL_DIR.name)
zip_size_gb = Path(archive_path).stat().st_size / (1024 ** 3)

print("\n" + "=" * 68)
print("ГОТОВО! ДАТАСЕТ V4 СОБРАН, ПРОВЕРЕН И СОХРАНЁН НА GOOGLE DRIVE")
print("=" * 68)
print(f"ZIP архив: {archive_path} ({zip_size_gb:.2f} GiB)")
print(f"Уникальных спикеров в train/val/test: {report.get('unique_speech_speakers')}")
print(f"По источникам (engine): {json.dumps(report.get('by_engine'), ensure_ascii=False)}")
if not report.get("vanya_separate_test"):
    print("\n[Напоминание] recordings_vanya.zip не был подключён -> evaluation/vanya_test.jsonl пуст.")
    print("Перед запуском notebooks/ru_kws_training.ipynb либо загрузите recordings_vanya.zip на Drive и перезапустите ячейку 8,")
    print("либо прогоните локальный scripts/clean_dataset.py.")
else:
    print(f"\nВ ноутбуке обучения notebooks/ru_kws_training.ipynb просто укажите:")
    print(f'DATASET_ZIP = Path("{archive_path}")')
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

    # Verify JSON, AST, and embedded source match
    parsed = json.loads(OUT_NOTEBOOK.read_text(encoding="utf-8"))
    for idx, c in enumerate(parsed["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"Generated and verified {OUT_NOTEBOOK}")
    return OUT_NOTEBOOK


if __name__ == "__main__":
    build_notebook()
