"""Resumable v4 Russian KWS data mining, F5-TTS synthesis, and dataset finalization pipeline.

Produces datasets 100% compatible with `ru_kws.data.validate`, `ru_kws.train`,
`configs/augmented.yaml`, and `notebooks/ru_kws_training.ipynb`.
"""
import argparse
import collections
from contextlib import ExitStack
import ctypes
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import site
import stat
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SPLITS = ("train", "val", "test")
HF_SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}

COMMANDS = {
    "next": "Дальше",
    "back": "Назад",
    "repeat": "Повторить",
    "start_timer": "Запустить таймер",
    "stop_timer": "Остановить таймер",
    "time_left": "Сколько осталось",
}

STRESSED_COMMANDS = {
    "next": ["Д+альше.", "Д+альше!"],
    "back": ["Наз+ад.", "Наз+ад!"],
    "repeat": ["Повтор+ить.", "Повтор+ить!"],
    "start_timer": ["Запуст+ить т+аймер.", "Запуст+ить т+аймер!"],
    "stop_timer": ["Останов+ить т+аймер.", "Останов+ить т+аймер!"],
    "time_left": ["Ск+олько ост+алось?", "Ск+олько ост+алось."],
}

LABELS = {name: idx for idx, name in enumerate([*COMMANDS.keys(), "unknown", "background"])}

DEFAULT_CORPORA = [
    ("sova_rudevices", "bond005/sova_rudevices"),
    ("golos_crowd", "bond005/sberdevices_golos_10h_crowd"),
    ("golos_farfield", "bond005/sberdevices_golos_100h_farfield"),
    ("rulibrispeech", "bond005/rulibrispeech"),
]

SILERO_VOICES = {"train": ["aidar", "baya", "eugene"], "val": ["kseniya"], "test": ["xenia"]}

HARD_NEGATIVE_STRESSED_PHRASES = [
    "Т+аймер.", "Запуст+ить.", "Останов+ить.", "Ск+олько.", "Ост+алось.",
    "Д+альний.", "Д+альняя.", "Зад+ание.", "Нагр+ада.", "Повтор+ение.", "Повт+орный.",
    "З+апуск.", "Остан+овка.", "Ост+аток.", "Вчер+а.", "З+автра.", "Сл+ева.", "Спр+ава.",
    "Вперед+и.", "Нал+ево.", "Напр+аво.", "Высок+о.", "Н+изко.", "Бл+изко.",
    "Запуст+ить м+узыку.", "Запуст+ить прогр+амму.", "Запуст+ить дв+игатель.",
    "Запуст+ить прилож+ение.", "Останов+ить з+апись.", "Останов+ить м+узыку.",
    "Останов+ить маш+ину.", "Останов+ить загр+узку.", "Ск+олько вр+емени?",
    "Ск+олько ст+оит?", "Ск+олько мин+ут?", "Ск+олько челов+ек?", "Ск+олько шаг+ов?",
    "Т+аймер слом+ался.", "Т+аймер на стол+е.", "Т+аймер +очень т+ихий.",
    "+Это н+овый т+аймер.", "Гд+е леж+ит т+аймер?", "Батар+ейка с+ела.",
    "Ост+алось немн+ого.", "Ост+алось молок+о.", "Ост+алось тр+и +яблока.",
    "Начал+ась м+узыка.", "Зак+ончилась з+апись.", "Повтор+ение матери+ала.",
    "Н+овый з+апуск.", "Д+олгая остан+овка.", "Д+альняя дор+ога.", "З+адняя дв+ерь.",
    "Н+ужно куп+ить т+аймер.", "Зд+есь н+ет т+аймера.", "Пров+ерь батар+ейку.",
    "Закр+ой окн+о.", "Откр+ой дв+ерь.", "Включ+и св+ет.", "В+ыключи л+ампу.",
    "Повтор+и эт+о сн+ова.", "Запуст+и т+аймер пож+алуйста.", "Останов+и сч+ётчик.",
    "Ск+олько ещ+ё жд+ать?", "З+адним х+одом.", "Дальн+ейший ш+аг.",
]


def normalize_ru_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.lower().replace("ё", "е").replace("+", "").replace("\u0301", "").replace("\u0300", "")
    cleaned = re.sub(r"[^a-zа-я0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_COMMAND_PATTERNS = {
    label: re.compile(
        r"(?<!\w)" + re.escape(normalize_ru_text(phrase)) + r"(?!\w)"
    )
    for label, phrase in COMMANDS.items()
}

_CONFUSABLE_STEM_PATTERN = re.compile(
    r"\b("
    r"таймер\w*|запуст\w*|запуск\w*|останов\w*|сколько|остал\w*|остат\w*|"
    r"дальн\w*|далек\w*|повтор\w*|наград\w*|задан\w*|налево|направо|"
    r"вперед\w*|задн\w*|назадн\w*"
    r")\b"
)


def find_exact_command_matches(text: str) -> list[str]:
    norm = normalize_ru_text(text)
    if not norm:
        return []
    return [label for label, pat in _COMMAND_PATTERNS.items() if pat.search(norm)]


def is_hard_negative_text(text: str) -> bool:
    norm = normalize_ru_text(text)
    if not norm or find_exact_command_matches(norm):
        return False
    return bool(_CONFUSABLE_STEM_PATTERN.search(norm))


for _phrase in HARD_NEGATIVE_STRESSED_PHRASES:
    assert not find_exact_command_matches(_phrase), (
        f"Hard negative overlaps exact command: {_phrase}"
    )


def stable_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pcm16_sha256(y: np.ndarray) -> str:
    pcm = np.rint(np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return hashlib.sha256(pcm).hexdigest()


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def save_wav16(path: Path, y: np.ndarray, sr: int = 16000) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, np.asarray(y, dtype=np.float32), sr, subtype="PCM_16")
    tmp.replace(path)
    return file_sha256(path)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def decode_audio_bytes(raw_bytes: bytes | None = None, fallback_path: Path | str | None = None, target_sr: int = 16000) -> np.ndarray:
    """Decode audio bytes or path to mono float32 at target_sr, with ffmpeg fallback."""
    audio = None
    sr = None
    try:
        src = io.BytesIO(raw_bytes) if raw_bytes is not None else str(fallback_path)
        audio, sr = sf.read(src, dtype="float32", always_2d=True)
    except Exception:
        cmd = ["ffmpeg", "-v", "error"]
        if raw_bytes is not None:
            cmd.extend(["-i", "pipe:0"])
        elif fallback_path is not None:
            cmd.extend(["-i", str(fallback_path)])
        else:
            raise ValueError("No audio bytes or path provided")
        cmd.extend(["-f", "wav", "-ac", "1", "-ar", str(target_sr), "pipe:1"])
        res = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=True)
        audio, sr = sf.read(io.BytesIO(res.stdout), dtype="float32", always_2d=True)

    if audio is None or not audio.size or sr <= 0 or not np.isfinite(audio).all():
        raise ValueError("empty_or_nonfinite_audio")
    mono = audio.mean(axis=1).astype("float32")
    if sr != target_sr:
        factor = math.gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, int(target_sr) // factor, int(sr) // factor).astype("float32")
    return mono


def clean_speech_audio(
    y: np.ndarray,
    min_s: float = 0.35,
    max_s: float = 2.60,
    margin_ms: float = 150.0,
    sr: int = 16000,
) -> tuple[np.ndarray, dict]:
    """Trim leading/trailing silence with margin, validate duration, and peak-limit."""
    y = np.asarray(y, dtype="float32")
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("empty_or_nonfinite_audio")
    original_seconds = len(y) / sr
    frame, hop = 320, 160
    padded = np.pad(y, (0, max(0, frame - len(y))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
    rms = np.sqrt(np.mean(frames.astype("float64") ** 2, axis=1))
    threshold = max(float(rms.max()) * 10 ** (-35.0 / 20.0), 10 ** (-55.0 / 20.0))
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        raise ValueError("no_speech_activity")
    margin = round(margin_ms * sr / 1000.0)
    start = max(0, int(active[0]) * hop - margin)
    end = min(len(y), int(active[-1]) * hop + frame + margin)
    seconds = (end - start) / sr
    if not (min_s <= seconds <= max_s):
        raise ValueError(f"speech_duration_outside_limits:{seconds:.4f}")
    segment = y[start:end]
    peak = float(np.max(np.abs(segment)))
    gain = min(1.0, 0.98 / max(peak, 1e-12))
    out = (segment * gain).astype("float32")
    meta = {
        "original_duration_s": float(original_seconds),
        "trimmed_left_s": float(start / sr),
        "trimmed_right_s": float((len(y) - end) / sr),
        "sample_rate": int(sr),
        "duration_s": float(len(out) / sr),
        "peak_limiter_gain": float(gain),
    }
    return out, meta


def extract_active_crop(y: np.ndarray, crop_s: float = 2.20, sr: int = 16000, rng: random.Random | None = None) -> np.ndarray:
    """Extract an active speech crop of crop_s seconds from a longer utterance."""
    target_n = round(crop_s * sr)
    if len(y) <= target_n:
        return y
    frame, hop = 320, 160
    frames = np.lib.stride_tricks.sliding_window_view(y, frame)[::hop]
    rms = np.sqrt(np.mean(frames.astype("float64") ** 2, axis=1))
    active = np.flatnonzero(rms > max(float(rms.max()) * 0.15, 1e-4))
    if len(active):
        lo_sample = int(active[0]) * hop
        hi_sample = min(len(y), int(active[-1]) * hop + frame)
        if hi_sample - lo_sample > target_n:
            max_start = hi_sample - target_n
            start = rng.randint(lo_sample, max_start) if rng else (lo_sample + max_start) // 2
        else:
            center = (lo_sample + hi_sample) // 2
            start = max(0, min(len(y) - target_n, center - target_n // 2))
    else:
        start = rng.randint(0, len(y) - target_n) if rng else (len(y) - target_n) // 2
    return y[start:start + target_n]


def prepare_background_clip(
    y: np.ndarray,
    target_s: float = 2.8,
    min_s: float = 1.5,
    rng: random.Random | None = None,
    sr: int = 16000,
) -> np.ndarray:
    """Validate and crop/loop background audio to target_s."""
    y = np.asarray(y, dtype="float32")
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("empty_or_nonfinite_bg")
    if float(np.sqrt(np.mean(y.astype("float64") ** 2))) < 1e-6:
        raise ValueError("silent_bg")
    if len(y) / sr < min_s:
        raise ValueError("bg_too_short")
    target_n = round(target_s * sr)
    if len(y) > target_n:
        start = rng.randint(0, len(y) - target_n) if rng else (len(y) - target_n) // 2
        clip = y[start:start + target_n]
    elif len(y) < target_n:
        reps = math.ceil(target_n / len(y))
        clip = np.tile(y, reps)[:target_n]
    else:
        clip = y
    peak = float(np.max(np.abs(clip)))
    if peak > 0.95:
        clip = clip * (0.95 / peak)
    return clip.astype("float32")


def find_command_word_spans(words, target_label: str) -> list[tuple[float, float]]:
    """Find (start_s, end_s) word spans matching target_label in word timestamps."""
    target_words = normalize_ru_text(COMMANDS[target_label]).split()
    if not target_words:
        return []
    tokens = []
    for item in words:
        raw_w = item["word"] if isinstance(item, dict) else getattr(item, "word", "")
        s_val = item["start"] if isinstance(item, dict) else getattr(item, "start", None)
        e_val = item["end"] if isinstance(item, dict) else getattr(item, "end", None)
        if s_val is None or e_val is None:
            continue
        norm_w = normalize_ru_text(raw_w)
        if not norm_w:
            continue
        for sub_w in norm_w.split():
            tokens.append((sub_w, float(s_val), float(e_val)))

    spans = []
    k = len(target_words)
    for i in range(0, len(tokens) - k + 1):
        window = tokens[i:i + k]
        if [t[0] for t in window] == target_words:
            start_s = window[0][1]
            end_s = window[-1][2]
            if end_s > start_s:
                spans.append((start_s, end_s))
    return spans


def _extract_hf_audio(item: dict) -> np.ndarray:
    audio_field = item["audio"]
    if isinstance(audio_field, dict):
        raw_bytes = audio_field.get("bytes")
        path = audio_field.get("path")
        if raw_bytes is not None:
            return decode_audio_bytes(raw_bytes=raw_bytes)
        if path:
            return decode_audio_bytes(fallback_path=path)
    raise ValueError("Unsupported HF audio item format")


def _patch_torchaudio_load() -> None:
    """Bypass torchcodec in torchaudio>=2.9 by routing torchaudio.load through soundfile/ffmpeg."""
    import torch
    import torchaudio

    if getattr(torchaudio.load, "_ru_kws_patched", False):
        return

    def _safe_torchaudio_load(
        uri,
        frame_offset: int = 0,
        num_frames: int = -1,
        normalize: bool = True,
        channels_first: bool = True,
        format=None,
        buffer_size: int = 4096,
        backend=None,
    ):
        try:
            data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        except Exception:
            cmd = ["ffmpeg", "-v", "error", "-i", str(uri), "-f", "wav", "pipe:1"]
            res = subprocess.run(cmd, capture_output=True, check=True)
            data, sr = sf.read(io.BytesIO(res.stdout), dtype="float32", always_2d=True)
        if frame_offset:
            data = data[int(frame_offset):]
        if num_frames is not None and int(num_frames) >= 0:
            data = data[:int(num_frames)]
        arr = data.T if channels_first else data
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), int(sr)

    _safe_torchaudio_load._ru_kws_patched = True
    torchaudio.load = _safe_torchaudio_load


def _preload_nvidia_libs() -> None:
    """Ensure pip-installed cuBLAS/cuDNN shared libraries are visible to ctranslate2."""
    lib_dirs = []
    for sp_root in site.getsitepackages():
        for pkg in ("cublas", "cudnn"):
            cand = Path(sp_root) / "nvidia" / pkg / "lib"
            if cand.is_dir():
                lib_dirs.append(str(cand))
    if not lib_dirs:
        return
    cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
    new_dirs = [d for d in lib_dirs if d not in cur_ld.split(":")]
    if new_dirs:
        os.environ["LD_LIBRARY_PATH"] = ":".join(new_dirs + ([cur_ld] if cur_ld else []))
    for d in lib_dirs:
        for so_path in sorted(glob.glob(str(Path(d) / "lib*.so*"))):
            if "cublas" in so_path or "cudnn" in so_path:
                try:
                    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _load_whisper_safe(model_name: str, device: str = "auto"):
    """Load faster-whisper with a live probe and automatic CPU int8 fallback on CUDA/cuDNN errors."""
    import torch
    from faster_whisper import WhisperModel

    _preload_nvidia_libs()
    use_cuda = torch.cuda.is_available() and device != "cpu"
    probe_audio = np.zeros(8000, dtype="float32")

    if use_cuda:
        try:
            model = WhisperModel(model_name, device="cuda", compute_type="float16")
            segs, _ = model.transcribe(probe_audio, language="ru", vad_filter=False, beam_size=1)
            list(segs)
            return model, "cuda"
        except Exception as exc:
            print(f"[whisper] CUDA-инициализация не удалась ({exc}); переключаемся на CPU (int8)...", flush=True)

    threads = min(8, os.cpu_count() or 4)
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    segs, _ = model.transcribe(probe_audio, language="ru", vad_filter=False, beam_size=1)
    list(segs)
    return model, "cpu"


def cmd_mine_corpora(args) -> None:
    """Stream public Russian corpora for command candidates, real unknowns, and F5-TTS voice refs."""
    from datasets import Audio, load_dataset

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "progress" / "mine_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    done_pairs = set(state.get("done_pairs", []))

    cand_path = root / "mining" / "candidates.jsonl"
    unk_path = root / "staged" / "real_unknown.jsonl"
    ref_path = root / "sources" / "f5_references.jsonl"

    existing_unk = read_jsonl(unk_path)
    existing_refs = read_jsonl(ref_path)
    existing_cands = read_jsonl(cand_path)

    unk_counts = collections.Counter((r["split"], r["negative_kind"]) for r in existing_unk)
    unk_corpus_counts = collections.Counter(
        (r["split"], r["negative_kind"], r.get("corpus")) for r in existing_unk
    )
    ref_counts = collections.Counter((r["split"], r.get("corpus")) for r in existing_refs)
    cand_counts = collections.Counter(
        (r["split"], lbl) for r in existing_cands for lbl in r.get("matched_labels", [])
    )

    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    hard_target = {s: max(1, round(args.real_unknown_total * 0.5 * ratios[s])) for s in SPLITS}
    ord_target = {s: max(1, round(args.real_unknown_total * 0.5 * ratios[s])) for s in SPLITS}
    per_corpus_hard_cap = {
        s: max(1, math.ceil(hard_target[s] / len(DEFAULT_CORPORA)) + max(10, math.ceil(hard_target[s] * 0.25)))
        for s in SPLITS
    }
    per_corpus_ord_cap = {
        s: max(1, math.ceil(ord_target[s] / len(DEFAULT_CORPORA)) + 5) for s in SPLITS
    }
    ref_target = {
        "train": max(len(DEFAULT_CORPORA), args.refs_train),
        "val": max(len(DEFAULT_CORPORA), args.refs_val),
        "test": max(len(DEFAULT_CORPORA), args.refs_test),
    }

    rng = random.Random(args.seed)
    token = os.environ.get("HF_TOKEN") or None

    for corpus_short, hf_id in DEFAULT_CORPORA:
        per_corpus_ref_cap = {
            s: max(1, math.ceil(ref_target[s] / len(DEFAULT_CORPORA)) + 15) for s in SPLITS
        }
        for hf_split, our_split in HF_SPLIT_MAP.items():
            pair_key = f"{corpus_short}:{hf_split}"
            if pair_key in done_pairs:
                print(f"[mine] Пропускаем завершённый {pair_key}", flush=True)
                continue

            print(f"[mine] Стримим {hf_id} (split={hf_split} -> {our_split})...", flush=True)
            ds = load_dataset(hf_id, split=hf_split, streaming=True, token=token)
            ds = ds.cast_column("audio", Audio(decode=False))
            ds = ds.shuffle(seed=args.seed, buffer_size=2000)

            scanned = 0
            added_cands = 0
            added_unks = 0
            added_refs = 0
            t0 = time.perf_counter()

            for idx, item in enumerate(ds):
                if scanned >= args.max_scan_per_split:
                    break
                scanned += 1
                text = (item.get("transcription") or item.get("text") or "").strip()
                if not text:
                    continue

                matches = find_exact_command_matches(text)
                need_cand = any(
                    cand_counts[(our_split, lbl)] < args.max_candidates_per_cmd for lbl in matches
                )

                is_hard = is_hard_negative_text(text)
                need_hard = (
                    is_hard
                    and unk_counts[(our_split, "mined_hard")] < hard_target[our_split]
                    and unk_corpus_counts[(our_split, "mined_hard", corpus_short)] < per_corpus_hard_cap[our_split]
                )
                need_ord = (
                    (not matches)
                    and (not is_hard)
                    and unk_counts[(our_split, "mined_ordinary")] < ord_target[our_split]
                    and unk_corpus_counts[(our_split, "mined_ordinary", corpus_short)] < per_corpus_ord_cap[our_split]
                    and (scanned % 3 == 0)
                )
                need_ref = (
                    ref_counts[(our_split, corpus_short)] < per_corpus_ref_cap[our_split]
                    and len(text) >= 20
                    and len(text) <= 220
                    and not re.search(r"[<>\[\]{}*_]|(noise|music|silence)", text.lower())
                )

                if not (need_cand or need_hard or need_ord or need_ref):
                    continue

                try:
                    y = _extract_hf_audio(item)
                except Exception:
                    continue

                dur_s = len(y) / 16000.0
                if dur_s < 0.35 or dur_s > 15.0:
                    continue

                speaker_group = f"corpus:{corpus_short}:{our_split}:{idx}"
                parent_id = f"{corpus_short}_{our_split}_{idx}"

                # 1. Сохранить кандидата для align-mined
                if need_cand and dur_s <= 12.0:
                    raw_id = f"cand_{corpus_short}_{our_split}_{idx}_{stable_hash([parent_id, text])[:10]}"
                    wav_rel = f"mining/raw_wavs/{our_split}/{raw_id}.wav"
                    save_wav16(root / wav_rel, y)
                    cand_row = {
                        "id": raw_id,
                        "path": wav_rel,
                        "split": our_split,
                        "corpus": corpus_short,
                        "parent_id": parent_id,
                        "speaker_group": speaker_group,
                        "source_group": f"corpus_{corpus_short}_{our_split}",
                        "text": text,
                        "matched_labels": matches,
                        "duration_s": dur_s,
                    }
                    append_jsonl(cand_path, cand_row)
                    for lbl in matches:
                        cand_counts[(our_split, lbl)] += 1
                    added_cands += 1

                # 2. Сохранить референс для F5-TTS (чистый 3.5-9.0с кусок)
                if need_ref and 3.5 <= dur_s <= 9.0:
                    rms_val = float(np.sqrt(np.mean(y.astype("float64") ** 2)))
                    rms_db = 20.0 * math.log10(max(rms_val, 1e-12))
                    peak_val = float(np.max(np.abs(y)))
                    if rms_db > -32.0 and peak_val < 0.995:
                        ref_id = f"f5ref_{corpus_short}_{our_split}_{idx}"
                        ref_rel = f"sources/f5_refs/{our_split}/{ref_id}.wav"
                        save_wav16(root / ref_rel, y)
                        ref_row = {
                            "id": ref_id,
                            "path": ref_rel,
                            "split": our_split,
                            "corpus": corpus_short,
                            "speaker_group": speaker_group,
                            "parent_id": parent_id,
                            "ref_text": text,
                            "duration_s": dur_s,
                            "rms_db": round(rms_db, 2),
                        }
                        append_jsonl(ref_path, ref_row)
                        ref_counts[(our_split, corpus_short)] += 1
                        added_refs += 1

                # 3. Сохранить реальный unknown (mined_hard или mined_ordinary)
                if (need_hard or need_ord) and not matches and 0.40 <= dur_s <= 7.0:
                    kind = "mined_hard" if need_hard else "mined_ordinary"
                    try:
                        y_work = extract_active_crop(y, crop_s=2.20, sr=16000, rng=rng) if dur_s > 2.55 else y
                        y_clean, clean_meta = clean_speech_audio(y_work, min_s=0.35, max_s=2.60, margin_ms=150)
                        unk_id = f"unk_{corpus_short}_{our_split}_{idx}_{stable_hash([parent_id, kind])[:8]}"
                        unk_rel = f"audio/real_unknown/{our_split}/{unk_id}.wav"
                        sha = save_wav16(root / unk_rel, y_clean)
                        unk_row = {
                            "id": unk_id,
                            "path": unk_rel,
                            "label": "unknown",
                            "split": our_split,
                            "engine": "real_corpus",
                            "sample_kind": kind,
                            "negative_kind": kind,
                            "corpus": corpus_short,
                            "speaker_group": speaker_group,
                            "parent_id": parent_id,
                            "source_group": f"corpus_{corpus_short}_{our_split}",
                            "text": text,
                            "sha256": sha,
                            **clean_meta,
                        }
                        append_jsonl(unk_path, unk_row)
                        unk_counts[(our_split, kind)] += 1
                        unk_corpus_counts[(our_split, kind, corpus_short)] += 1
                        added_unks += 1
                    except ValueError:
                        pass

                if scanned % 2000 == 0:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [{pair_key}] scanned={scanned}, cands=+{added_cands}, "
                        f"unk=+{added_unks}, refs=+{added_refs} ({dt:.1f}s)",
                        flush=True,
                    )

            done_pairs.add(pair_key)
            state["done_pairs"] = sorted(done_pairs)
            save_json(state_path, state)
            print(
                f"[mine] Завершён {pair_key}: scanned={scanned}, cands=+{added_cands}, "
                f"unk=+{added_unks}, refs=+{added_refs}",
                flush=True,
            )

    print("[mine] Итого кандидатов:", dict(cand_counts), flush=True)
    print("[mine] Итого real_unknown:", dict(unk_counts), flush=True)
    print("[mine] Итого f5_references:", dict(ref_counts), flush=True)


def cmd_align_mined(args) -> None:
    """Word-align mined command candidates and verify isolated slices with faster-whisper."""
    root = Path(args.root)
    cand_path = root / "mining" / "candidates.jsonl"
    candidates = read_jsonl(cand_path)
    if not candidates:
        print("[align] Кандидатов нет, пропускаем этап.", flush=True)
        return

    done_path = root / "progress" / "align_done.jsonl"
    done_ids = {r["id"] for r in read_jsonl(done_path)}
    todo = [c for c in candidates if c["id"] not in done_ids]
    print(f"[align] Всего кандидатов={len(candidates)}, уже обработано={len(done_ids)}, осталось={len(todo)}", flush=True)
    if not todo:
        return

    print(f"[align] Загружаем faster-whisper ({args.whisper_model}, {args.device})...", flush=True)
    whisper, actual_dev = _load_whisper_safe(args.whisper_model, args.device)
    print(f"[align] faster-whisper готов (device={actual_dev}).", flush=True)

    out_path = root / "staged" / "mined_commands.jsonl"
    accepted_counts = collections.Counter()
    consecutive_errors = 0
    t0 = time.perf_counter()

    for idx, cand in enumerate(todo, 1):
        wav_path = root / cand["path"]
        try:
            y = decode_audio_bytes(fallback_path=wav_path, target_sr=16000)
            segments, _ = whisper.transcribe(
                y,
                language="ru",
                word_timestamps=True,
                vad_filter=False,
                beam_size=2,
            )
            words = [w for seg in segments for w in (seg.words or [])]
            consecutive_errors = 0
            for label in cand["matched_labels"]:
                spans = find_command_word_spans(words, label)
                for span_i, (s_sec, e_sec) in enumerate(spans):
                    accepted_slice = None
                    for pad_l, pad_r in ((0.18, 0.18), (0.05, 0.07)):
                        lo = max(0, round((s_sec - pad_l) * 16000))
                        hi = min(len(y), round((e_sec + pad_r) * 16000))
                        if hi <= lo:
                            continue
                        try:
                            y_slice, clean_meta = clean_speech_audio(
                                y[lo:hi], min_s=0.35, max_s=2.60, margin_ms=150
                            )
                        except ValueError:
                            continue

                        v_segs, _ = whisper.transcribe(
                            y_slice, language="ru", word_timestamps=False, vad_filter=False, beam_size=2
                        )
                        v_text = " ".join(seg.text for seg in v_segs).strip()
                        if normalize_ru_text(v_text) == normalize_ru_text(COMMANDS[label]):
                            accepted_slice = (y_slice, clean_meta, v_text)
                            break

                    if accepted_slice is None:
                        continue
                    y_slice, clean_meta, v_text = accepted_slice
                    rec_id = f"mcmd_{cand['corpus']}_{cand['split']}_{label}_{stable_hash([cand['id'], span_i, s_sec])[:10]}"
                    rel_wav = f"audio/mined_cmd/{cand['split']}/{rec_id}.wav"
                    sha = save_wav16(root / rel_wav, y_slice)
                    row = {
                        "id": rec_id,
                        "path": rel_wav,
                        "label": label,
                        "split": cand["split"],
                        "engine": "real_mined",
                        "sample_kind": "mined_human",
                        "corpus": cand["corpus"],
                        "speaker_group": cand["speaker_group"],
                        "parent_id": cand["parent_id"],
                        "source_group": cand["source_group"],
                        "text": COMMANDS[label],
                        "asr_verified_text": v_text,
                        "asr_verified": True,
                        "sha256": sha,
                        **clean_meta,
                    }
                    append_jsonl(out_path, row)
                    accepted_counts[(cand["split"], label)] += 1
        except Exception as exc:
            consecutive_errors += 1
            print(f"[align] Ошибка на {cand['id']}: {exc}", flush=True)
            if consecutive_errors >= 10:
                raise RuntimeError(
                    f"Слишком много последовательных ошибок в align-mined ({consecutive_errors}): {exc}"
                ) from exc
        finally:
            append_jsonl(done_path, {"id": cand["id"]})

        if idx % 25 == 0 or idx == len(todo):
            dt = time.perf_counter() - t0
            print(
                f"[align] {idx}/{len(todo)}, принято={sum(accepted_counts.values())}, "
                f"скорость={idx / max(dt, 1e-6):.2f} кл/с",
                flush=True,
            )

    print("[align] Принято реальных команд:", dict(accepted_counts), flush=True)


def _extract_sergey_references(sergey_zip: Path, dest_dir: Path, whisper=None) -> list[dict]:
    """Unpack sergey_training_bundle.zip voice references (strictly for train)."""
    if not sergey_zip or not Path(sergey_zip).is_file():
        return []
    dest_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sergey-refs-")))
        with zipfile.ZipFile(sergey_zip) as zf:
            for m in zf.infolist():
                target = (tmp / m.filename).resolve()
                if not target.is_relative_to(tmp.resolve()) or stat.S_ISLNK(m.external_attr >> 16):
                    raise ValueError(f"Unsafe ZIP entry: {m.filename}")
            zf.extractall(tmp)
        ref_manifests = list(tmp.rglob("references.json"))
        if not ref_manifests:
            return []
        bundle_root = ref_manifests[0].parent
        ref_names = json.loads(ref_manifests[0].read_text(encoding="utf-8-sig"))
        rows = []
        for idx, name in enumerate(ref_names):
            src = (bundle_root / name).resolve()
            if not src.is_relative_to(bundle_root.resolve()) or not src.is_file():
                continue
            dst = dest_dir / f"sergey_ref_{idx}_{src.name}"
            shutil.copy2(src, dst)
            ref_text = ""
            if whisper is not None:
                y = decode_audio_bytes(fallback_path=dst, target_sr=16000)
                segs, _ = whisper.transcribe(y, language="ru", vad_filter=False, beam_size=2)
                ref_text = " ".join(s.text for s in segs).strip()
            rows.append({
                "id": f"f5ref_sergey_{idx}",
                "abs_path": str(dst),
                "split": "train",
                "speaker_group": "human:sergey",
                "ref_text": ref_text,
            })
        return rows


def _build_f5_plan(
    root: Path,
    refs_by_split: dict[str, list[dict]],
    sergey_refs: list[dict],
    per_command: int,
    hard_unknown_total: int,
    sergey_fraction: float,
    seed: int,
) -> list[dict]:
    plan_path = root / "plans" / "f5tts_plan.jsonl"
    if plan_path.is_file():
        existing = read_jsonl(plan_path)
        if existing:
            return existing

    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    rows = []

    def split_counts(n: int) -> dict[str, int]:
        tr = int(round(n * ratios["train"]))
        va = int(round(n * ratios["val"]))
        return {"train": tr, "val": va, "test": max(1, n - tr - va)}

    # 1. Команды
    for label in COMMANDS:
        counts = split_counts(per_command)
        for split, n in counts.items():
            pool = refs_by_split.get(split, [])
            if not pool:
                raise RuntimeError(f"Нет F5-TTS референсов для split={split}. Сначала запустите mine-corpora.")
            for idx in range(n):
                rng = random.Random(int(stable_hash([seed, "cmd", label, split, idx])[:8], 16))
                use_sergey = split == "train" and bool(sergey_refs) and (idx % max(1, round(1.0 / max(sergey_fraction, 1e-6))) == 0)
                ref = sergey_refs[idx % len(sergey_refs)] if use_sergey else pool[idx % len(pool)]
                text = rng.choice(STRESSED_COMMANDS[label])
                item = {
                    "id": f"f5_{label}_{split}_{idx:05d}",
                    "label": label,
                    "split": split,
                    "text": text,
                    "ref_id": ref["id"],
                    "ref_path": ref.get("abs_path") or str(root / ref["path"]),
                    "ref_text": ref["ref_text"],
                    "speaker_group": ref["speaker_group"],
                    "negative_kind": "command",
                    "seed": int(stable_hash([seed, label, split, idx])[:8], 16),
                    "speed": round(rng.uniform(0.88, 1.14), 4),
                    "cfg_strength": round(rng.uniform(1.7, 2.3), 3),
                }
                rows.append(item)

    # 2. Hard negatives через тот же F5-TTS + тот же пул голосов (устраняет вокодер-шорткат!)
    hard_counts = split_counts(hard_unknown_total)
    text_pools = {}
    shuffled = sorted(HARD_NEGATIVE_STRESSED_PHRASES, key=lambda p: stable_hash([seed, "hard", p]))
    s_idx = 0
    for s in SPLITS:
        share = max(3, round(len(shuffled) * ratios[s]))
        text_pools[s] = shuffled[s_idx:s_idx + share] if s != "test" else shuffled[s_idx:]
        s_idx += share

    for split, n in hard_counts.items():
        pool = refs_by_split[split]
        phrases = text_pools[split] or shuffled
        for idx in range(n):
            rng = random.Random(int(stable_hash([seed, "hard_unk", split, idx])[:8], 16))
            use_sergey = split == "train" and bool(sergey_refs) and (idx % 6 == 0)
            ref = sergey_refs[idx % len(sergey_refs)] if use_sergey else pool[idx % len(pool)]
            text = phrases[idx % len(phrases)]
            rows.append({
                "id": f"f5_hardunk_{split}_{idx:05d}",
                "label": "unknown",
                "split": split,
                "text": text,
                "ref_id": ref["id"],
                "ref_path": ref.get("abs_path") or str(root / ref["path"]),
                "ref_text": ref["ref_text"],
                "speaker_group": ref["speaker_group"],
                "negative_kind": "f5_hard",
                "seed": int(stable_hash([seed, "hard", split, idx])[:8], 16),
                "speed": round(rng.uniform(0.90, 1.12), 4),
                "cfg_strength": round(rng.uniform(1.7, 2.3), 3),
            })

    write_jsonl(plan_path, rows)
    return rows


def cmd_generate_f5tts(args) -> None:
    """Generate diverse Russian commands & hard negatives with Misha24-10/F5-TTS_RUSSIAN + Whisper QC."""
    import torch
    _patch_torchaudio_load()
    from f5_tts.api import F5TTS
    from huggingface_hub import hf_hub_download

    root = Path(args.root)
    refs_all = read_jsonl(root / "sources" / "f5_references.jsonl")
    refs_by_split = {s: [r for r in refs_all if r["split"] == s] for s in SPLITS}
    for s in SPLITS:
        if not refs_by_split[s]:
            raise RuntimeError(f"Нет референсов F5-TTS для split={s}. Запустите mine-corpora.")

    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    whisper = None
    if args.asr_qc or args.sergey_zip:
        print(f"[f5tts] Загружаем faster-whisper ({args.whisper_model}, {args.device}) для QC...", flush=True)
        whisper, w_dev = _load_whisper_safe(args.whisper_model, args.device)
        print(f"[f5tts] faster-whisper готов (device={w_dev}).", flush=True)

    sergey_refs = _extract_sergey_references(
        Path(args.sergey_zip) if args.sergey_zip else None,
        root / "sources" / "sergey_refs",
        whisper=whisper,
    )
    if sergey_refs:
        print(f"[f5tts] Подключено {len(sergey_refs)} референсов голоса Sergey (только для train).", flush=True)

    plan_rows = _build_f5_plan(
        root=root,
        refs_by_split=refs_by_split,
        sergey_refs=sergey_refs,
        per_command=args.per_command,
        hard_unknown_total=args.hard_unknown,
        sergey_fraction=args.sergey_fraction,
        seed=args.seed,
    )

    done_path = root / "progress" / "f5tts_done.jsonl"
    done_ids = {r["id"] for r in read_jsonl(done_path) if r.get("status", "ok") == "ok"}
    todo = [r for r in plan_rows if r["id"] not in done_ids]
    print(f"[f5tts] План={len(plan_rows)}, готово={len(done_ids)}, осталось={len(todo)}", flush=True)
    if not todo:
        return

    token = os.environ.get("HF_TOKEN") or None
    print("[f5tts] Загружаем Misha24-10/F5-TTS_RUSSIAN (v2)...", flush=True)
    ckpt_file = hf_hub_download(
        repo_id="Misha24-10/F5-TTS_RUSSIAN",
        filename="F5TTS_v1_Base_v2/model_last_inference.safetensors",
        token=token,
    )
    vocab_file = hf_hub_download(
        repo_id="Misha24-10/F5-TTS_RUSSIAN",
        filename="F5TTS_v1_Base/vocab.txt",
        token=token,
    )
    f5 = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        device=device,
    )

    staged_path = root / "staged" / "f5tts.jsonl"
    err_path = root / "progress" / "f5tts_errors.jsonl"
    t0 = time.perf_counter()
    ok_count = 0
    fail_count = 0

    for i, item in enumerate(todo, 1):
        split_pool = refs_by_split[item["split"]]
        accepted = False
        last_err = None

        for attempt in range(args.max_attempts):
            seed = (item["seed"] + attempt * 97) % (2**31 - 1)
            speed = item["speed"] if attempt == 0 else max(0.85, min(1.16, item["speed"] + (attempt - 1.5) * 0.05))
            cfg_s = item["cfg_strength"] if attempt == 0 else 2.0

            if attempt == 0:
                ref_path = item["ref_path"]
                ref_text = item["ref_text"]
                spk_group = item["speaker_group"]
            else:
                alt = split_pool[(item["seed"] + attempt) % len(split_pool)]
                ref_path = str(root / alt["path"])
                ref_text = alt["ref_text"]
                spk_group = alt["speaker_group"]

            try:
                wav, sr, _ = f5.infer(
                    ref_file=ref_path,
                    ref_text=ref_text,
                    gen_text=item["text"],
                    nfe_step=args.nfe_step,
                    cfg_strength=cfg_s,
                    speed=speed,
                    seed=seed,
                    remove_silence=False,
                    progress=None,
                    show_info=lambda *a, **kw: None,
                )
                y = np.asarray(wav, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != 16000:
                    g = math.gcd(int(sr), 16000)
                    y = resample_poly(y, 16000 // g, int(sr) // g).astype("float32")

                y_clean, clean_meta = clean_speech_audio(y, min_s=0.35, max_s=2.60, margin_ms=150)

                asr_text = None
                if args.asr_qc and whisper is not None:
                    segs, _ = whisper.transcribe(
                        y_clean, language="ru", word_timestamps=False, vad_filter=False, beam_size=1
                    )
                    asr_text = " ".join(s.text for s in segs).strip()
                    if item["label"] == "unknown":
                        if not normalize_ru_text(asr_text) or find_exact_command_matches(asr_text):
                            raise ValueError(f"asr_qc_unknown_rejected:{asr_text!r}")
                    else:
                        if normalize_ru_text(asr_text) != normalize_ru_text(COMMANDS[item["label"]]):
                            raise ValueError(f"asr_qc_cmd_mismatch:{asr_text!r}")

                rel_wav = f"audio/f5tts/{item['split']}/{item['id']}.wav"
                sha = save_wav16(root / rel_wav, y_clean)
                record = {
                    "id": item["id"],
                    "path": rel_wav,
                    "label": item["label"],
                    "split": item["split"],
                    "engine": "f5tts",
                    "sample_kind": "f5tts_clone",
                    "negative_kind": item["negative_kind"],
                    "speaker_group": spk_group,
                    "parent_id": item["id"],
                    "text": item["text"],
                    "asr_verified_text": asr_text,
                    "asr_verified": bool(args.asr_qc),
                    "sha256": sha,
                    **clean_meta,
                }
                append_jsonl(staged_path, record)
                append_jsonl(done_path, {"id": item["id"], "status": "ok", "attempt": attempt})
                ok_count += 1
                accepted = True
                break
            except Exception as exc:
                last_err = str(exc)

        if not accepted:
            fail_count += 1
            append_jsonl(err_path, {"id": item["id"], "label": item["label"], "error": last_err})
            if fail_count <= 5:
                print(f"[f5tts ERROR] {item['id']} ({item['label']}): {last_err}", flush=True)
            if ok_count == 0 and fail_count >= 10:
                raise RuntimeError(
                    f"Первые {fail_count} попыток генерации F5-TTS завершились ошибкой. "
                    f"Последняя ошибка: {last_err}"
                )

        if i % 25 == 0 or i == len(todo):
            dt = time.perf_counter() - t0
            rate = i / max(dt, 1e-6)
            eta_min = (len(todo) - i) / max(rate, 1e-6) / 60.0
            print(
                f"[f5tts] {i}/{len(todo)} | ok={ok_count} fail={fail_count} | "
                f"{rate:.2f} кл/с | ETA={eta_min:.1f} мин",
                flush=True,
            )

    if todo and ok_count == 0:
        raise RuntimeError(f"Ни один из {len(todo)} клипов F5-TTS не был создан! Последняя ошибка: {last_err}")


def _synth_procedural_noise(kind: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "low_silence":
        return (rng.standard_normal(n_samples).astype("float32") * 1e-4)
    white = rng.standard_normal(n_samples).astype("float32")
    if kind == "white":
        sig = white
    else:
        # 1/f pink-ish spectrum in frequency domain
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / 16000.0)
        scale = 1.0 / np.maximum(freqs, 20.0) ** (0.5 if kind == "pink" else 1.0)
        sig = np.fft.irfft(spec * scale, n=n_samples).astype("float32")
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig * (float(rng.uniform(0.05, 0.35)) / peak)
    return sig.astype("float32")


def cmd_build_backgrounds(args) -> None:
    """Build split-separated AudioSet + babble + procedural backgrounds and MIT RIRs."""
    from datasets import Audio, load_dataset

    root = Path(args.root)
    bg_path = root / "staged" / "backgrounds.jsonl"
    bg_manifest_path = root / "sources" / "background_manifest.jsonl"
    existing_bg = read_jsonl(bg_path)
    existing_ids = {r["id"] for r in existing_bg}
    existing_counts = collections.Counter((r["split"], r["sample_kind"]) for r in existing_bg)

    bg_sources = {r["id"]: r for r in read_jsonl(bg_manifest_path)}
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    audioset_target = {s: max(1, round(args.audioset_total * ratios[s])) for s in SPLITS}
    babble_target = {s: max(1, round(args.babble_total * ratios[s])) for s in SPLITS}
    proc_target = {s: max(1, round(args.procedural_total * ratios[s])) for s in SPLITS}

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    token = os.environ.get("HF_TOKEN") or None

    # 1. AudioSet non-speech (строго раздельно по сплитам!)
    for hf_split, our_split in HF_SPLIT_MAP.items():
        need = audioset_target[our_split] - existing_counts[(our_split, "source_crop")]
        if need <= 0:
            continue
        print(f"[bg] Загружаем bond005/audioset-nonspeech ({hf_split} -> {our_split}, нужно {need})...", flush=True)
        ds = load_dataset("bond005/audioset-nonspeech", split=hf_split, streaming=True, token=token)
        ds = ds.cast_column("audio", Audio(decode=False))
        added = 0
        for idx, item in enumerate(ds):
            if added >= need:
                break
            bg_id = f"bg_aset_{our_split}_{idx:05d}"
            if bg_id in existing_ids:
                continue
            try:
                y = _extract_hf_audio(item)
                clip = prepare_background_clip(y, target_s=2.8, min_s=1.5, rng=rng, sr=16000)
                parent_id = f"audioset_{our_split}_{idx:05d}"
                rel_wav = f"audio/real_bg/{our_split}/{bg_id}.wav"
                sha = save_wav16(root / rel_wav, clip)
                row = {
                    "id": bg_id,
                    "path": rel_wav,
                    "label": "background",
                    "split": our_split,
                    "engine": "audioset",
                    "sample_kind": "source_crop",
                    "parent_id": parent_id,
                    "source_group": f"audioset:{our_split}:{idx}",
                    "use_for_mixing": True,
                    "duration_s": float(len(clip) / 16000.0),
                    "sample_rate": 16000,
                    "sha256": sha,
                }
                append_jsonl(bg_path, row)
                existing_ids.add(bg_id)
                bg_sources[parent_id] = {
                    "id": parent_id,
                    "use_for_mixing": True,
                    "source": "bond005/audioset-nonspeech",
                    "split": our_split,
                }
                added += 1
            except Exception:
                continue
        print(f"[bg] AudioSet {our_split}: добавлено {added}", flush=True)

    # 2. Babble-фоны (смешиваем 2-3 случайных real_unknown строго из того же split!)
    unk_rows = read_jsonl(root / "staged" / "real_unknown.jsonl")
    unk_by_split = {s: [r for r in unk_rows if r["split"] == s] for s in SPLITS}
    target_n = round(2.8 * 16000)
    for split in SPLITS:
        start_idx = existing_counts[(split, "babble_mix")]
        need = babble_target[split] - start_idx
        pool = unk_by_split[split]
        if need <= 0 or len(pool) < 3:
            continue
        parent_id = f"babble_pool_{split}"
        bg_sources[parent_id] = {"id": parent_id, "use_for_mixing": True, "source": "babble_mix", "split": split}
        for idx in range(start_idx, start_idx + need):
            picks = rng.sample(pool, k=min(3, len(pool)))
            acc = np.zeros(target_n, dtype="float32")
            for p_row in picks:
                w = decode_audio_bytes(fallback_path=root / p_row["path"], target_sr=16000)
                if len(w) < target_n:
                    w = np.pad(w, (0, target_n - len(w)))
                else:
                    w = w[:target_n]
                offset = rng.randint(0, target_n - 1)
                acc += np.roll(w, offset) * rng.uniform(0.3, 0.7)
            peak = float(np.max(np.abs(acc)))
            if peak > 1e-6:
                acc = acc * (rng.uniform(0.25, 0.70) / peak)
            bg_id = f"bg_babble_{split}_{idx:05d}"
            rel_wav = f"audio/real_bg/{split}/{bg_id}.wav"
            sha = save_wav16(root / rel_wav, acc)
            append_jsonl(bg_path, {
                "id": bg_id,
                "path": rel_wav,
                "label": "background",
                "split": split,
                "engine": "babble",
                "sample_kind": "babble_mix",
                "parent_id": parent_id,
                "source_group": f"babble:{split}:{idx}",
                "use_for_mixing": True,
                "duration_s": 2.8,
                "sample_rate": 16000,
                "sha256": sha,
            })

    # 3. Процедурные шумы и тишина
    proc_kinds = ["white", "pink", "brown", "low_silence"]
    for split in SPLITS:
        start_idx = existing_counts[(split, "procedural_noise")]
        need = proc_target[split] - start_idx
        if need <= 0:
            continue
        for idx in range(start_idx, start_idx + need):
            kind = proc_kinds[idx % len(proc_kinds)]
            sig = _synth_procedural_noise(kind, target_n, np_rng)
            bg_id = f"bg_proc_{split}_{idx:05d}"
            parent_id = f"proc_{split}_{idx:05d}"
            rel_wav = f"audio/real_bg/{split}/{bg_id}.wav"
            sha = save_wav16(root / rel_wav, sig)
            append_jsonl(bg_path, {
                "id": bg_id,
                "path": rel_wav,
                "label": "background",
                "split": split,
                "engine": "procedural",
                "sample_kind": "procedural_noise",
                "parent_id": parent_id,
                "source_group": f"proc:{split}:{idx}",
                "use_for_mixing": True,
                "duration_s": 2.8,
                "sample_rate": 16000,
                "sha256": sha,
            })
            bg_sources[parent_id] = {"id": parent_id, "use_for_mixing": True, "source": "procedural", "split": split}

    write_jsonl(bg_manifest_path, list(bg_sources.values()))

    # 4. MIT RIRs для RandomReverb (augmentation/mit_rirs/manifest.jsonl)
    rir_dir = root / "augmentation" / "mit_rirs"
    rir_manifest = rir_dir / "manifest.jsonl"
    if not rir_manifest.is_file():
        rir_dir.mkdir(parents=True, exist_ok=True)
        rir_rows = []
        if args.existing_rirs_dir:
            src_rirs = sorted(Path(args.existing_rirs_dir).glob("*.wav"))
            for idx, rpath in enumerate(src_rirs):
                y = decode_audio_bytes(fallback_path=rpath, target_sr=16000)
                if not np.any(y):
                    continue
                dst = rir_dir / rpath.name
                sha = save_wav16(dst, y)
                rir_rows.append({
                    "path": dst.relative_to(root).as_posix(),
                    "sample_rate": 16000,
                    "frames": len(y),
                    "sha256": sha,
                    "usage": "train_augmentation_only",
                })
        else:
            print("[bg] Загружаем davidscripka/MIT_environmental_impulse_responses...", flush=True)
            rir_ds = load_dataset("davidscripka/MIT_environmental_impulse_responses", split="train", token=token)
            rir_ds = rir_ds.cast_column("audio", Audio(decode=False))
            for idx, item in enumerate(rir_ds):
                try:
                    y = _extract_hf_audio(item)
                    if not np.any(y):
                        continue
                    dst = rir_dir / f"mit_rir_{idx:04d}.wav"
                    sha = save_wav16(dst, y)
                    rir_rows.append({
                        "path": dst.relative_to(root).as_posix(),
                        "sample_rate": 16000,
                        "frames": len(y),
                        "sha256": sha,
                        "usage": "train_augmentation_only",
                    })
                except Exception:
                    continue
        if not rir_rows:
            raise RuntimeError("Не удалось подготовить ни одного RIR файла.")
        write_jsonl(rir_manifest, rir_rows)
        print(f"[bg] Подготовлено {len(rir_rows)} RIR файлов: {rir_manifest}", flush=True)


def _unpack_zip_safe(archive: Path, target_dir: Path) -> Path:
    root = target_dir.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            dest = (root / member.filename).resolve()
            if not dest.is_relative_to(root) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe ZIP entry: {member.filename}")
        zf.extractall(target_dir)
    return target_dir


def _validate_final_dataset(out_dir: Path, window_seconds: float = 3.0) -> dict:
    """Self-contained equivalent of `ru_kws.data.validate.validate_dataset`."""
    labels = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("Invalid labels.json")
    seen = {}
    counts = {}
    max_samples = round(16000 * window_seconds)
    for split in SPLITS:
        rows = read_jsonl(out_dir / "splits" / f"{split}.jsonl")
        if not rows:
            raise ValueError(f"Empty split manifest: {split}")
        counts[split] = dict(collections.Counter(r["label"] for r in rows))
        for row in rows:
            if row["label"] not in labels or row.get("split", split) != split:
                raise ValueError(f"Invalid row in {split}: {row}")
            wav = (out_dir / row["path"]).resolve()
            if not wav.is_relative_to(out_dir.resolve()) or not wav.is_file():
                raise FileNotFoundError(row["path"])
            info = sf.info(wav)
            if info.samplerate != 16000 or info.channels != 1 or info.frames == 0:
                raise ValueError(f"Expected mono 16kHz WAV: {wav}")
            if row["label"] not in {"unknown", "background"} and info.frames > max_samples:
                raise ValueError(f"Command exceeds window_seconds={window_seconds}: {wav}")
            sha = file_sha256(wav)
            if row.get("sha256") and row["sha256"] != sha:
                raise ValueError(f"SHA mismatch: {wav}")
            groups = {"sha256": sha, **{k: row.get(k) for k in ("speaker_group", "parent_id", "source_group")}}
            for kind, value in groups.items():
                if not value:
                    continue
                key = (kind, value)
                if key in seen and seen[key] != split:
                    raise ValueError(f"Split leakage: {kind}={value} in {seen[key]} and {split}")
                seen[key] = split
    return counts


def cmd_finalize(args) -> None:
    """Assemble clean, leakage-free final dataset directory compatible with ru_kws."""
    src_root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_files = [
        src_root / "staged" / "mined_commands.jsonl",
        src_root / "staged" / "f5tts.jsonl",
        src_root / "staged" / "real_unknown.jsonl",
        src_root / "staged" / "backgrounds.jsonl",
    ]
    all_candidates = []
    for spath in staged_files:
        all_candidates.extend(read_jsonl(spath))

    accepted = []
    excluded = []
    vanya_test = []
    seen_ids = {}
    seen_pcm = {}
    seen_groups = {}

    def try_accept(row: dict, audio_base: Path, kind: str) -> None:
        split = row["split"]
        partition = "vanya_test" if kind == "vanya" else split
        ident = str(row["id"])
        label = row["label"]
        if label not in LABELS or split not in SPLITS:
            excluded.append({"kind": kind, "id": ident, "reason": "invalid_label_or_split"})
            return
        src_wav = (audio_base / row["path"]).resolve()
        if not src_wav.is_relative_to(audio_base.resolve()) or not src_wav.is_file():
            excluded.append({"kind": kind, "id": ident, "reason": "missing_audio"})
            return
        try:
            y = decode_audio_bytes(fallback_path=src_wav, target_sr=16000)
            pcm_hash = pcm16_sha256(y)
            if ident in seen_ids:
                raise ValueError(f"duplicate_id:{seen_ids[ident]}")
            if pcm_hash in seen_pcm:
                raise ValueError(f"duplicate_pcm:{seen_pcm[pcm_hash]}")
            for gkey in ("speaker_group", "parent_id", "source_group"):
                gval = row.get(gkey)
                if gval and (gkey, gval) in seen_groups and seen_groups[(gkey, gval)] != partition:
                    raise ValueError(f"split_leakage:{gkey}:{gval}")

            dest_rel = f"audio/{kind}/{partition}/{ident}.wav"
            dest_wav = out_dir / dest_rel
            dest_wav.parent.mkdir(parents=True, exist_ok=True)
            info = sf.info(src_wav)
            if info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16":
                link_or_copy(src_wav, dest_wav)
                sha = file_sha256(dest_wav)
            else:
                sha = save_wav16(dest_wav, y)

            updated = dict(row, path=dest_rel, sha256=sha, sample_rate=16000)
            (vanya_test if kind == "vanya" else accepted).append(updated)
            seen_ids[ident] = partition
            seen_pcm[pcm_hash] = partition
            for gkey in ("speaker_group", "parent_id", "source_group"):
                gval = row.get(gkey)
                if gval:
                    seen_groups[(gkey, gval)] = partition
        except Exception as exc:
            excluded.append({"kind": kind, "id": ident, "split": split, "reason": str(exc)})

    for row in all_candidates:
        try_accept(row, src_root, row.get("engine", "staged"))

    with ExitStack() as stack:
        # Опциональный импорт реальных записей Сергея (строго в train!)
        if args.sergey_zip and Path(args.sergey_zip).is_file():
            tmp_s = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="v4-sergey-")))
            _unpack_zip_safe(Path(args.sergey_zip), tmp_s)
            manifests = sorted(tmp_s.rglob("manifest.jsonl"))
            if manifests:
                s_root = manifests[0].parent
                for idx, row in enumerate(read_jsonl(manifests[0])):
                    wav_rel = row.get("path") or row.get("wav")
                    if not wav_rel or row.get("label") not in COMMANDS:
                        continue
                    src_w = (s_root / wav_rel).resolve()
                    if not src_w.is_file():
                        continue
                    try:
                        y = decode_audio_bytes(fallback_path=src_w, target_sr=16000)
                        y_c, meta = clean_speech_audio(y, min_s=0.35, max_s=2.60, margin_ms=150)
                        rec_id = f"real_sergey_{idx:04d}_{pcm16_sha256(y_c)[:10]}"
                        tmp_wav = tmp_s / f"{rec_id}.wav"
                        save_wav16(tmp_wav, y_c)
                        try_accept({
                            "id": rec_id,
                            "path": tmp_wav.name,
                            "label": row["label"],
                            "split": "train",
                            "engine": "real",
                            "sample_kind": "human_recording",
                            "speaker_group": "human:sergey",
                            "parent_id": rec_id,
                            "text": row.get("text") or COMMANDS[row["label"]],
                            **meta,
                        }, tmp_s, "real_sergey")
                    except Exception as exc:
                        excluded.append({"kind": "real_sergey", "id": f"sergey_{idx}", "reason": str(exc)})

        # Опциональный импорт записей Вани (строго в evaluation/vanya_test.jsonl!)
        if args.vanya_zip and Path(args.vanya_zip).is_file():
            tmp_v = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="v4-vanya-")))
            _unpack_zip_safe(Path(args.vanya_zip), tmp_v)
            manifests = sorted(tmp_v.rglob("manifest.jsonl"))
            for m_path in manifests:
                for idx, row in enumerate(read_jsonl(m_path)):
                    if "wav" not in row or row.get("accepted") is not True or row.get("error"):
                        continue
                    src_w = (m_path.parent / row["wav"]).resolve()
                    if not src_w.is_file() or row.get("label") not in LABELS:
                        continue
                    try:
                        y = decode_audio_bytes(fallback_path=src_w, target_sr=16000)
                        y_c, meta = clean_speech_audio(y, min_s=0.35, max_s=2.60, margin_ms=150)
                        rec_id = f"vanya_{hashlib.sha256(str(src_w).encode()).hexdigest()[:16]}_{idx:04d}"
                        tmp_wav = tmp_v / f"{rec_id}.wav"
                        save_wav16(tmp_wav, y_c)
                        try_accept({
                            "id": rec_id,
                            "path": tmp_wav.name,
                            "label": row["label"],
                            "split": "test",
                            "engine": "real",
                            "sample_kind": "human_recording",
                            "evaluation_group": "vanya",
                            "speaker_group": "human:vanya",
                            "parent_id": rec_id,
                            "text": row.get("text") or COMMANDS.get(row["label"], ""),
                            **meta,
                        }, tmp_v, "vanya")
                    except Exception as exc:
                        excluded.append({"kind": "vanya", "path": row.get("wav"), "reason": str(exc)})

    # Копируем background_manifest и MIT RIRs в out_dir
    src_bg_manifest = src_root / "sources" / "background_manifest.jsonl"
    if src_bg_manifest.is_file():
        bg_rows = read_jsonl(src_bg_manifest)
        write_jsonl(out_dir / "sources" / "background_manifest.jsonl", bg_rows)

    src_rirs = src_root / "augmentation" / "mit_rirs"
    if src_rirs.is_dir():
        dst_rirs = out_dir / "augmentation" / "mit_rirs"
        dst_rirs.mkdir(parents=True, exist_ok=True)
        for item in src_rirs.iterdir():
            if item.is_file():
                link_or_copy(item, dst_rirs / item.name)

    save_json(out_dir / "labels.json", LABELS)
    write_jsonl(out_dir / "manifest.jsonl", accepted)
    write_jsonl(out_dir / "excluded.jsonl", excluded)

    for split in SPLITS:
        subset = [r for r in accepted if r["split"] == split]
        if not subset:
            raise ValueError(f"Пустой сплит {split} после финализации!")
        write_jsonl(out_dir / "splits" / f"{split}.jsonl", subset)

    test_rows = [r for r in accepted if r["split"] == "test"]
    write_jsonl(
        out_dir / "evaluation" / "synthetic_test.jsonl",
        [r for r in test_rows if r.get("sample_kind") != "human_recording"],
    )
    write_jsonl(
        out_dir / "evaluation" / "real_mined_test.jsonl",
        [r for r in test_rows if r.get("engine") in ("real_mined", "real_corpus")],
    )
    write_jsonl(out_dir / "evaluation" / "vanya_test.jsonl", vanya_test)

    validated_counts = _validate_final_dataset(out_dir, window_seconds=args.window_seconds)

    if not args.allow_missing_classes:
        missing = [
            f"{split}:{lbl}"
            for split in SPLITS
            for lbl in COMMANDS
            if validated_counts.get(split, {}).get(lbl, 0) < 1
        ]
        if missing:
            raise RuntimeError(
                "В датасете отсутствуют аудио для целевых команд: "
                + ", ".join(missing)
                + ". Проверьте логи align-mined и generate-f5tts (или передайте --allow-missing-classes)."
            )

    by_engine = {s: dict(collections.Counter(r["engine"] for r in accepted if r["split"] == s)) for s in SPLITS}
    unique_speakers = {
        s: len({r["speaker_group"] for r in accepted if r["split"] == s and r["label"] != "background" and r.get("speaker_group")})
        for s in SPLITS
    }

    report = {
        "complete": True,
        "schema_version": 4,
        "dataset_accepted": len(accepted),
        "vanya_test": len(vanya_test),
        "vanya_separate_test": bool(vanya_test),
        "accepted": len(accepted) + len(vanya_test),
        "excluded": len(excluded),
        "counts": validated_counts,
        "by_engine": by_engine,
        "unique_speech_speakers": unique_speakers,
        "policy": {"min_seconds": 0.35, "max_seconds": 2.60, "margin_ms": 150, "sample_rate": 16000},
    }
    save_json(out_dir / "quality_report.json", report)
    save_json(out_dir / "cleaning_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    p_mine = sub.add_parser("mine-corpora", help="Stream Russian corpora for candidates, real unknowns, and F5 refs")
    p_mine.add_argument("--root", type=Path, required=True)
    p_mine.add_argument("--max-scan-per-split", type=int, default=20000)
    p_mine.add_argument("--max-candidates-per-cmd", type=int, default=400)
    p_mine.add_argument("--real-unknown-total", type=int, default=16000)
    p_mine.add_argument("--refs-train", type=int, default=600)
    p_mine.add_argument("--refs-val", type=int, default=120)
    p_mine.add_argument("--refs-test", type=int, default=120)
    p_mine.add_argument("--seed", type=int, default=20261205)
    p_mine.set_defaults(func=cmd_mine_corpora)

    p_align = sub.add_parser("align-mined", help="Word-align and ASR-verify mined command clips")
    p_align.add_argument("--root", type=Path, required=True)
    p_align.add_argument("--whisper-model", default="large-v3-turbo")
    p_align.add_argument("--device", default="auto")
    p_align.set_defaults(func=cmd_align_mined)

    p_f5 = sub.add_parser("generate-f5tts", help="Synthesize commands & hard negatives via F5-TTS_RUSSIAN + ASR QC")
    p_f5.add_argument("--root", type=Path, required=True)
    p_f5.add_argument("--per-command", type=int, default=3000)
    p_f5.add_argument("--hard-unknown", type=int, default=4000)
    p_f5.add_argument("--sergey-zip", default="")
    p_f5.add_argument("--sergey-fraction", type=float, default=0.15)
    p_f5.add_argument("--nfe-step", type=int, default=16)
    p_f5.add_argument("--max-attempts", type=int, default=4)
    p_f5.add_argument("--asr-qc", action=argparse.BooleanOptionalAction, default=True)
    p_f5.add_argument("--whisper-model", default="large-v3-turbo")
    p_f5.add_argument("--device", default="auto")
    p_f5.add_argument("--seed", type=int, default=20261205)
    p_f5.set_defaults(func=cmd_generate_f5tts)

    p_bg = sub.add_parser("build-backgrounds", help="Build split-safe AudioSet + babble + procedural backgrounds and MIT RIRs")
    p_bg.add_argument("--root", type=Path, required=True)
    p_bg.add_argument("--audioset-total", type=int, default=1500)
    p_bg.add_argument("--babble-total", type=int, default=600)
    p_bg.add_argument("--procedural-total", type=int, default=300)
    p_bg.add_argument("--existing-rirs-dir", default="")
    p_bg.add_argument("--seed", type=int, default=20261205)
    p_bg.set_defaults(func=cmd_build_backgrounds)

    p_fin = sub.add_parser("finalize", help="Deduplicate, check zero leakage, validate, and write final dataset")
    p_fin.add_argument("--root", type=Path, required=True)
    p_fin.add_argument("--out-dir", type=Path, required=True)
    p_fin.add_argument("--sergey-zip", default="")
    p_fin.add_argument("--vanya-zip", default="")
    p_fin.add_argument("--window-seconds", type=float, default=3.0)
    p_fin.add_argument("--allow-missing-classes", action="store_true")
    p_fin.set_defaults(func=cmd_finalize)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
