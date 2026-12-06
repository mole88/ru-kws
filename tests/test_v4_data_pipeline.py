"""Offline unit and integration tests for scripts/v4_data_pipeline.py and its Colab notebook."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ru_kws.data.augmentation import BackgroundMix, RandomReverb
from ru_kws.data.validate import validate_dataset

_spec = importlib.util.spec_from_file_location(
    "v4_data_pipeline", REPO_ROOT / "scripts" / "v4_data_pipeline.py"
)
v4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v4)


def _tone_speech(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = round(seconds * 16000)
    t = np.arange(n, dtype="float32") / 16000.0
    sig = 0.08 * np.sin(2.0 * np.pi * (220.0 + (seed % 7) * 30.0) * t)
    noise = rng.uniform(-0.04, 0.04, n).astype("float32")
    return (sig + noise).astype("float32")


class V4DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_matching_and_hard_negatives(self):
        self.assertEqual(v4.find_exact_command_matches("Ну давай, дальше!"), ["next"])
        self.assertEqual(v4.find_exact_command_matches("Пожалуйста, запусти́ть таймер сейчас"), ["start_timer"])
        self.assertEqual(v4.find_exact_command_matches("Остановить таймер."), ["stop_timer"])
        self.assertEqual(v4.find_exact_command_matches("Сколько осталось?"), ["time_left"])
        self.assertEqual(v4.find_exact_command_matches("Назад, пожалуйста"), ["back"])
        self.assertEqual(v4.find_exact_command_matches("Повторить ещё раз"), ["repeat"])

        # Reject inflections / partial matches
        for non_cmd in [
            "Запусти таймер пожалуйста",
            "Повтори последнее слово",
            "Дальнейший шаг плана",
            "Сколько времени осталось до утра",
            "Назадный ход",
        ]:
            self.assertEqual(v4.find_exact_command_matches(non_cmd), [], non_cmd)

        # Hard negative detection
        self.assertTrue(v4.is_hard_negative_text("Сколько времени на часах"))
        self.assertTrue(v4.is_hard_negative_text("Остановить музыку немедленно"))
        self.assertTrue(v4.is_hard_negative_text("Запуск программы выполнен"))
        self.assertFalse(v4.is_hard_negative_text("Запустить таймер сейчас"))
        self.assertFalse(v4.is_hard_negative_text("Книга лежит на столе"))

        for phrase in v4.HARD_NEGATIVE_STRESSED_PHRASES:
            self.assertEqual(v4.find_exact_command_matches(phrase), [], phrase)

    def test_word_span_alignment_and_slicing(self):
        words = [
            SimpleNamespace(word=" Привет,", start=0.10, end=0.45),
            SimpleNamespace(word=" нужно", start=0.50, end=0.80),
            SimpleNamespace(word=" Запустить", start=0.90, end=1.40),
            SimpleNamespace(word=" таймер!", start=1.42, end=1.95),
            SimpleNamespace(word=" спасибо.", start=2.10, end=2.50),
        ]
        spans = v4.find_command_word_spans(words, "start_timer")
        self.assertEqual(spans, [(0.90, 1.95)])

        single_words = [
            {"word": "Ёжик", "start": 0.0, "end": 0.4},
            {"word": "Дальше,", "start": 0.5, "end": 1.05},
        ]
        self.assertEqual(v4.find_command_word_spans(single_words, "next"), [(0.5, 1.05)])

        # clean_speech_audio trims outer silence and rejects out-of-range
        padded = np.concatenate([np.zeros(16000, dtype="float32"), _tone_speech(0.9, seed=1), np.zeros(16000, dtype="float32")])
        cleaned, meta = v4.clean_speech_audio(padded, min_s=0.35, max_s=2.60, margin_ms=150)
        self.assertGreater(meta["trimmed_left_s"], 0.75)
        self.assertGreaterEqual(meta["duration_s"], 0.35)
        self.assertLessEqual(meta["duration_s"], 2.60)
        self.assertLess(len(cleaned), 1.4 * 16000)

        for bad in [_tone_speech(0.15, seed=2), _tone_speech(3.1, seed=3), np.zeros(16000, dtype="float32")]:
            with self.assertRaises(ValueError):
                v4.clean_speech_audio(bad, min_s=0.35, max_s=2.60, margin_ms=150)

        cropped = v4.extract_active_crop(_tone_speech(4.0, seed=4), crop_s=2.0)
        self.assertEqual(len(cropped), 32000)

        bg = v4.prepare_background_clip(_tone_speech(2.0, seed=5), target_s=2.8, min_s=1.5)
        self.assertEqual(len(bg), round(2.8 * 16000))

    def test_end_to_end_finalize_and_ru_kws_compatibility(self):
        work_dir = self.tmp_path / "work"
        out_dir = self.tmp_path / "final"
        seed_counter = 100

        def next_wav(rel_path: str, seconds: float = 1.0) -> tuple[str, str]:
            nonlocal seed_counter
            seed_counter += 1
            y = _tone_speech(seconds=seconds, seed=seed_counter)
            sha = v4.save_wav16(work_dir / rel_path, y)
            return rel_path, sha

        # 1. Stage mined commands, F5-TTS commands, real unknowns, and backgrounds across all 3 splits
        mined_rows = []
        f5_rows = []
        unk_rows = []
        bg_rows = []
        bg_sources = []

        for split in v4.SPLITS:
            for c_idx, label in enumerate(v4.COMMANDS):
                # mined command
                rel, sha = next_wav(f"audio/mined_cmd/{split}/{label}_{c_idx}.wav", 1.0)
                mined_rows.append({
                    "id": f"mcmd_{split}_{label}",
                    "path": rel,
                    "label": label,
                    "split": split,
                    "engine": "real_mined",
                    "sample_kind": "mined_human",
                    "speaker_group": f"corpus:sova:{split}:{c_idx}",
                    "parent_id": f"sova_{split}_{c_idx}",
                    "source_group": f"corpus_sova_{split}",
                    "sha256": sha,
                })
                # F5-TTS command
                rel2, sha2 = next_wav(f"audio/f5tts/{split}/{label}_{c_idx}.wav", 1.1)
                f5_rows.append({
                    "id": f"f5_{split}_{label}",
                    "path": rel2,
                    "label": label,
                    "split": split,
                    "engine": "f5tts",
                    "sample_kind": "f5tts_clone",
                    "speaker_group": f"f5ref:rulib:{split}:{c_idx}",
                    "parent_id": f"f5_{split}_{label}",
                    "sha256": sha2,
                })

            # real unknown
            rel_u, sha_u = next_wav(f"audio/real_unknown/{split}/unk_0.wav", 1.2)
            unk_rows.append({
                "id": f"unk_{split}_0",
                "path": rel_u,
                "label": "unknown",
                "split": split,
                "engine": "real_corpus",
                "sample_kind": "mined_hard",
                "speaker_group": f"corpus:golos:{split}:99",
                "parent_id": f"golos_{split}_99",
                "source_group": f"corpus_golos_{split}",
                "sha256": sha_u,
            })

            # background source_crop + procedural
            rel_bg, sha_bg = next_wav(f"audio/real_bg/{split}/bg_0.wav", 2.8)
            pid = f"audioset_{split}_00000"
            bg_rows.append({
                "id": f"bg_aset_{split}_0",
                "path": rel_bg,
                "label": "background",
                "split": split,
                "engine": "audioset",
                "sample_kind": "source_crop",
                "parent_id": pid,
                "source_group": f"audioset:{split}:0",
                "use_for_mixing": True,
                "sha256": sha_bg,
            })
            bg_sources.append({"id": pid, "use_for_mixing": True, "source": "bond005/audioset-nonspeech", "split": split})

        # Inject leaky duplicates into val that collide with train (by speaker_group and by PCM bytes)
        leaky_by_speaker_rel, leaky_sha = next_wav("audio/f5tts/val/leaky_spk.wav", 1.05)
        f5_rows.append({
            "id": "f5_val_leaky_speaker",
            "path": leaky_by_speaker_rel,
            "label": "next",
            "split": "val",
            "engine": "f5tts",
            "sample_kind": "f5tts_clone",
            "speaker_group": "f5ref:rulib:train:0",  # intentional collision with train!
            "parent_id": "f5_val_leaky_speaker",
            "sha256": leaky_sha,
        })
        dup_pcm_wav = work_dir / "audio/f5tts/val/dup_pcm.wav"
        dup_pcm_wav.parent.mkdir(parents=True, exist_ok=True)
        dup_pcm_wav.write_bytes((work_dir / f5_rows[0]["path"]).read_bytes())
        f5_rows.append({
            "id": "f5_val_dup_pcm",
            "path": "audio/f5tts/val/dup_pcm.wav",
            "label": "next",
            "split": "val",
            "engine": "f5tts",
            "sample_kind": "f5tts_clone",
            "speaker_group": "f5ref:rulib:val:unique_999",
            "parent_id": "f5_val_dup_pcm",
            "sha256": f5_rows[0]["sha256"],
        })

        v4.write_jsonl(work_dir / "staged" / "mined_commands.jsonl", mined_rows)
        v4.write_jsonl(work_dir / "staged" / "f5tts.jsonl", f5_rows)
        v4.write_jsonl(work_dir / "staged" / "real_unknown.jsonl", unk_rows)
        v4.write_jsonl(work_dir / "staged" / "backgrounds.jsonl", bg_rows)
        v4.write_jsonl(work_dir / "sources" / "background_manifest.jsonl", bg_sources)

        # Synthetic RIRs
        rir_dir = work_dir / "augmentation" / "mit_rirs"
        rir_wav = rir_dir / "rir_0000.wav"
        rir_sig = np.zeros(4000, dtype="float32")
        rir_sig[10] = 0.8
        rir_sig[250] = 0.2
        rir_sha = v4.save_wav16(rir_wav, rir_sig)
        v4.write_jsonl(rir_dir / "manifest.jsonl", [{
            "path": "augmentation/mit_rirs/rir_0000.wav",
            "sample_rate": 16000,
            "frames": 4000,
            "sha256": rir_sha,
            "usage": "train_augmentation_only",
        }])

        # Mock Sergey training bundle ZIP
        sergey_src = self.tmp_path / "sergey_src"
        s_wav = sergey_src / "audio" / "sergey_0.wav"
        v4.save_wav16(s_wav, _tone_speech(0.85, seed=777))
        v4.write_jsonl(sergey_src / "manifest.jsonl", [{
            "id": "real_sergey_orig",
            "path": "audio/sergey_0.wav",
            "label": "next",
            "text": "Дальше",
            "split": "train",
        }])
        sergey_zip = self.tmp_path / "sergey_bundle.zip"
        with zipfile.ZipFile(sergey_zip, "w") as zf:
            for item in sergey_src.rglob("*"):
                if item.is_file():
                    zf.write(item, item.relative_to(sergey_src))

        # Mock Vanya test ZIP
        vanya_src = self.tmp_path / "vanya_src"
        v_wav = vanya_src / "session1" / "0001_back.wav"
        v4.save_wav16(v_wav, _tone_speech(0.95, seed=888))
        v4.write_jsonl(vanya_src / "session1" / "manifest.jsonl", [{
            "wav": "0001_back.wav",
            "label": "back",
            "text": "Назад",
            "accepted": True,
            "error": None,
            "speaker": "vanya",
            "condition": "quiet_near",
        }])
        vanya_zip = self.tmp_path / "vanya.zip"
        with zipfile.ZipFile(vanya_zip, "w") as zf:
            for item in vanya_src.rglob("*"):
                if item.is_file():
                    zf.write(item, item.relative_to(vanya_src))

        # Run finalize!
        v4.main([
            "finalize",
            "--root", str(work_dir),
            "--out-dir", str(out_dir),
            "--sergey-zip", str(sergey_zip),
            "--vanya-zip", str(vanya_zip),
            "--window-seconds", "3.0",
        ])

        # Verify ru_kws.data.validate passes directly
        counts = validate_dataset(out_dir, window_seconds=3.0)
        self.assertIn("train", counts)
        self.assertIn("val", counts)
        self.assertIn("test", counts)

        # Verify BackgroundMix and RandomReverb load cleanly
        labels = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
        sample_tensor = torch.from_numpy(_tone_speech(1.0, seed=999))
        bg_aug = BackgroundMix(out_dir, sample_rate=16000, probability=1.0, excluded_ids=[labels["background"]])
        mixed = bg_aug(sample_tensor, labels["next"])
        self.assertEqual(len(mixed), 16000)

        rir_aug = RandomReverb(out_dir, "augmentation/mit_rirs/manifest.jsonl", sample_rate=16000, probability=1.0, excluded_ids=[labels["background"]])
        wet = rir_aug(sample_tensor, labels["next"])
        self.assertEqual(len(wet), 16000)

        # Verify excluded leaky records were filtered out and Vanya is strictly in evaluation/vanya_test.jsonl
        excluded = v4.read_jsonl(out_dir / "excluded.jsonl")
        self.assertEqual(len(excluded), 2)
        report = json.loads((out_dir / "cleaning_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["complete"])
        self.assertTrue(report["vanya_separate_test"])
        self.assertEqual(report["vanya_test"], 1)
        self.assertTrue((out_dir / "evaluation" / "synthetic_test.jsonl").is_file())
        self.assertTrue((out_dir / "evaluation" / "real_mined_test.jsonl").is_file())
        self.assertEqual(len(v4.read_jsonl(out_dir / "evaluation" / "vanya_test.jsonl")), 1)

    def test_generated_colab_notebook_valid(self):
        nb_path = REPO_ROOT / "notebooks" / "russian_commands_v4_mining_f5tts_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(nb["nbformat_minor"], 5)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")

        embedded_found = False
        disk_pipeline = (REPO_ROOT / "scripts" / "v4_data_pipeline.py").read_text(encoding="utf-8")

        for idx, cell in enumerate(nb["cells"]):
            src_list = cell["source"]
            self.assertTrue(src_list, f"Empty cell {idx}")
            for line_i, line in enumerate(src_list):
                if line_i < len(src_list) - 1:
                    self.assertTrue(line.endswith("\n"), f"Cell {idx} line {line_i} missing newline")
                else:
                    self.assertFalse(line.endswith("\n"), f"Cell {idx} last line has trailing newline")
            if cell["cell_type"] == "code":
                src = "".join(src_list)
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name) and tgt.id == "PIPELINE_CODE":
                                extracted = ast.literal_eval(node.value)
                                self.assertEqual(extracted, disk_pipeline)
                                compile(extracted, "embedded_v4_pipeline", "exec")
                                embedded_found = True

        self.assertTrue(embedded_found, "Embedded PIPELINE_CODE not found in Colab notebook")

    def test_finalize_rejects_missing_command_classes(self):
        work_dir = self.tmp_path / "work_missing"
        out_dir = self.tmp_path / "final_missing"
        unk_rows = []
        bg_rows = []
        bg_sources = []
        for idx, split in enumerate(v4.SPLITS):
            u_rel = f"audio/real_unknown/{split}/u_{idx}.wav"
            u_sha = v4.save_wav16(work_dir / u_rel, _tone_speech(1.0, seed=400 + idx))
            unk_rows.append({
                "id": f"u_{split}_{idx}",
                "path": u_rel,
                "label": "unknown",
                "split": split,
                "engine": "real_corpus",
                "speaker_group": f"corpus:sova:{split}:{idx}",
                "parent_id": f"sova_{split}_{idx}",
                "sha256": u_sha,
            })
            b_rel = f"audio/real_bg/{split}/b_{idx}.wav"
            b_sha = v4.save_wav16(work_dir / b_rel, _tone_speech(2.8, seed=500 + idx))
            pid = f"proc_{split}_{idx}"
            bg_rows.append({
                "id": f"b_{split}_{idx}",
                "path": b_rel,
                "label": "background",
                "split": split,
                "engine": "procedural",
                "sample_kind": "procedural_noise",
                "parent_id": pid,
                "source_group": f"proc:{split}:{idx}",
                "sha256": b_sha,
            })
            bg_sources.append({"id": pid, "use_for_mixing": True, "split": split})

        v4.write_jsonl(work_dir / "staged" / "real_unknown.jsonl", unk_rows)
        v4.write_jsonl(work_dir / "staged" / "backgrounds.jsonl", bg_rows)
        v4.write_jsonl(work_dir / "sources" / "background_manifest.jsonl", bg_sources)

        with self.assertRaises(RuntimeError) as ctx:
            v4.main([
                "finalize",
                "--root", str(work_dir),
                "--out-dir", str(out_dir),
                "--window-seconds", "3.0",
            ])
        self.assertIn("next", str(ctx.exception))

        v4.main([
            "finalize",
            "--root", str(work_dir),
            "--out-dir", str(out_dir),
            "--window-seconds", "3.0",
            "--allow-missing-classes",
        ])
        self.assertTrue((out_dir / "quality_report.json").is_file())

    def test_torchaudio_load_patch(self):
        import torchaudio

        orig_load = torchaudio.load
        try:
            v4._patch_torchaudio_load()
            wav_path = self.tmp_path / "patch_test.wav"
            sig = _tone_speech(0.8, seed=601)
            v4.save_wav16(wav_path, sig)
            tensor, sr = torchaudio.load(str(wav_path))
            self.assertEqual(sr, 16000)
            self.assertIsInstance(tensor, torch.Tensor)
            self.assertEqual(tuple(tensor.shape), (1, len(sig)))
        finally:
            torchaudio.load = orig_load


if __name__ == "__main__":
    unittest.main()
