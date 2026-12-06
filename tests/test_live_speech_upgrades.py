import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from ru_kws.audio.frontend import LogMelFrontend
from ru_kws.config import load_config
from ru_kws.data.augmentation import (
    BackgroundMix,
    RandomMicEQ,
    RandomSoftClip,
    SilenceBackgroundAugment,
    SpecAugment,
    SpeechContextMix,
)
from ru_kws.data.collate import PadCropCollate
from ru_kws.data.dataset import AudioCommandsDataset, make_loader
from ru_kws.export.tflite import AudioCommandModel, ExportableLogMelFrontend
from ru_kws.models.bcresnet import BCResNets
from ru_kws.models.factory import build_model
from ru_kws.training.engine import ModelEMA, build_scheduler, run_epoch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _make_mini_dataset(root: Path, include_val: bool = True, speaker_prefix: str = "spk"):
    (root / "splits").mkdir(parents=True, exist_ok=True)
    (root / "labels.json").write_text(
        json.dumps({"next": 0, "back": 1, "unknown": 2, "background": 3}), encoding="utf-8"
    )
    rng = np.random.default_rng(7)
    train_rows = []
    for i, label in enumerate(["next", "back", "unknown", "background"]):
        wav_name = f"train_{label}_{i}.wav"
        dur = 12000 if label in ("next", "back") else 24000
        sig = (rng.standard_normal(dur).astype(np.float32) * 0.08)
        sf.write(root / wav_name, sig, 16000)
        train_rows.append(
            {
                "id": f"tr_{speaker_prefix}_{i}",
                "path": wav_name,
                "label": label,
                "split": "train",
                "speaker_group": f"{speaker_prefix}_tr_{i}",
                "source_group": f"{speaker_prefix}_src_tr_{i}",
                "sample_kind": "procedural_noise" if label == "background" else "tts",
            }
        )
    (root / "splits" / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
    )
    if include_val:
        val_rows = []
        for i, label in enumerate(["next", "unknown", "background"]):
            wav_name = f"val_{label}_{i}.wav"
            sf.write(root / wav_name, rng.standard_normal(16000).astype(np.float32) * 0.08, 16000)
            val_rows.append(
                {
                    "id": f"va_{speaker_prefix}_{i}",
                    "path": wav_name,
                    "label": label,
                    "split": "val",
                    "speaker_group": f"{speaker_prefix}_va_{i}",
                    "source_group": f"{speaker_prefix}_src_va_{i}",
                }
            )
        (root / "splits" / "val.jsonl").write_text(
            "\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8"
        )


def test_cmvn_frontend_and_exportable_parity():
    ref = LogMelFrontend(cmvn=True, cmvn_floor=1.0).eval()
    exp = ExportableLogMelFrontend(ref).eval()
    t = torch.arange(48000, dtype=torch.float32) / 16000.0
    tone = (0.2 * torch.sin(2 * torch.pi * 440 * t)).unsqueeze(0)
    quiet_tone = tone * 0.05
    noise = torch.randn(1, 48000) * 0.02
    silence = torch.zeros(1, 48000)
    for x in (silence, noise, tone, quiet_tone):
        r_out = ref(x)
        e_out = exp(x)
        assert r_out.shape == (1, 1, 40, 301)
        assert torch.isfinite(r_out).all()
        torch.testing.assert_close(e_out, r_out, atol=1e-3, rtol=1e-3)
    # Pure digital silence stays flat near 0 under clamped CMVN
    assert ref(silence).abs().max().item() < 1e-4
    # Gain-invariance improvement between loud and quiet tones
    diff_cmvn = (ref(tone) - ref(quiet_tone)).abs().mean().item()
    raw_ref = LogMelFrontend(cmvn=False).eval()
    diff_raw = (raw_ref(tone) - raw_ref(quiet_tone)).abs().mean().item()
    assert diff_cmvn < diff_raw


def test_background_active_snr_and_noise_floor(tmp_path):
    _make_mini_dataset(tmp_path)
    # Make a 0.5 s active tone inside a 3.0 s zero-padded window
    wave = torch.zeros(48000)
    wave[20000:28000] = 0.2
    whole_bg = BackgroundMix(tmp_path, probability=1.0, snr_db=[10.0, 10.0], active_snr=False)
    active_bg = BackgroundMix(tmp_path, probability=1.0, snr_db=[10.0, 10.0], active_snr=True)
    torch.manual_seed(0)
    m_whole = whole_bg(wave, 0)
    torch.manual_seed(0)
    m_active = active_bg(wave, 0)
    # Active SNR has 6x higher reference power -> stronger added background
    noise_whole_rms = (m_whole - wave).square().mean().sqrt().item()
    noise_active_rms = (m_active - wave).square().mean().sqrt().item()
    assert noise_active_rms > noise_whole_rms * 2.0

    # When background mix is skipped (p=0), min_noise_floor_db still adds tiny floor
    floor_bg = BackgroundMix(tmp_path, probability=0.0, min_noise_floor_db=-50.0)
    floored = floor_bg(wave, 0)
    assert (floored[:1000].abs().max().item()) > 0.0


def test_speech_context_mix_preserves_command_and_checks_leakage(tmp_path):
    _make_mini_dataset(tmp_path)
    ctx_aug = SpeechContextMix(
        tmp_path,
        num_samples=48000,
        command_ids={0, 1},
        probability=1.0,
        right_edge_prob=1.0,
        interfering_prob=0.0,
    )
    cmd = torch.ones(8000) * 0.25
    torch.manual_seed(5)
    out = ctx_aug(cmd, 0)
    assert out.shape == (48000,)
    assert torch.isfinite(out).all() and out.abs().max() <= 1.0
    # Command must remain contiguous inside the right-edge zone
    assert any(torch.allclose(out[s : s + 8000], cmd, atol=1e-4) for s in range(48000 - 8000 - 5600, 48000 - 8000 + 1))
    # Unknown label is untouched
    assert ctx_aug(cmd, 2) is cmd

    # Leakage check against val
    bad_val = json.loads((tmp_path / "splits" / "val.jsonl").read_text().splitlines()[0])
    bad_val["source_group"] = "spk_src_tr_2"
    (tmp_path / "splits" / "val.jsonl").write_text(json.dumps(bad_val) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps val"):
        SpeechContextMix(tmp_path, 48000, {0, 1})


def test_mic_eq_soft_clip_silence_bg_and_mean_specaugment():
    t = torch.arange(16000, dtype=torch.float32) / 16000.0
    sig = 0.2 * torch.sin(2 * torch.pi * 600 * t)
    eq = RandomMicEQ(probability=1.0)
    y_eq = eq(sig, 0)
    assert y_eq.shape == sig.shape and torch.isfinite(y_eq).all() and y_eq.abs().max() <= 1.0

    clip = RandomSoftClip(probability=1.0, drive_range=(2.5, 2.5))
    y_clip = clip(sig, 0)
    assert y_clip.abs().max().item() == pytest.approx(0.2, abs=1e-5)

    sbg = SilenceBackgroundAugment(background_ids=[3], silence_prob=1.0, low_level_prob=0.0)
    y_bg = sbg(torch.ones(1600) * 0.5, 3)
    assert y_bg.abs().max().item() < 1e-3
    assert sbg(sig, 0) is sig

    sa = SpecAugment(fill_mode="mean")
    feat = torch.ones(4, 1, 40, 100) * -4.0
    masked = sa(feat)
    torch.testing.assert_close(masked, feat)


def test_extra_train_roots_merge_and_leakage_rejection(tmp_path):
    root1 = tmp_path / "d1"
    root2 = tmp_path / "d2"
    _make_mini_dataset(root1, include_val=True, speaker_prefix="d1")
    _make_mini_dataset(root2, include_val=False, speaker_prefix="d2")
    labels = json.loads((root1 / "labels.json").read_text())
    ds = AudioCommandsDataset(root1, "train", labels, extra_roots=[root2])
    assert len(ds) == 8

    # Inject duplicate speaker_group matching root1 val -> must fail
    rows2 = [json.loads(l) for l in (root2 / "splits" / "train.jsonl").read_text().splitlines() if l.strip()]
    rows2[0]["speaker_group"] = "d1_va_0"
    (root2 / "splits" / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows2) + "\n")
    with pytest.raises(ValueError, match="overlaps heldout"):
        AudioCommandsDataset(root1, "train", labels, extra_roots=[root2])


@pytest.mark.parametrize("pooling", ["avg", "attention", "attentive_stats"])
def test_bcresnet_se_and_attention_pooling_export_wrapper(pooling):
    cfg = {
        "audio": {"sample_rate": 16000, "window_seconds": 3.0},
        "frontend": {"n_fft": 512, "win_length": 480, "hop_length": 160, "n_mels": 40, "cmvn": True, "cmvn_floor": 1.0},
        "model": {"name": "bcresnet", "base_c": 48, "use_se": True, "pooling": pooling},
        "training": {"batch_size": 4, "max_epochs": 1, "early_stopping_patience": 1},
    }
    model = build_model(cfg, num_classes=8).eval()
    frontend = LogMelFrontend(**{k: v for k, v in cfg["frontend"].items()}).eval()
    wrapper = AudioCommandModel(ExportableLogMelFrontend(frontend).eval(), model).eval()
    x = torch.randn(2, 48000) * 0.05
    with torch.inference_mode():
        y_ref = model(frontend(x))
        y_exp = wrapper(x)
    assert y_ref.shape == (2, 8)
    assert torch.isfinite(y_ref).all()
    torch.testing.assert_close(y_exp, y_ref, atol=1e-3, rtol=1e-3)


def test_ema_mixup_cosine_and_kd_engine():
    torch.manual_seed(0)
    model = BCResNets(base_c=8, num_classes=4, use_se=True, pooling="attentive_stats")
    frontend = LogMelFrontend(cmvn=True, cmvn_floor=1.0)
    ema = ModelEMA(model, decay=0.9)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    kind, sched = build_scheduler(
        opt, {"scheduler": "cosine", "max_epochs": 10, "warmup_epochs": 2, "learning_rate": 1e-3, "min_lr": 1e-5}
    )
    assert kind == "cosine"
    lrs = []
    for _ in range(5):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[2] and lrs[4] < lrs[2]

    batch = (torch.randn(4, 48000) * 0.05, torch.tensor([0, 1, 2, 3]), torch.randn(4, 4))
    metrics = run_epoch(
        model,
        frontend,
        [batch],
        torch.nn.CrossEntropyLoss(label_smoothing=0.05),
        "cpu",
        optimizer=opt,
        ema=ema,
        grad_clip_norm=5.0,
        mixup_alpha=0.4,
        mixup_prob=1.0,
        label_smoothing=0.05,
        kd_alpha=0.5,
        kd_temperature=2.0,
    )
    assert metrics["count"] == 4 and np.isfinite(metrics["loss"])


def test_per_class_decoder_and_threshold_calibrator():
    import evaluate_continuous_tflite as evaluator
    import calibrate_thresholds as cal

    dec = evaluator.EventDecoder(
        ["next", "back", "unknown"],
        ["unknown"],
        threshold=0.5,
        consecutive=2,
        release=0.2,
        cooldown=0.5,
        class_thresholds={"next": 0.85, "back": 0.4},
    )
    # next at 0.70 should NOT trigger because next threshold is 0.85
    assert dec.step(0.1, np.array([0.70, 0.1, 0.2])) is None
    assert dec.step(0.2, np.array([0.70, 0.1, 0.2])) is None
    # back at 0.45 SHOULD trigger because back threshold is 0.40
    assert dec.step(0.3, np.array([0.1, 0.45, 0.45])) is None
    ev = dec.step(0.4, np.array([0.1, 0.45, 0.45]))
    assert ev is not None and ev["label"] == "back"

    pos_windows = [
        (0.5, np.array([0.75, 0.1, 0.15])),
        (0.6, np.array([0.75, 0.1, 0.15])),
        (1.5, np.array([0.45, 0.1, 0.45])),
        (1.6, np.array([0.45, 0.1, 0.45])),
    ]
    pos_events = [{"event_id": 0, "label": "next", "start_seconds": 0.2, "end_seconds": 0.6}]
    thresholds, summary = cal.calibrate(pos_windows, pos_events, 2.0, ["next", "back", "unknown"], ["next", "back"])
    assert thresholds["next"] >= 0.5
    assert summary["positive_metrics"]["tp"] == 1
    assert summary["positive_metrics"]["fp"] == 0


def test_v5_configs_load_cleanly():
    repo = Path(__file__).resolve().parents[1]
    for name in ("configs/live_speech_v5.yaml", "configs/live_speech_v5_compact.yaml"):
        cfg = load_config(repo / name)
        assert cfg["frontend"]["cmvn"] is True
        assert cfg["model"]["use_se"] is True
        assert cfg["model"]["pooling"] == "attentive_stats"


def test_v5_colab_notebook_valid_and_no_outputs():
    import ast
    import build_v5_colab

    nb_path = build_v5_colab.build_notebook()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for cell in code_cells:
        assert cell["outputs"] == []
        ast.parse("".join(cell["source"]))
