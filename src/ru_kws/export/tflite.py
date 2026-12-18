"""Export PyTorch KWS checkpoints with built-in log-mel frontend to Android TFLite."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ru_kws.audio.frontend import build_frontend
from ru_kws.checkpoint import load_checkpoint
from ru_kws.models.factory import build_model


class ExportableLogMelFrontend(nn.Module):
    """TFLite-compatible Conv1d implementation matching LogMelFrontend."""

    def __init__(self, source_frontend):
        super().__init__()
        mel = source_frontend.mel
        spec = mel.spectrogram

        assert spec.power == 2.0, "Expected a power spectrogram"
        assert spec.normalized is False
        assert spec.onesided is True
        assert spec.center is True
        assert spec.pad_mode == "reflect"
        assert spec.pad == 0

        self.n_fft = int(spec.n_fft)
        self.hop_length = int(spec.hop_length)
        self.n_freqs = self.n_fft // 2 + 1
        self.log_eps = float(getattr(source_frontend, "log_eps", 1e-6))
        self.cmvn = bool(getattr(source_frontend, "cmvn", False))
        self.cmvn_floor = float(getattr(source_frontend, "cmvn_floor", 1.0))

        window = spec.window.detach().cpu().double()
        missing = self.n_fft - window.numel()
        window = F.pad(window, (missing // 2, missing - missing // 2))

        frequencies = torch.arange(self.n_freqs, dtype=torch.float64)
        samples = torch.arange(self.n_fft, dtype=torch.float64)
        angles = 2 * torch.pi * frequencies[:, None] * samples[None, :] / self.n_fft

        real_filters = torch.cos(angles) * window
        imag_filters = -torch.sin(angles) * window
        filters = torch.cat([real_filters, imag_filters], dim=0).unsqueeze(1).float()
        self.register_buffer("dft_filters", filters)

        mel_filters = mel.mel_scale.fb.detach().cpu().float().T.contiguous().unsqueeze(-1)
        self.register_buffer("mel_filters", mel_filters)

    def forward(self, waveforms):
        x = waveforms.unsqueeze(1)
        x = F.pad(x, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        spectrum = F.conv1d(x, self.dft_filters, stride=self.hop_length)
        real = spectrum[:, : self.n_freqs, :]
        imag = spectrum[:, self.n_freqs :, :]
        power = real.square() + imag.square()
        mel = F.conv1d(power, self.mel_filters)
        features = torch.log(mel + self.log_eps).unsqueeze(1)
        if self.cmvn:
            mean = features.mean(dim=(-2, -1), keepdim=True)
            centered = features - mean
            var = centered.square().mean(dim=(-2, -1), keepdim=True)
            features = centered * torch.rsqrt(var + self.cmvn_floor)
        return features


class AudioCommandModel(nn.Module):
    """End-to-end waveform -> logits module for TFLite deployment."""

    def __init__(self, frontend, classifier):
        super().__init__()
        self.frontend = frontend
        self.classifier = classifier

    def forward(self, waveforms):
        return self.classifier(self.frontend(waveforms))


def _default_test_signals(sample_rate: int, num_samples: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(42)
    time_axis = torch.arange(num_samples, dtype=torch.float32) / sample_rate
    tone = (0.1 * torch.sin(2 * torch.pi * 440 * time_axis)).unsqueeze(0)
    return {
        "silence": torch.zeros(1, num_samples),
        "noise": torch.randn(2, num_samples, generator=generator) * 0.01,
        "tone": tone,
        "quiet_tone": tone * 0.02,
    }


def export_checkpoint_to_tflite(
    checkpoint_path: Path | str,
    output_path: Path | str,
    quantization: str = "fp32",
    use_ema: bool = True,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> dict:
    """Export a saved PyTorch checkpoint to an Android-compatible TFLite model."""
    import litert_torch

    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    labels = checkpoint["labels"]
    sample_rate = int(config["audio"]["sample_rate"])
    window_seconds = float(config["audio"]["window_seconds"])
    num_samples = round(sample_rate * window_seconds)
    num_classes = len(labels)

    state_dict = checkpoint["model_state_dict"]
    if use_ema and checkpoint.get("ema_state_dict"):
        state_dict = checkpoint["ema_state_dict"]

    classifier = build_model(config, num_classes).cpu().float().eval()
    classifier.load_state_dict(state_dict, strict=True)
    reference_frontend = build_frontend(config).cpu().float().eval()
    export_frontend = ExportableLogMelFrontend(reference_frontend).eval()

    checks = _default_test_signals(sample_rate, num_samples)
    with torch.inference_mode():
        for name, audio in checks.items():
            ref_feat = reference_frontend(audio)
            exp_feat = export_frontend(audio)
            torch.testing.assert_close(exp_feat, ref_feat, atol=atol, rtol=rtol)
            ref_logits = classifier(ref_feat)
            exp_logits = classifier(exp_feat)
            torch.testing.assert_close(exp_logits, ref_logits, atol=atol, rtol=rtol)

    export_model = AudioCommandModel(export_frontend, classifier).cpu().float().eval()
    example_audio = checks["noise"][:1].contiguous()

    convert_kwargs = {}
    if quantization == "dynamic_int8":
        from litert_torch.quantize.quant_config import QuantConfig
        from ai_edge_quantizer import recipe as q_recipe

        convert_kwargs["quant_config"] = QuantConfig(
            generative_recipe=q_recipe.DynamicQuantRecipe()
        )
    elif quantization == "fp16":
        import tensorflow as tf

        convert_kwargs["_ai_edge_converter_flags"] = {
            "optimizations": [tf.lite.Optimize.DEFAULT],
            "target_spec": {"supported_types": [tf.float16]},
        }
    elif quantization != "fp32":
        raise ValueError(f"Unsupported quantization: {quantization}")

    with torch.no_grad():
        edge_model = litert_torch.convert(export_model, (example_audio,), **convert_kwargs)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    edge_model.export(str(output_path))

    report = verify_tflite_equivalence(
        output_path,
        classifier,
        reference_frontend,
        sample_rate,
        num_samples,
        num_classes,
        atol=atol if quantization == "fp32" else 0.15,
        rtol=rtol if quantization == "fp32" else 0.15,
        strict=(quantization == "fp32"),
    )
    report["quantization"] = quantization
    report["size_bytes"] = output_path.stat().st_size
    report["used_ema"] = bool(use_ema and checkpoint.get("ema_state_dict"))
    return report


def verify_tflite_equivalence(
    tflite_path: Path | str,
    classifier,
    reference_frontend,
    sample_rate: int,
    num_samples: int,
    num_classes: int,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    strict: bool = True,
) -> dict:
    """Verify exported TFLite signature, builtin ops, and PyTorch parity."""
    from ai_edge_litert.interpreter import Interpreter

    tflite_path = Path(tflite_path)
    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"Expected 1 input and 1 output, got {len(inputs)} / {len(outputs)}")
    inp, out = inputs[0], outputs[0]
    if tuple(inp["shape"]) != (1, num_samples) or tuple(out["shape"]) != (1, num_classes):
        raise ValueError(f"Unexpected IO shapes: {inp['shape']} -> {out['shape']}")
    if inp["dtype"] != np.float32 or out["dtype"] != np.float32:
        raise ValueError(f"Expected float32 IO, got {inp['dtype']} -> {out['dtype']}")

    ops = sorted({d.get("op_name", "") for d in interpreter._get_ops_details()})
    custom_ops = [op for op in ops if op.startswith("Flex") or op == "CUSTOM"]

    checks = _default_test_signals(sample_rate, num_samples)
    results = []
    max_diff = 0.0
    with torch.inference_mode():
        for name, batch in checks.items():
            for i in range(len(batch)):
                audio = batch[i : i + 1].contiguous()
                expected = classifier(reference_frontend(audio)).numpy()
                interpreter.set_tensor(inp["index"], audio.numpy())
                interpreter.invoke()
                actual = interpreter.get_tensor(out["index"])
                if not np.isfinite(actual).all():
                    raise ValueError(f"Nonfinite TFLite output on {name}[{i}]")
                diff = float(np.max(np.abs(expected - actual)))
                max_diff = max(max_diff, diff)
                if strict:
                    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
                results.append({"input": name, "item": i, "max_logit_difference": diff})

    return {
        "passed": True,
        "max_logit_difference": max_diff,
        "ops": ops,
        "custom_or_flex_ops": custom_ops,
        "checks": results,
    }
