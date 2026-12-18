from pathlib import Path

import torch
from torch import nn

from ru_kws.audio.frontend import build_frontend
from ru_kws.config import load_config
from ru_kws.export.tflite import AudioCommandModel, ExportableLogMelFrontend
from ru_kws.models.factory import build_model
from ru_kws.models.multiscale import ClassAttention


CONFIG = Path(__file__).resolve().parents[1] / "configs/multiscale.yaml"


def test_uniform_initial_attention_and_independent_class_focus():
    head = ClassAttention(1, 2)
    x = torch.tensor([[[[-1., 0., 1.]]]])
    with torch.no_grad():
        head.evidence.weight.fill_(1)
        head.evidence.bias.zero_()
        torch.testing.assert_close(head(x), head.evidence(x).mean((2, 3)))
        head.scores.weight[:, 0, 0, 0] = torch.tensor([20., -20.])
        torch.testing.assert_close(head(x), torch.tensor([[0.75, -0.75]]))


def test_multiscale_training_and_budget():
    cfg = load_config(CONFIG)
    model = build_model(cfg, 8)
    cfg["model"]["name"] = "bcresnet"
    control = build_model(cfg, 8)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in control.parameters()) == 320040
    sizes = []
    def record(module, inputs, output):
        sizes.append(tuple(output.shape))
    for path in (model.local_path, model.phrase_path):
        path.register_forward_hook(record)
    logits = model(torch.randn(2, 1, 40, 301))
    assert sizes == [(2, 64, 1, 150), (2, 192, 1, 150)]
    assert logits.shape == (2, 8)
    nn.functional.cross_entropy(logits, torch.tensor([1, 5])).backward()
    for layer in (model.local_path[1], model.phrase_path[1], model.classifier.scores):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_export_graph_and_waveform_parity():
    cfg = load_config(CONFIG)
    model = build_model(cfg, 8).eval()
    frontend = build_frontend(cfg).eval()
    wrapped = AudioCommandModel(ExportableLogMelFrontend(frontend), model).eval()
    noise = 0.01 * torch.randn(1, 48000)
    graph = torch.export.export(wrapped, (noise,)).module()
    with torch.no_grad():
        for audio in (noise, torch.zeros_like(noise)):
            torch.testing.assert_close(graph(audio), model(frontend(audio)), atol=1e-3, rtol=1e-3)
