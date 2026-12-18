"""Test the feature-distillation projection and its gradients."""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]




def test_temporal_alignment_and_gradient(monkeypatch):
    pytest.importorskip("whisper")
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from feature_kd import feature_loss
    x = torch.randn(2, 256, 1, 301, requires_grad=True)
    projection = torch.nn.Linear(256, 768, bias=False)
    with torch.no_grad():
        target = projection(x[:, :, 0, :300:2].transpose(1, 2))
    assert abs(feature_loss(x, target, projection).item()) < 1e-5
    loss = feature_loss(x, target.roll(1, dims=1), projection)
    loss.backward()
    for grad in (x.grad, projection.weight.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert x.grad[..., 300].abs().sum() == 0
    assert x.grad[..., 1::2].abs().sum() == 0
