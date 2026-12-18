from pathlib import Path

import pytest
import torch

from ru_kws.models.factory import build_model

ROOT = Path(__file__).resolve().parents[1]




def test_matched_attention():
    def model(mode):
        torch.manual_seed(42)
        return build_model({"model":{"name":"bcresnet_temporal","mode":mode}},8).eval()
    a = model("attention")
    n = model("narrow")
    for k,v in n.state_dict().items():
        torch.testing.assert_close(v,a.state_dict()[k])
    assert sum(p.numel() for p in a.parameters()) <= 320040
    x=torch.randn(2,1,40,301)
    y=a(x)
    assert y.shape==(2,8)
    y.square().sum().backward()
    assert a.mix.qkv.weight.grad.abs().sum()>0
    torch.nn.init.zeros_(a.mix.out.weight)
    torch.testing.assert_close(a(x),n(x))


def test_grid_and_relations(monkeypatch):
    pytest.importorskip("whisper")
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from temporal_study import align,relations,relation_loss
    x=torch.randn(2,256,1,301,requires_grad=True)
    for k in ["stride","average"]:
        assert align(x,k).shape==(2,150,256)
    align(x,"average").sum().backward()
    assert x.grad.min()>0
    f=align(x,"stride")
    assert relation_loss(f,relations(f.detach())).item()==0
    x.grad=None
    relation_loss(f,relations(torch.randn(2,150,768))).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
