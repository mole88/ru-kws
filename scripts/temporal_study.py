"""Paired from-scratch BC-ResNet experiments on the frozen command snapshot."""
import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import whisper

from whisper_kd import (build_frontend, build_model, build_specaugment, evaluate_network, input_rng,
                        load_checkpoint, load_teacher, make_loader, manifest_hash, objective,
                        read_labels, restore, save_checkpoint, seed_everything, sha, snapshot, write_json)
from ru_kws.training.engine import build_scheduler

from feature_kd import validate
from ru_kws.models.temporal_kd import TemporalAttention

# Architecture, teacher logits, feature weight, relation weight.
PLAN = {
    "stride": ("original", True, .5, 0.),
    "average": ("original", True, .5, 0.),
    "pooled": ("pooled", True, .5, 0.),
    "att_ce": ("attention", False, 0., 0.),
    "att_feat": ("attention", True, .5, 0.),
    "att_rel": ("attention", True, 0., 2.),
    "att_both": ("attention", True, .5, 2.),
    "narrow": ("narrow", True, .5, 0.),
}


def config_for(cfg, name):
    c = copy.deepcopy(cfg)
    mode = PLAN[name][0]
    if mode != "original":
        c["model"] = dict(name="bcresnet_temporal", mode=mode)
    return c


def align(x, name):
    x = x.float().squeeze(2)
    if name == "stride":
        x = x[..., :300:2]
    elif name == "average":
        x = F.avg_pool1d(x, 3, 2)
    assert x.shape[-1] == 150
    return x.transpose(1,2)


def center(x):
    return x - x.mean(1, keepdim=True)


def relations(x):
    v = F.normalize(center(x.float()), dim=-1, eps=1e-5)
    return v @ v.transpose(1, 2)


def relation_loss(x, target_gram):
    diff = (relations(x) - target_gram).square()
    b,t,_ = diff.shape
    return (diff.sum()-diff.diagonal(dim1=1,dim2=2).sum())/(b*t*(t-1))


@torch.no_grad()
def profile(model, frontend, device):
    counts = dict(conv=0, linear=0, attention=0)
    def count(m, inputs, y):
        if isinstance(m,nn.Conv2d):
            counts["conv"] += y.numel()*m.weight[0].numel()
        elif isinstance(m,nn.Linear):
            counts["linear"] += y.numel()*m.in_features
        elif isinstance(m,TemporalAttention):
            counts["attention"] += 2*y.shape[-1]**2*64
    hooks=[m.register_forward_hook(count) for m in model.modules()
           if isinstance(m,(nn.Conv2d,nn.Linear,TemporalAttention))]
    try:
        assert model.eval()(frontend(torch.zeros(1,48000,device=device))).shape == (1,8)
    finally:
        for h in hooks: h.remove()
    # ExportableLogMelFrontend: real/imag DFT at 257 bins followed by mel filters.
    fe = 301*(514*512+257*40)
    return dict(params=sum(p.numel() for p in model.parameters()),mac=sum(counts.values())+fe,
                frontend=fe,**counts)


def train_epoch(models, teacher, frontend, masks, projection, opts, scales, loader, device):
    start = time.monotonic()
    amp = device.type == "cuda"
    for m in models.values():
        m.train()
    totals = dict.fromkeys(tuple(models)+tuple(k+"_"+loss for k,(_,_,fw,rw) in PLAN.items() for loss,w in (("cos",fw),("rel",rw)) if w), 0.)
    count = 0
    taps = {}
    t = teacher.encoder.blocks[10].register_forward_hook(lambda m, x, out: taps.update(target=out))
    hooks = []
    for name,model in models.items():
        if name != "att_ce":
            tap = model.mix if hasattr(model, "mix") else model.classifier[3]
            hooks.append(tap.register_forward_hook(lambda m,x,out: taps.update(source=out)))
    try:
        for i, (wave, y) in enumerate(loader, 1):
            wave, y = wave.to(device), y.to(device)
            with torch.no_grad(), torch.autocast(device.type, enabled=amp):
                soft = teacher(wave).float()
            target = taps.pop("target").float()
            target_gram = relations(target)
            target_center = center(target)
            x = frontend(wave)
            if masks is not None:
                x = masks(x)
            rng = input_rng(device)
            for name, model in models.items():
                opt, scaler = opts[name], scales[name]
                opt.zero_grad(set_to_none=True)
                input_rng(device, rng)
                with torch.autocast(device.type, enabled=amp):
                    logits = model(x)
                _,use_kd,fw,rw = PLAN[name]
                loss = objective(logits,y,None,soft if use_kd else None)
                if fw or rw:
                    source = align(taps.pop("source"),name)
                if fw:
                    projected = projection[name](source)
                    cosine = 1-F.cosine_similarity(center(projected),target_center,dim=-1,eps=1e-5).mean()
                    totals[name+"_cos"] += cosine.item()*len(y)
                    loss = loss + fw*cosine
                if rw:
                    relation = relation_loss(source,target_gram)
                    totals[name+"_rel"] += relation.item()*len(y)
                    loss = loss + rw*relation
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} batch {i} has nonfinite loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 5.)
                scaler.step(opt)
                scaler.update()
                totals[name] += loss.item()*len(y)
            count += len(y)
            if i in (1, 25) or i % 100 == 0:
                eta = (time.monotonic()-start)*(len(loader)/i-1)/60
                print(f"{i}/{len(loader)} · validation in ~{eta:.1f} min")
    finally:
        for hook in hooks: hook.remove()
        t.remove()
    return {k:v/count for k,v in totals.items()}


def train(a, cfg, identity, teacher, frontend, models):
    device, run, labels = a.device, a.run, identity["labels"]
    projection = nn.ModuleDict()
    for k,m in models.items():
        if PLAN[k][2]:
            seed_everything(cfg["seed"]+1000)
            projection[k] = nn.Linear(m.c[-1],768,bias=False).to(device)
    opts, sched, scales = {}, {}, {}
    for k, model in models.items():
        params = list(model.parameters())
        if k in projection:
            params += list(projection[k].parameters())
        opts[k] = torch.optim.AdamW(params, lr=.001, weight_decay=.01)
        sched[k] = build_scheduler(opts[k],cfg["training"])[1]
        scales[k] = torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    last = run/"last.pt"
    objects = dict(models=models,optim=opts,scheduler=sched,scaler=scales)
    history, best = [], {}
    def publish():
        for k, item in best.items():
            save_checkpoint(run/(k+"_best.pt"),item)
        write_json(run/"history.json",history)
        write_json(run/"experiment.json",identity)

    if last.exists():
        saved = load_checkpoint(last)
        if saved["identity"] != identity:
            raise ValueError("Run settings changed. Use a new directory.")
        history, best = saved["history"], saved["best"]
        projection.load_state_dict(saved["projection"])
        for group, items in objects.items():
            for k, item in items.items():
                item.load_state_dict(saved[group][k])
        del saved
        publish()
        print("Restored epochs",len(history))
        if len(history) == a.epochs:
            return

    train_loader,val = [make_loader(a.data,s,labels,cfg) for s in ("train","val")]
    masks = build_specaugment(cfg)
    if masks is not None:
        masks.to(device)
    for epoch in range(len(history)+1,a.epochs+1):
        seed_everything(cfg["seed"]+epoch)
        start = time.monotonic()
        lr = opts["stride"].param_groups[0]["lr"]
        print(f"Epoch {epoch}/{a.epochs} · lr {lr:.6f}")
        losses = train_epoch(models,teacher,frontend,masks,projection,opts,scales,train_loader,device)
        scores = validate(models,frontend,val,labels,device)
        for k,v in scores.items():
            sched[k].step()
            rank = (v["errors"],v["loss"])
            if k not in best or rank < best[k]["rank"]:
                best[k] = dict(format_version=1, arm=k, config=config_for(cfg,k), epoch=epoch, labels=labels, rank=rank,
                               identity=identity, manifest_sha256=identity["manifests"], val_metrics=v,
                               model_state_dict=snapshot(models[k]))
            print(f"{k:8} · errors {v['errors']} · misses {v['misses']} · wrong {v['wrong']} · "
                  f"false {v['false']} · macro-F1 {v['macro_f1']:.2%} · selected {best[k]['epoch']}")
        history.append(dict(peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None,epoch=epoch, lr=lr, train_loss=losses, val=scores, seconds=time.monotonic()-start))
        states = {group:{k:item.state_dict() for k,item in items.items()} for group,items in objects.items()}
        save_checkpoint(last,dict(format_version=1,identity=identity,best=best,history=history,
                                  projection=projection.state_dict(),**states))
        publish()
        print(f"Saved · {history[-1]['seconds']/60:.1f} min · remaining ~"
              f"{(a.epochs-epoch)*sum(r['seconds'] for r in history)/len(history)/60:.0f} min")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","test"])
    for name in ("data","run","whisper","teacher","base"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--device",type=torch.device,default="cuda")
    parser.add_argument("--epochs",type=int,default=24)
    parser.add_argument("--batch",type=int,default=32)
    a = parser.parse_args()
    base,delta = load_checkpoint(a.base),load_checkpoint(a.teacher)
    labels = read_labels(a.data)
    hashes = {s:manifest_hash(a.data,s) for s in ("train","val","test")}
    prior = delta["identity"]
    if (hashes != prior["manifests"] or hashes != base["manifest_sha256"] or
        labels != delta["labels"] or labels != base["labels"] or prior["base"] != sha(a.base) or
        prior["whisper"] != whisper._MODELS["small"] or prior["worker"] != sha(Path(__file__).with_name("whisper_kd.py"))):
        raise ValueError("Teacher, control or split mismatch")
    cfg = copy.deepcopy(base["config"])
    cfg["training"].update(batch_size=a.batch,max_epochs=a.epochs,label_smoothing=0.,warmup_epochs=2,
                           learning_rate=.001,min_lr=.00001,grad_clip_norm=5.,weight_decay=.01)
    identity = dict(manifests=hashes,labels=labels,teacher=sha(a.teacher),base=prior["base"],config=cfg,
                    worker=sha(Path(__file__)),temperature=3.,alpha=.6,feature_weight=.5,block=11)
    identity.update(plan=PLAN, architecture=sha(Path(__file__).parents[1]/"src/ru_kws/models/temporal_kd.py"))
    a.run.mkdir(parents=True,exist_ok=True)
    teacher = load_teacher(a.whisper,len(labels))
    restore(teacher,delta["teacher_delta"])
    teacher.requires_grad_(False).eval().to(a.device)
    frontend = build_frontend(cfg).to(a.device).eval()
    seed_everything(cfg["seed"])
    models = {}
    resources = {}
    for k in PLAN:
        seed_everything(cfg["seed"])
        models[k] = build_model(config_for(cfg,k),len(labels)).to(a.device)
        resources[k] = profile(models[k],frontend,a.device)
        print(k,resources[k]["params"],"parameters ·",round(resources[k]["mac"]/1e6,2),"M MAC")
        if resources[k]["params"]>320040 or resources[k]["mac"]>resources["stride"]["mac"]:
            raise ValueError("Student exceeds baseline budget")
    write_json(a.run/"resources.json",resources)
    print("Teacher epoch",delta["epoch"],"· shared augmented batches")
    if a.stage == "train":
        train(a,cfg,identity,teacher,frontend,models)
        return
    saved = load_checkpoint(a.run/"last.pt")
    if saved["identity"] != identity or len(saved["history"]) != a.epochs:
        raise ValueError("Finish the training schedule before testing")
    for k, ck in dict(original=base,teacher=delta,**saved["best"]).items():
        if k == "teacher":
            net = teacher
        else:
            student = build_model(ck["config"],len(labels))
            student.load_state_dict(ck["model_state_dict"],strict=True)
            net = nn.Sequential(frontend,student.to(a.device)).eval()
        predictions = {}
        print(k)
        report = evaluate_network(net,a.data,ck["config"],labels,a.device,predictions_out=predictions)
        report.update(epoch=ck["epoch"],parameters=sum(p.numel() for p in net.parameters()))
        write_json(a.run/(k+"_test.json"),report)
        write_json(a.run/(k+"_predictions.json"),predictions)


if __name__ == "__main__":
    main()
