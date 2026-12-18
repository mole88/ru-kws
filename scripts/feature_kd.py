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

ARMS = ("ce", "kd", "feature")


def feature_loss(x, target, projection):
    # Student output [B,256,1,301] at 10 ms. Whisper positions are centered at 0,20,...,2980 ms.
    source = x.float().squeeze(2)[..., :300:2].transpose(1, 2)
    projected = projection(source)
    if projected.shape != target.shape or target.requires_grad:
        raise ValueError("Check feature taps and frozen target")
    def center(v):
        return v - v.mean(1, keepdim=True)
    return 1 - F.cosine_similarity(center(projected), center(target.float()), dim=-1, eps=1e-5).mean()


def train_epoch(models, teacher, frontend, masks, projection, opts, scales, loader, device):
    start = time.monotonic()
    amp = device.type == "cuda"
    for m in models.values():
        m.train()
    totals = dict.fromkeys((*ARMS, "alignment"), 0.)
    count = 0
    taps = {}
    t = teacher.encoder.blocks[10].register_forward_hook(lambda m, x, out: taps.update(target=out))
    s = models["feature"].classifier[3].register_forward_hook(lambda m, x, out: taps.update(source=out))
    try:
        for i, (wave, y) in enumerate(loader, 1):
            wave, y = wave.to(device), y.to(device)
            with torch.no_grad(), torch.autocast(device.type, enabled=amp):
                soft = teacher(wave).float()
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
                loss = objective(logits, y, None, soft if name != "ce" else None)
                if name == "feature":
                    align = feature_loss(taps.pop("source"), taps.pop("target"), projection)
                    totals["alignment"] += align.item()*len(y)
                    loss = loss + 0.5*align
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
        s.remove()
        t.remove()
    return {k:v/count for k,v in totals.items()}


@torch.inference_mode()
def validate(models, frontend, val, labels, device):
    from ru_kws.evaluation.clips import classification_metrics
    for m in models.values():
        m.eval()
    n = len(labels)
    cm = {k:torch.zeros(n,n,dtype=torch.long) for k in models}
    losses = dict.fromkeys(models, 0.)
    for wave, y in val:
        x = frontend(wave.to(device))
        for k, model in models.items():
            logits = model(x).float().cpu()
            if not torch.isfinite(logits).all():
                raise FloatingPointError(k)
            losses[k] += F.cross_entropy(logits,y,reduction="sum").item()
            cm[k] += torch.bincount(y*n+logits.argmax(1), minlength=n*n).view(n,n)
    neg = [labels[c] for c in ("unknown","background")]
    pos = sorted(set(range(n))-set(neg))
    metrics = {}
    for k, matrix in cm.items():
        misses = int(matrix[pos][:,neg].sum())
        false = int(matrix[neg][:,pos].sum())
        wrong = int(matrix[pos][:,pos].sum()-matrix.diag()[pos].sum())
        metrics[k] = dict(loss=losses[k]/int(matrix.sum()), misses=misses, false=false, wrong=wrong,
                          errors=misses+false+wrong, macro_f1=classification_metrics(matrix,labels)["macro_f1"])
    return metrics


def train(a, cfg, identity, teacher, frontend, models):
    device, run, labels = a.device, a.run, identity["labels"]
    projection = nn.Linear(256,768,bias=False).to(device)
    opts, sched, scales = {}, {}, {}
    for k, model in models.items():
        params = list(model.parameters())
        if k == "feature":
            params += list(projection.parameters())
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
        lr = opts["ce"].param_groups[0]["lr"]
        print(f"Epoch {epoch}/{a.epochs} · lr {lr:.6f}")
        losses = train_epoch(models,teacher,frontend,masks,projection,opts,scales,train_loader,device)
        scores = validate(models,frontend,val,labels,device)
        for k,v in scores.items():
            sched[k].step()
            rank = (v["errors"],v["loss"])
            if k not in best or rank < best[k]["rank"]:
                best[k] = dict(format_version=1, config=cfg, epoch=epoch, labels=labels, rank=rank,
                               identity=identity, manifest_sha256=identity["manifests"], val_metrics=v,
                               model_state_dict=snapshot(models[k]))
            print(f"{k:8} · errors {v['errors']} · misses {v['misses']} · wrong {v['wrong']} · "
                  f"false {v['false']} · macro-F1 {v['macro_f1']:.2%} · selected {best[k]['epoch']}")
        history.append(dict(epoch=epoch, lr=lr, train_loss=losses, val=scores, seconds=time.monotonic()-start))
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
    a.run.mkdir(parents=True,exist_ok=True)
    teacher = load_teacher(a.whisper,len(labels))
    restore(teacher,delta["teacher_delta"])
    teacher.requires_grad_(False).eval().to(a.device)
    frontend = build_frontend(cfg).to(a.device).eval()
    seed_everything(cfg["seed"])
    initial = build_model(cfg,len(labels))
    if sum(p.numel() for p in initial.parameters()) != 320040:
        raise ValueError("Expected the original width-64 BC-ResNet")
    models = {k:copy.deepcopy(initial).to(a.device) for k in ARMS}
    print("Teacher epoch",delta["epoch"],"· three randomly initialized students · 320,040 parameters each")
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
            student = build_model(cfg,len(labels))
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
