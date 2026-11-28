"""Train one MIL aggregator on pre-extracted patch features of one task.

One slide per step (batch size 1, bags have different sizes), Adam lr 2e-4, weight decay 1e-5 (the Camelyon+
benchmark setting), cosine schedule, model selection on a validation split of the training slides (never on test).
"""
import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

from lecture_utils import MANIFESTS, TASKS, set_seed, val_split
from mil_models import build_model

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES, RESULTS = os.path.join(HERE, "features"), os.path.join(HERE, "results")

DEFAULT = dict(task="c16", encoder="resnet50", model="abmil", seed=0, epochs=50, lr=2e-4, weight_decay=1e-5,
               val_fraction=0.1, track_attention=8, dry_run=False, max_patches=None, name=None)


def load_task(task, encoder, val_fraction=0.1, seed=0, dry_run=False):
    """Manifest rows of slides that have features, the bags (fp16, CPU) and the labels."""
    dataset, label, classes = TASKS[task]
    df = MANIFESTS[dataset]()
    df = df[[os.path.exists(f"{FEATURES}/{dataset}/{encoder}/{s}.h5") for s in df.slide]].reset_index(drop=True)
    if dry_run:                     # a handful of slides: train, select and test on the same ones (pipeline check only)
        df = pd.concat([df.assign(split=s) for s in ("train", "val", "test")], ignore_index=True)
    elif "val" not in set(df.split):
        df = val_split(df, val_fraction, seed, label=label, group="patient" if "patient" in df else None)
    bags = {}
    for s in df.slide.unique():
        with h5py.File(f"{FEATURES}/{dataset}/{encoder}/{s}.h5") as h:
            bags[s] = torch.from_numpy(h["features"][:])
    return df, bags, label, classes


def metrics(y, prob):
    pred = prob.argmax(1)
    C = prob.shape[1]
    try:
        auc = roc_auc_score(y, prob[:, 1]) if C == 2 else roc_auc_score(y, prob, multi_class="ovr", average="macro",
                                                                        labels=list(range(C)))
    except ValueError:              # a split with a single class (only possible in a dry run)
        auc = float("nan")
    return {"auc": auc, "acc": accuracy_score(y, pred), "bacc": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, average="macro", labels=list(range(C)), zero_division=0),
            "kappa": cohen_kappa_score(y, pred, labels=list(range(C)))}


@torch.no_grad()
def evaluate(model, df, bags, label, device):
    model.eval()
    probs, attn = [], {}
    for s in df.slide:
        out = model(bags[s].to(device, non_blocking=True).float())
        probs.append(out["logits"].float().softmax(-1).cpu().numpy())
        attn[s] = out["attn"].float().cpu().numpy()
    probs = np.stack(probs)
    return metrics(df[label].values, probs), probs, attn


def train(cfg):
    cfg = {**DEFAULT, **cfg}
    name = cfg["name"] or f"{cfg['task']}_{cfg['encoder']}_{cfg['model']}_s{cfg['seed']}"
    set_seed(cfg["seed"])
    device = "cuda"
    df, bags, label, classes = load_task(cfg["task"], cfg["encoder"], cfg["val_fraction"], cfg["seed"], cfg["dry_run"])
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    dim = next(iter(bags.values())).shape[1]
    model = build_model(cfg["model"], dim, len(classes)).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(tr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    # attention of a few fixed validation slides after every epoch: how much does it move? (ASMIL's JSD metric)
    tracked = list(va.slide[: cfg["track_attention"]])
    history, attn_hist, best, t0 = [], {s: [] for s in tracked}, None, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        if hasattr(model, "set_epoch"):                                          # CAR-MIL: warm-up, then regularize
            model.set_epoch(epoch, cfg["epochs"])
        order, losses = np.random.permutation(len(tr)), []
        for i in order:
            s, y = tr.slide[i], torch.tensor(int(tr[label][i]), device=device)
            h = bags[s].to(device, non_blocking=True).float()
            if cfg["max_patches"] and len(h) > cfg["max_patches"]:
                h = h[torch.randperm(len(h), device=device)[: cfg["max_patches"]]]
            out = model(h, y)
            loss = F.cross_entropy(out["logits"][None], y[None]) * out.get("bag_weight", 1.0) + out.get("loss", 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if hasattr(model, "update_anchor"):
                model.update_anchor()
            losses.append(loss.item())
        val, _, val_attn = evaluate(model, va, bags, label, device)
        for s in tracked:
            attn_hist[s].append(val_attn[s])
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()},
               "minutes": (time.time() - t0) / 60}
        history.append(row)
        score = (val["auc"] if not np.isnan(val["auc"]) else 0) + val["f1"]          # model selection: AUC + macro F1
        if getattr(model, "cf_on", True) and (best is None or score > best[0]):    # CAR-MIL: only after warm-up
            best = (score, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
        if epoch % 10 == 0 or epoch == cfg["epochs"]:
            print(f"[{name}] epoch {epoch:3d} | loss {row['train_loss']:.3f} | val auc {val['auc']:.3f} "
                  f"f1 {val['f1']:.3f} | {row['minutes']:.1f} min", flush=True)
    model.load_state_dict(best[2])
    test, probs, test_attn = evaluate(model, te, bags, label, device)
    summary = {**{k: v for k, v in cfg.items() if k != "name"}, "name": name, "best_epoch": best[1],
               "n_train": len(tr), "n_val": len(va), "n_test": len(te), "params_m": sum(p.numel() for p in model.parameters()
                                                                                   if p.requires_grad) / 1e6,
               "minutes": (time.time() - t0) / 60, **{f"test_{k}": v for k, v in test.items()}}
    os.makedirs(f"{RESULTS}/runs", exist_ok=True)
    pd.DataFrame(history).to_csv(f"{RESULTS}/runs/{name}.csv", index=False)
    json.dump(summary, open(f"{RESULTS}/runs/{name}.json", "w"), indent=1)
    np.savez_compressed(f"{RESULTS}/runs/{name}_attn.npz", test_slides=np.array(te.slide, dtype=str), test_probs=probs,
                        test_labels=te[label].values, **{f"test/{s}": a for s, a in test_attn.items()},
                        **{f"epochs/{s}": np.stack(a) for s, a in attn_hist.items() if a})
    print(f"[{name}] done in {summary['minutes']:.1f} min | best epoch {best[1]} | test auc {test['auc']:.3f} "
          f"acc {test['acc']:.3f} f1 {test['f1']:.3f}", flush=True)
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    for k, v in DEFAULT.items():
        p.add_argument(f"--{k}", type=type(v) if v is not None and not isinstance(v, bool) else str, default=v)
    a = vars(p.parse_args())
    a["dry_run"] = str(a["dry_run"]).lower() in ("1", "true")
    a["max_patches"] = int(a["max_patches"]) if a["max_patches"] not in (None, "None") else None
    train(a)
