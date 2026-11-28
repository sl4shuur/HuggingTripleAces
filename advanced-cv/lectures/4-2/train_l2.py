"""Train one Lecture 2 model on the patch features extracted in Lecture 1 (`../4-1/features`).

Three training recipes, each the one its paper prescribes:
    standard    Lecture 1 / Camelyon+: one slide per step, Adam lr 2e-4, wd 1e-5, cosine, 50 epochs, best val AUC + F1
                (MAMMOTH plug-ins, CAPRMIL and the Lecture 1 baselines -> numbers comparable with Lecture 1)
    nnmil       nnMIL: sub-bags of M = median/2 random patches, class-balanced mini-batches of 32, AdamW lr 3e-4,
                wd 1e-4, 5 warm-up epochs + cosine, 100 epochs, last checkpoint, full bag at test time
    restopo     ResTopoMIL: stage 1 = statistical stream (10 epochs), stage 2 = frozen anchor + topological residual
                with the shuffle loss (30 epochs); Lookahead(Adam) lr 2e-4, wd 1e-4, cosine per stage
After training every model is also tested with shuffled patch positions (fraction p of the patches swap places;
features and coordinates are kept, only which feature sits where changes): the "spatial blindness" test.
"""
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "4-1"))
from lecture_utils import MANIFESTS, TASKS, set_seed, val_split  # noqa: E402
from train_mil import FEATURES, metrics  # noqa: E402
from l2_models import build_model, knn_graph  # noqa: E402

RESULTS = os.path.join(HERE, "results")
SHUFFLE = (0.25, 0.5, 1.0)
DEFAULT = dict(task="c16", encoder="uni", model="mammoth_abmil", seed=0, epochs=None, dry_run=False, name=None)


def recipe(model):
    return "nnmil" if model.startswith("nn") else "restopo" if model.startswith("restopo") else "standard"


def load_task(task, encoder, seed=0, dry_run=False, val_fraction=0.1):
    """Like Lecture 1, plus the patch coordinates."""
    dataset, label, classes = TASKS[task]
    df = MANIFESTS[dataset]()
    df = df[[os.path.exists(f"{FEATURES}/{dataset}/{encoder}/{s}.h5") for s in df.slide]].reset_index(drop=True)
    if dry_run:
        df = df.groupby(label).head(3)
        df = pd.concat([df.assign(split=s) for s in ("train", "val", "test")], ignore_index=True)
    elif "val" not in set(df.split):
        df = val_split(df, val_fraction, seed, label=label, group="patient" if "patient" in df else None)
    bags, coords = {}, {}
    for s in df.slide.unique():
        with h5py.File(f"{FEATURES}/{dataset}/{encoder}/{s}.h5") as h:
            bags[s], coords[s] = torch.from_numpy(h["features"][:]), torch.from_numpy(h["coords"][:].astype(np.int64))
    return df, bags, coords, label, classes


def partial_shuffle(n, frac, gen, device):
    """Index permutation that moves a random fraction `frac` of the n positions among themselves."""
    idx = torch.arange(n, device=device)
    sel = torch.randperm(n, generator=gen)[: int(round(frac * n))].to(device)
    idx[sel] = sel[torch.randperm(len(sel), generator=gen).to(device)]
    return idx


class Lookahead:
    """Lookahead (Zhang et al., 2019) around a base optimizer: every k steps, slow <- slow + alpha (fast - slow)."""

    def __init__(self, base, k=5, alpha=0.5):
        self.base, self.k, self.alpha, self.n = base, k, alpha, 0
        self.param_groups = base.param_groups
        self.slow = [[p.detach().clone() for p in g["params"]] for g in base.param_groups]

    def zero_grad(self, set_to_none=True):
        self.base.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        self.base.step()
        self.n += 1
        if self.n % self.k == 0:
            for g, slow in zip(self.param_groups, self.slow):
                for p, q in zip(g["params"], slow):
                    q += self.alpha * (p - q)
                    p.copy_(q)


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = "cuda"
        self.df, self.bags, self.coords, self.label, self.classes = load_task(cfg["task"], cfg["encoder"], cfg["seed"],
                                                                              cfg["dry_run"])
        self.tr, self.va, self.te = (self.df[self.df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
        self.dim = next(iter(self.bags.values())).shape[1]
        self.model = build_model(cfg["model"], self.dim, len(self.classes)).to(self.device)
        self.spatial = cfg["model"].startswith("restopo")
        self.graphs = {}

    # ------------------------------------------------------------------------------------------------------------------
    def graph(self, s):
        if s not in self.graphs:
            self.graphs[s] = knn_graph(self.coords[s].to(self.device)).cpu()
        return self.graphs[s].to(self.device)

    def forward(self, s, h=None, y=None):
        h = self.bags[s].to(self.device, non_blocking=True).float() if h is None else h
        return self.model(h, y, A=self.graph(s)) if self.spatial else self.model(h, y)

    @torch.no_grad()
    def evaluate(self, df, shuffle=0.0, seed=0):
        self.model.eval()
        gen = torch.Generator().manual_seed(seed)
        probs, attn, unc = [], {}, []
        for s in df.slide:
            h = self.bags[s].to(self.device, non_blocking=True).float()
            if shuffle:
                h = h[partial_shuffle(len(h), shuffle, gen, self.device)]
            out = self.forward(s, h)
            probs.append(out["logits"].float().softmax(-1).cpu().numpy())
            attn[s] = out["attn"].float().cpu().numpy()
            if "uncertainty" in out:
                unc.append({k: float(v) for k, v in out["uncertainty"].items()})
        probs = np.stack(probs)
        return metrics(df[self.label].values, probs), probs, attn, unc

    def step_loss(self, s, y, max_patches=None):
        h = self.bags[s].to(self.device, non_blocking=True).float()
        if max_patches and len(h) > max_patches:
            h = h[torch.randperm(len(h), device=self.device)[:max_patches]]
        out = self.forward(s, h, y)
        return F.cross_entropy(out["logits"][None], y[None]) * out.get("bag_weight", 1.0) + out.get("loss", 0.0)

    def validate(self, history, epoch, losses, t0, select=True):
        val, *_ = self.evaluate(self.va)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()},
                        "minutes": (time.time() - t0) / 60})
        score = (val["auc"] if not np.isnan(val["auc"]) else 0) + val["f1"]
        if select and (self.best is None or score > self.best[0]):
            self.best = (score, epoch, {k: v.detach().clone() for k, v in self.model.state_dict().items()})
        if epoch % 10 == 0:
            print(f"[{self.name}] epoch {epoch:3d} | loss {history[-1]['train_loss']:.3f} | val auc {val['auc']:.3f} "
                  f"f1 {val['f1']:.3f} | {history[-1]['minutes']:.1f} min", flush=True)

    # ------------------------------------------------------------------------------------------------------------------
    def train_standard(self, epochs, params=None, lr=2e-4, wd=1e-5, select=True, start=0, opt_cls=None):
        params = [p for p in (params or self.model.parameters()) if p.requires_grad]
        opt = (opt_cls or (lambda ps: torch.optim.Adam(ps, lr=lr, weight_decay=wd)))(params)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(getattr(opt, "base", opt), epochs * len(self.tr))
        for epoch in range(start + 1, start + epochs + 1):
            self.model.train()
            losses = []
            for i in np.random.permutation(len(self.tr)):
                y = torch.tensor(int(self.tr[self.label][i]), device=self.device)
                loss = self.step_loss(self.tr.slide[i], y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
            self.validate(self.history, epoch, losses, self.t0, select)

    def train_nnmil(self, epochs, batch=32, lr=3e-4, wd=1e-4, warmup=5):
        y_all = self.tr[self.label].values
        M = max(1, int(0.5 * np.median([len(self.bags[s]) for s in self.tr.slide])))    # nnMIL's rule
        per_class = max(1, batch // len(self.classes))
        n_batches = max(1, min(np.bincount(y_all, minlength=len(self.classes))) // per_class)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        total, warm = epochs * n_batches, warmup * n_batches
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                                  0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, total - warm))))
        rng = np.random.default_rng(self.cfg["seed"])
        for epoch in range(1, epochs + 1):
            self.model.train()
            pools = {c: rng.permutation(np.where(y_all == c)[0]) for c in range(len(self.classes))}
            losses = []
            for b in range(n_batches):                                            # class-balanced batches
                idx = np.concatenate([pools[c][b * per_class:(b + 1) * per_class] for c in pools])
                loss = 0.0
                for i in idx:
                    y = torch.tensor(int(y_all[i]), device=self.device)
                    loss = loss + self.step_loss(self.tr.slide[i], y, max_patches=M) / len(idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
            self.validate(self.history, epoch, losses, self.t0, select=False)
        self.best = (None, epochs, {k: v.detach().clone() for k, v in self.model.state_dict().items()})
        return M

    def train_restopo(self, e1=10, e2=30):
        m = self.model
        rng = np.random.default_rng(self.cfg["seed"])
        sample = np.concatenate([self.bags[s][rng.choice(len(self.bags[s]), min(200, len(self.bags[s])), replace=False)]
                                 .float().numpy() for s in self.tr.slide])
        m.init_codebook(sample, self.cfg["seed"])
        la = lambda ps: Lookahead(torch.optim.Adam(ps, lr=2e-4, weight_decay=1e-4))  # noqa: E731
        stat = [m.codebook, m.log_tau, *m.stat_mlp.parameters()]
        if self.cfg["model"] == "restopomil_joint":                              # ablation: both streams at once
            m.stage = "joint"
            self.train_standard(e1 + e2, opt_cls=la)
            return
        m.stage = "stat"
        self.train_standard(e1, params=stat, select=False, opt_cls=la)
        m.stage = "topo"
        for p in stat:
            p.requires_grad_(False)
        self.best = None
        self.train_standard(e2, params=[p for p in m.parameters() if p.requires_grad], start=e1, opt_cls=la)

    # ------------------------------------------------------------------------------------------------------------------
    def run(self):
        cfg = self.cfg
        self.name = cfg["name"] or f"{cfg['task']}_{cfg['encoder']}_{cfg['model']}_s{cfg['seed']}"
        self.history, self.best, self.t0 = [], None, time.time()
        r, extra = recipe(cfg["model"]), {}
        if r == "standard":
            self.train_standard(cfg["epochs"] or 50)
        elif r == "nnmil":
            extra["sub_bag"] = self.train_nnmil(cfg["epochs"] or 100)
        else:
            self.train_restopo(*((1, 2) if cfg["epochs"] else (10, 30)))
        self.model.load_state_dict(self.best[2])
        test, probs, attn, unc = self.evaluate(self.te)
        shuffled = {p: self.evaluate(self.te, shuffle=p, seed=cfg["seed"]) for p in SHUFFLE}
        summary = {**{k: v for k, v in cfg.items() if k != "name"}, "name": self.name, "recipe": r,
                   "best_epoch": self.best[1], "n_train": len(self.tr), "n_val": len(self.va), "n_test": len(self.te),
                   "params_m": sum(p.numel() for p in self.model.parameters()) / 1e6,
                   "minutes": (time.time() - self.t0) / 60, **extra, **{f"test_{k}": v for k, v in test.items()},
                   **{f"shuffle{p}_{k}": shuffled[p][0][k] for p in SHUFFLE for k in ("auc", "acc", "f1")},
                   **{f"shuffle{p}_prob_change": float(np.abs(shuffled[p][1] - probs).max(1).mean()) for p in SHUFFLE}}
        os.makedirs(f"{RESULTS}/runs", exist_ok=True)
        pd.DataFrame(self.history).to_csv(f"{RESULTS}/runs/{self.name}.csv", index=False)
        json.dump(summary, open(f"{RESULTS}/runs/{self.name}.json", "w"), indent=1)
        np.savez_compressed(f"{RESULTS}/runs/{self.name}_attn.npz", test_slides=np.array(self.te.slide, dtype=str),
                            test_probs=probs, test_labels=self.te[self.label].values,
                            **{f"test/{s}": a for s, a in attn.items()},
                            **{f"shuffle{p}_probs": shuffled[p][1] for p in SHUFFLE},
                            **({f"unc_{k}": np.array([u[k] for u in unc]) for k in unc[0]} if unc else {}))
        print(f"[{self.name}] done in {summary['minutes']:.1f} min | best epoch {self.best[1]} | test auc "
              f"{test['auc']:.3f} f1 {test['f1']:.3f} | shuffled auc {shuffled[1.0][0]['auc']:.3f}", flush=True)
        return summary


def train(cfg):
    cfg = {**DEFAULT, **cfg}
    set_seed(cfg["seed"])
    return Runner(cfg).run()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    for k, v in DEFAULT.items():
        p.add_argument(f"--{k}", default=v, type=int if k in ("seed", "epochs") else str)
    a = vars(p.parse_args())
    a["dry_run"] = str(a["dry_run"]).lower() in ("1", "true")
    train(a)
