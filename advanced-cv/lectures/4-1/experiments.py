"""All experiments of the lecture. Runs already finished are skipped.

    python experiments.py --gpu 0 --extract camelyon16,camelyon17 --stream      # 1) patches + features (slow: download)
    python experiments.py --gpu 0                                              # 2) all MIL runs
    python experiments.py --gpu 0 --dry_run                                    # pipeline check on a few slides
    python experiments.py --aggregate                                          # results/summary.csv
"""
import argparse
import gc
import glob
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

TASKS = ["c16", "c17", "c17_stage"]
ENCODERS = ["resnet50", "uni2h"]
MODELS = ["mean", "max", "abmil", "gated_abmil", "clam_sb", "clam_mb", "dsmil", "transmil", "dtfd", "asmil", "carmil"]
SEEDS = [0, 1, 2]


def runs(tasks, encoders, models, seeds, dry_run):
    for task in tasks:
        for enc in encoders:
            for model in models:
                for seed in seeds:
                    cfg = dict(task=task, encoder=enc, model=model, seed=seed)
                    if dry_run:
                        cfg.update(epochs=3, dry_run=True, name=f"dry_{task}_{enc}_{model}_s{seed}")
                    yield cfg


def aggregate():
    rows = [json.load(open(f)) for f in glob.glob(f"{RESULTS}/runs/*.json")]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    keys = ["dry_run", "task", "encoder", "model"]
    metrics = [c for c in df.columns if c.startswith("test_")]
    agg = df.groupby(keys)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys).size()
    agg = agg.reset_index()
    agg.to_csv(f"{RESULTS}/summary.csv", index=False)
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="0")
    p.add_argument("--extract", default=None, help="datasets to extract features for, e.g. camelyon16,camelyon17")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--slides", default=None)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--encoders", default=",".join(ENCODERS))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--aggregate", action="store_true")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.aggregate:
        print(aggregate())
        return
    if args.extract:
        for ds in args.extract.split(","):
            cmd = [sys.executable, "extract_features.py", "--dataset", ds, "--encoders", args.encoders]
            cmd += ["--stream"] if args.stream else []
            cmd += ["--slides", args.slides] if args.slides else []
            subprocess.run(cmd, cwd=HERE, check=True)
        return

    import torch
    from train_mil import train
    from lecture_utils import TASKS as TASK_DEFS

    encoders = [e for e in args.encoders.split(",") if os.path.isdir(f"{HERE}/features") and
                any(os.path.isdir(f"{HERE}/features/{TASK_DEFS[t][0]}/{e}") for t in args.tasks.split(","))]
    for cfg in runs(args.tasks.split(","), encoders, args.models.split(","), [int(x) for x in args.seeds.split(",")],
                    args.dry_run):
        dataset = TASK_DEFS[cfg["task"]][0]
        if not os.path.isdir(f"{HERE}/features/{dataset}/{cfg['encoder']}"):
            continue
        name = cfg.get("name") or f"{cfg['task']}_{cfg['encoder']}_{cfg['model']}_s{cfg['seed']}"
        if os.path.exists(f"{RESULTS}/runs/{name}.json"):
            continue
        try:
            train(cfg)
        except Exception as e:
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    aggregate()


if __name__ == "__main__":
    main()
