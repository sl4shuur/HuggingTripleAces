"""All Lecture 2 runs (features come from Lecture 1). Runs already finished are skipped.

    python experiments.py --gpu 0 [--tasks c16 --encoders uni --models nnmil]
    python experiments.py --gpu 0 --dry_run
    python experiments.py --aggregate                                          # results/summary.csv
"""
import argparse
import gc
import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

TASKS = ["c16", "c17", "c17_stage"]
ENCODERS = ["resnet50", "uni"]
MODELS = ["mammoth_mean", "mammoth_max", "mammoth_abmil", "mammoth_transmil",     # MAMMOTH as a plug-in
          "caprmil", "nnmil", "nnrecipe_abmil", "restopomil", "restopomil_joint",
          "abmil", "transmil"]                                                    # baselines, for the shuffle test
SEEDS = [0, 1, 2]


def aggregate():
    rows = [json.load(open(f)) for f in glob.glob(f"{RESULTS}/runs/*.json")]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    keys = ["dry_run", "task", "encoder", "model"]
    cols = [c for c in df.columns if c.startswith(("test_", "shuffle")) or c in ("params_m", "minutes")]
    agg = df.groupby(keys)[cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = df.groupby(keys).size()
    agg = agg.reset_index()
    agg.to_csv(f"{RESULTS}/summary.csv", index=False)
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="0")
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

    import torch
    from train_l2 import FEATURES, TASKS as TASK_DEFS, train

    for task in args.tasks.split(","):
        for enc in args.encoders.split(","):
            if not os.path.isdir(f"{FEATURES}/{TASK_DEFS[task][0]}/{enc}"):
                continue
            for model in args.models.split(","):
                for seed in map(int, args.seeds.split(",")):
                    cfg = dict(task=task, encoder=enc, model=model, seed=seed)
                    if args.dry_run:
                        cfg.update(epochs=2, dry_run=True, name=f"dry_{task}_{enc}_{model}_s{seed}")
                    name = cfg.get("name") or f"{task}_{enc}_{model}_s{seed}"
                    if os.path.exists(f"{RESULTS}/runs/{name}.json"):
                        continue
                    try:
                        train(cfg)
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
    aggregate()


if __name__ == "__main__":
    main()
