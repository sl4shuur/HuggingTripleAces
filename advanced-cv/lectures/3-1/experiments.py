"""All training runs of Lecture 1 (VLM from scratch). Run from this folder:

    python experiments.py --list                     # what will be run, with the estimated GPU time
    python experiments.py --gpus 0                   # everything (finished runs are skipped)
    python experiments.py --gpus 0 --groups stages   # one group
    python experiments.py --gpus 0 --smoke           # a few steps per run into results_smoke/ (code check, ~10 min)
    python experiments.py --aggregate                # only rebuild results/summary.csv

Every run trains a VLM (frozen SigLIP 2 ViT-B/16-512 + new projector + SmolLM2-360M-Instruct) on Flickr30k captions
with train.py and writes results/runs/<name>*.{json,csv}; `aggregate` collects the json files into
results/summary.csv. The notebook only reads these files. The first run downloads the two backbones (~1.1 GB) and,
if they are not in ../../data/flickr30k yet, the Flickr30k images (4.4 GB).

Estimated time on one RTX 4090 (not measured; an RTX 5090 is ~1.5x faster), see `MINUTES` below:
11 runs, ~45 GPU-minutes in total. Group by group:
    stages  stage_a (projector only, 1 epoch), stage_ab (1 epoch a + 1 epoch b), stage_b (2 epochs of b)  ~15 min
    lr      projector learning rate 3e-4 and 5.12e-3 (stage_a has 1e-3)                                    ~6 min
    data    3k and 10k training images, the same number of steps as stage_a (29k)                          ~6 min
    tokens  pixel shuffle k=2 (256 tokens), k=8 (16 tokens), average pooling k=4 (64 tokens)              ~11 min
    labels  loss on every next token instead of the answer only                                            ~3 min
One "epoch" = 29,000 examples = 906 steps at batch 32.
"""
import argparse
import glob
import json
import os
import time
import traceback

import pandas as pd

from train import train

DATA_DIR = os.path.join("..", "..", "data")
EXPERIMENTS = {}
MINUTES = {}          # rough estimate per run (RTX 4090): training + ~1 min evaluation + ~0.5 min loading


def add(name, group, minutes, **config):
    assert name not in EXPERIMENTS, name
    EXPERIMENTS[name] = (group, {"name": name, **config})
    MINUTES[name] = minutes


# --- stages: what is trained, and in which order ---
add("stage_a", "stages", 3.5, stages=[["a", 1]], save_checkpoint=True)                # the baseline of all groups
add("stage_ab", "stages", 6.0, stages=[["a", 1], ["b", 1]], save_checkpoint=True)
add("stage_b", "stages", 6.5, stages=[["b", 2]])
# --- learning rate of the projector (stage a) ---
add("lr_mp_3e-4", "lr", 3.0, lr_mp=3e-4)
add("lr_mp_5e-3", "lr", 3.0, lr_mp=5.12e-3)                                          # the value of nanoVLM
# --- number of training images (the same number of steps) ---
add("data_3k", "data", 3.0, train_images=3000)
add("data_10k", "data", 3.0, train_images=10000)
# --- number of image tokens: pixel shuffle factor and average pooling ---
add("ps2", "tokens", 4.5, factor=2)                                                  # 256 tokens
add("ps8", "tokens", 2.5, factor=8)                                                  # 16 tokens
add("avgpool4", "tokens", 3.5, factor=4, projector="avgpool")                        # 64 tokens, mean of 4x4
# --- where the loss is computed ---
add("labels_all", "labels", 3.0, labels="all")

GROUPS = ["stages", "lr", "data", "tokens", "labels"]


def smoke_config(cfg):
    """A few steps and tiny evaluations: checks that every code path runs (the numbers mean nothing)."""
    return {**cfg, "stages": [[s, 0.005] for s, _ in cfg.get("stages", [["a", 1]])], "eval_every": 3,
            "val_images": 16, "test_images": 16, "gap_examples": 16, "n_samples": 4, "max_new_tokens": 8,
            "text_kl_captions": 8, "save_checkpoint": False}


def aggregate(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "runs", "*.json"))):
        if path.endswith("_samples.json"):
            continue
        with open(path) as f:
            row = json.load(f)
        row.pop("config", None)
        row["group"] = EXPERIMENTS[row["name"]][0] if row["name"] in EXPERIMENTS else "other"
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        df.insert(1, "group", df.pop("group"))
        df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)
        return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0", help="the GPU to use (runs are sequential)")
    parser.add_argument("--groups", default=None, help=f"comma-separated subset of {GROUPS}")
    parser.add_argument("--names", default=None, help="comma-separated run names")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-run finished runs")
    parser.add_argument("--aggregate", action="store_true", help="only rebuild results/summary.csv")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers (JPEG decoding + resize)")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus.split(",")[0]
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    results_dir = "results_smoke" if args.smoke else "results"
    if args.aggregate:
        aggregate(results_dir)
        return
    groups = args.groups.split(",") if args.groups else GROUPS
    names = args.names.split(",") if args.names else None
    todo = [(n, g, c) for n, (g, c) in EXPERIMENTS.items() if g in groups and (names is None or n in names)]
    if args.list:
        for n, g, c in todo:
            done = os.path.exists(os.path.join(results_dir, "runs", f"{n}.json"))
            print(f"{g:7s} {n:12s} ~{MINUTES[n]:4.1f} min {'(done)' if done else '      '} {c}")
        print(f"{len(todo)} runs, ~{sum(MINUTES[n] for n, _, _ in todo):.0f} GPU-minutes (RTX 4090 estimate)")
        return

    for name, group, cfg in todo:
        if not args.force and os.path.exists(os.path.join(results_dir, "runs", f"{name}.json")):
            continue
        cfg = {**cfg, "workers": args.workers}
        t0 = time.time()
        try:
            train(smoke_config(cfg) if args.smoke else cfg, DATA_DIR, results_dir)
            print(f"[gpu {args.gpus}] {name}: ok ({(time.time() - t0) / 60:.1f} min)", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"[gpu {args.gpus}] {name}: FAILED", flush=True)
    aggregate(results_dir)


if __name__ == "__main__":
    main()
