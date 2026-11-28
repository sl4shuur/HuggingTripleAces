"""All training runs of Lecture 2 (the connector benchmark). Run from this folder:

    python experiments.py --list                     # what will be run, with the estimated GPU time
    python experiments.py --gpus 0                   # everything (finished runs are skipped)
    python experiments.py --gpus 0 --groups connectors
    python experiments.py --gpus 0 --smoke           # a few steps per run into results_smoke/ (code check, ~10 min)
    python experiments.py --aggregate                # only rebuild results/summary.csv

Every run trains ONE connector between the frozen SigLIP 2 ViT-B/16-512 and the frozen SmolLM2-360M-Instruct on
Flickr30k captions with train.py (the protocol of stage "a" of Lecture 1 of this module: 1 epoch = 29,000 examples
= 906 steps at batch 32, the same data order, schedule and evaluation for every connector) and writes
results/runs/<name>*.{json,csv}; `aggregate` collects the json files into results/summary.csv. The notebook only
reads these files. The first run downloads the two backbones (~1.1 GB) and, if they are not in ../../data/flickr30k
yet, the Flickr30k images (4.4 GB).

Estimated time on one RTX 4090 (not measured; an RTX 5090 is ~1.5x faster), see `MINUTES` below:
11 runs, ~37 GPU-minutes in total (the budget of the lecture is ~45). Group by group:
    connectors  projection (pixel shuffle 4 + MLP, 64 tokens), xattn (gated, after every 4th layer: 8 blocks),
                resampler (64 latents + linear), patch32 (no ViT: 32 x 32 pixel patches -> linear, 256 tokens),
                patch64 (no ViT, 64 x 64 patches: the same 8 x 8 grid of 64 tokens as projection)       ~16 min
    seeds       projection, xattn, resampler with two more seeds (is a difference larger than the noise?) ~21 min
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


# --- one connector per run, the same frozen ViT and LLM, the same data and number of steps ---
add("projection", "connectors", 3.5, connector="projection", factor=4, projector="mlp")
add("xattn", "connectors", 3.5, connector="xattn", every=4)
add("resampler", "connectors", 3.5, connector="resampler", n_latents=64, resampler_depth=2)
add("patch32", "connectors", 3.0, connector="patch", patch=32)
add("patch64", "connectors", 2.5, connector="patch", patch=64)
# --- noise: the three connectors with a vision encoder, two more seeds (init of the connector + data order) ---
for i, seed in enumerate((1, 2), start=1):
    add(f"projection_seed{i}", "seeds", 3.5, connector="projection", factor=4, projector="mlp", seed=seed)
    add(f"xattn_seed{i}", "seeds", 3.5, connector="xattn", every=4, seed=seed)
    add(f"resampler_seed{i}", "seeds", 3.5, connector="resampler", n_latents=64, resampler_depth=2, seed=seed)

GROUPS = ["connectors", "seeds"]


def smoke_config(cfg):
    """A few steps and tiny evaluations: checks that every code path runs (the numbers mean nothing)."""
    return {**cfg, "stages": [[s, 0.005] for s, _ in cfg.get("stages", [["a", 1]])], "eval_every": 3,
            "val_images": 16, "test_images": 16, "gap_examples": 16, "n_samples": 4, "max_new_tokens": 8,
            "prefill_reps": 2, "save_checkpoint": False}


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
            print(f"{g:10s} {n:18s} ~{MINUTES[n]:4.1f} min {'(done)' if done else '      '} {c}")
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
