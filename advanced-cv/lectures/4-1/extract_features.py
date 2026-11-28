"""Tissue segmentation + patching + patch features for every slide of a dataset, with all encoders in one pass.

    python extract_features.py --dataset camelyon16 --encoders resnet50,uni2h [--stream] [--slides a,b,c]

Every patch is read once and fed to all encoders. Outputs (per slide):
    features/<dataset>/<encoder>/<slide>.h5   features (N, D) float16, coords (N, 2) level-0 x, y
    features/<dataset>/meta/<slide>.npz       coords, patch size at level 0, thumbnail, tissue mask, tumour fraction
With --stream a slide is downloaded, processed and deleted (CAMELYON16 is 753 GB, CAMELYON17 2.97 TB).
"""
import argparse
import concurrent.futures as cf
import os
import time

import h5py
import numpy as np
import openslide
import requests
import torch

import wsi
from encoders import available_encoders, create_encoder, encode
from lecture_utils import DATA_DIR, MANIFESTS, annotation_path, slide_url

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(HERE, "features")
ENC_PX = 224


class Patches(torch.utils.data.Dataset):
    def __init__(self, path, coords, level, size):
        self.path, self.coords, self.level, self.size, self.slide = path, coords, level, size, None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.slide is None:                                               # one handle per worker process
            self.slide = openslide.OpenSlide(self.path)
        img = wsi.read_patch(self.slide, self.coords[i], self.level, self.size, ENC_PX)
        return torch.from_numpy(np.asarray(img).transpose(2, 0, 1).copy())


def download(url, path, parts=8, retries=30):
    """Parallel ranged download (S3 serves ~5 MB/s per connection). Each part is streamed to disk and resumed from
    the last byte written when the connection drops, so a slow network never restarts a part from scratch."""
    size = int(requests.head(url, timeout=60).headers["Content-Length"])
    chunk = -(-size // parts)
    with open(path + ".part", "wb") as f:
        f.truncate(size)

    def get(i):
        lo, hi = i * chunk, min(size, (i + 1) * chunk) - 1
        for attempt in range(retries):
            try:
                with requests.get(url, headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=(30, 120)) as r, \
                        open(path + ".part", "r+b") as f:
                    r.raise_for_status()
                    f.seek(lo)
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        lo += len(block)
                if lo > hi:
                    return
            except Exception:
                time.sleep(min(60, 5 * (attempt + 1)))
        raise RuntimeError(f"download failed: {url} bytes {lo}-{hi}")

    with cf.ThreadPoolExecutor(parts) as ex:
        list(ex.map(get, range(parts)))
    os.replace(path + ".part", path)


def process_slide(path, dataset, slide_id, models, batch_size=256, workers=16):
    slide = openslide.OpenSlide(path)
    thumb, ds = wsi.thumbnail(slide)
    mask = wsi.tissue_mask(thumb)
    coords, step0 = wsi.patch_grid(slide, mask, ds)
    level, size = wsi.read_plan(slide)
    xml = annotation_path(dataset, slide_id)
    tumor = wsi.patch_tumor_fraction(coords, step0, wsi.tumor_mask(xml, mask.shape, ds), ds) if xml else None
    os.makedirs(f"{FEATURES}/{dataset}/meta", exist_ok=True)
    np.savez_compressed(f"{FEATURES}/{dataset}/meta/{slide_id}.npz", coords=coords, step0=step0, thumb=thumb,
                        thumb_ds=ds, mask=mask, tumor=tumor if tumor is not None else np.zeros(0), mpp=wsi.slide_mpp(slide))

    loader = torch.utils.data.DataLoader(Patches(path, coords, level, size), batch_size=batch_size,
                                         num_workers=workers, pin_memory=True, persistent_workers=False)
    feats = {n: [] for n in models}
    for x in loader:
        for n, f in encode(models, x.cuda(non_blocking=True)).items():
            feats[n].append(f.half().cpu())
    for n, f in feats.items():
        os.makedirs(f"{FEATURES}/{dataset}/{n}", exist_ok=True)
        with h5py.File(f"{FEATURES}/{dataset}/{n}/{slide_id}.h5", "w") as h:
            h["features"] = torch.cat(f).numpy() if f else np.zeros((0, 1), np.float16)
            h["coords"] = coords
    return len(coords)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(MANIFESTS))
    p.add_argument("--encoders", default="resnet50,uni2h")
    p.add_argument("--slides", default=None, help="comma-separated slide ids (default: all in the manifest)")
    p.add_argument("--stream", action="store_true", help="download each slide from S3, then delete it")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--prefetch", type=int, default=3, help="slides downloaded ahead (each with 8 connections)")
    args = p.parse_args()

    names = available_encoders(args.encoders.split(","))
    models = {n: create_encoder(n)[0] for n in names}
    df = MANIFESTS[args.dataset]()
    slides = args.slides.split(",") if args.slides else list(df.slide)
    img_dir = f"{DATA_DIR}/{args.dataset}/images"
    os.makedirs(img_dir, exist_ok=True)
    todo = [s for s in slides if not all(os.path.exists(f"{FEATURES}/{args.dataset}/{n}/{s}.h5") for n in names)]
    if not args.stream:
        todo = [s for s in todo if os.path.exists(f"{img_dir}/{s}.tif") or print(f"[{s}] missing, skipped (use --stream)")]
    present = {s for s in todo if os.path.exists(f"{img_dir}/{s}.tif")}   # slides already on disk are kept

    def fetch(s):
        t0 = time.time()
        if s not in present:
            download(slide_url(args.dataset, s), f"{img_dir}/{s}.tif")
        return time.time() - t0

    # download the next slides while the GPU encodes the current one
    with cf.ThreadPoolExecutor(args.prefetch) as pool:
        futures = {s: pool.submit(fetch, s) for s in todo[:args.prefetch]}
        for i, s in enumerate(todo):
            if i + args.prefetch < len(todo):
                nxt = todo[i + args.prefetch]
                futures[nxt] = pool.submit(fetch, nxt)
            path = f"{img_dir}/{s}.tif"
            try:
                t_dl = futures.pop(s).result()
                t1 = time.time()
                n = process_slide(path, args.dataset, s, models, args.batch_size)
                print(f"[{i + 1}/{len(todo)}] {s}: {n} patches | download {t_dl:.0f}s, features {time.time() - t1:.0f}s",
                      flush=True)
            except Exception as e:
                print(f"[{i + 1}/{len(todo)}] {s}: FAILED {type(e).__name__}: {e}", flush=True)
            finally:
                if s not in present and os.path.exists(path):
                    os.remove(path)


if __name__ == "__main__":
    main()
