import os
import random

import numpy as np
import pandas as pd
import torch

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
S3 = "https://camelyon-dataset.s3.us-west-2.amazonaws.com"          # AWS Open Data, anonymous access, CC0


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 95431):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------------------------------------------------
# Slide manifests: one row per slide with its label(s), split and source centre
# ----------------------------------------------------------------------------------------------------------------------
C17_CLASSES = ["negative", "itc", "micro", "macro"]
TASKS = {                       # task: (dataset, label column, class names)
    "c16": ("camelyon16", "label", ["normal", "tumor"]),
    "c17": ("camelyon17", "label", ["negative", "metastasis"]),
    "c17_stage": ("camelyon17", "stage", C17_CLASSES),
}


def _fetch(url, path):
    if not os.path.exists(path):
        import requests

        os.makedirs(os.path.dirname(path), exist_ok=True)
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        open(path, "wb").write(r.content)
    return path


def camelyon16_manifest(root=DATA_DIR):
    """CAMELYON16: 399 sentinel lymph node slides from 2 centres (Radboud, Utrecht). Official split: 270 training
    slides (normal_*, tumor_*) and 129 test slides (test_*). reference.csv has the type and the metastasis size."""
    ref = pd.read_csv(_fetch(f"{S3}/CAMELYON16/evaluation/reference.csv", f"{root}/camelyon16/reference.csv"))
    df = pd.DataFrame({"slide": ref.image.str.replace(".tif", ""), "label": (ref.type == "tumor").astype(int),
                       "size": ref["class"], "center": ref.center})
    df["split"] = np.where(df.slide.str.startswith("test"), "test", "train")
    return df


def camelyon17_manifest(root=DATA_DIR, test_centers=(3, 4)):
    """CAMELYON17: 5 centres x 20 patients x 5 lymph nodes = 500 labelled training slides (the 500 test slides have
    no public labels). Slide stage: negative / itc (isolated tumour cells, <= 0.2 mm) / micro (<= 2 mm) / macro.
    Split by centre, as in ASMIL: centres 0-2 for training, 3-4 as an out-of-distribution test set."""
    st = pd.read_csv(_fetch(f"{S3}/CAMELYON17/stages.csv", f"{root}/camelyon17/stages.csv"))
    st = st[st.patient.str.endswith(".tif")]
    df = pd.DataFrame({"slide": st.patient.str.replace(".tif", ""), "stage": st.stage.map(C17_CLASSES.index),
                       "center": st.center.astype(int)})
    df["label"] = (df.stage > 0).astype(int)
    df["patient"] = df.slide.str[:11]
    df["split"] = np.where(df.center.isin(test_centers), "test", "train")
    return df.reset_index(drop=True)


MANIFESTS = {"camelyon16": camelyon16_manifest, "camelyon17": camelyon17_manifest}


def slide_url(dataset, slide):
    return f"{S3}/{dataset.upper()}/images/{slide}.tif"


def annotation_path(dataset, slide, root=DATA_DIR):
    """Tumour annotation XML (CAMELYON only; fetched on first use, None if the slide has none)."""
    path = f"{root}/{dataset}/annotations/{slide}.xml"
    try:
        return _fetch(f"{S3}/{dataset.upper()}/annotations/{slide}.xml", path)
    except Exception:
        return None


def val_split(df, fraction=0.1, seed=0, label="label", group=None):
    """Stratified validation subset of the training slides (by patient if `group`), so test is never used."""
    rng = np.random.default_rng(seed)
    train = df[df.split == "train"]
    units = train.drop_duplicates(group) if group else train
    val_units = []
    for _, g in units.groupby(label):
        val_units += list(rng.choice(g[group] if group else g.slide, max(1, round(len(g) * fraction)), replace=False))
    is_val = train[group].isin(val_units) if group else train.slide.isin(val_units)
    df = df.copy()
    df.loc[is_val[is_val].index, "split"] = "val"
    return df
