"""Whole-slide image (WSI) utilities: reading pyramids, tissue segmentation, patch grids, tumor annotations.

A WSI is a multi-resolution pyramid (level 0 = full resolution, ~0.25 um/px at "40x"). We follow the convention of
CLAM / TRIDENT / Camelyon+: non-overlapping 256x256 patches at 20x (~0.5 um/px), kept if they contain enough tissue.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
import openslide
from PIL import Image, ImageDraw

TARGET_MPP = 0.5          # "20x"
PATCH_PX = 256            # patch size at TARGET_MPP
THUMB_MPP = 16.0          # resolution of the thumbnail used for tissue segmentation (~32x smaller than 20x)


def slide_mpp(slide):
    """Microns per pixel at level 0. CAMELYON TIFFs store it as openslide.mpp-x; others only as a TIFF resolution."""
    props = slide.properties
    if openslide.PROPERTY_NAME_MPP_X in props:
        return float(props[openslide.PROPERTY_NAME_MPP_X])
    if props.get("tiff.ResolutionUnit") == "centimeter" and "tiff.XResolution" in props:
        return 1e4 / float(props["tiff.XResolution"])
    return 0.25                                                                     # assume 40x


def thumbnail(slide, mpp=THUMB_MPP):
    """RGB thumbnail at about `mpp` um/px, read from the closest pyramid level. Returns (image, downsample to level 0)."""
    ds = mpp / slide_mpp(slide)
    level = slide.get_best_level_for_downsample(ds)
    w, h = slide.level_dimensions[level]
    img = slide.read_region((0, 0), level, (w, h)).convert("RGB")
    size = (max(1, round(slide.dimensions[0] / ds)), max(1, round(slide.dimensions[1] / ds)))
    return np.asarray(img.resize(size, Image.BILINEAR)), ds


def tissue_mask(thumb, sat_min=None, min_area_px=64):
    """Tissue = saturated, not too dark pixels, then morphological cleanup. Background in H&E is white/grey (low
    saturation). The Otsu threshold on saturation is capped at 0.08: otherwise a dense, dark lymph node pushes it so
    high that the pale tissue around it (capsule, fat, where metastases often start) is lost."""
    from skimage import color, filters, morphology

    hsv = color.rgb2hsv(thumb)
    sat, val = hsv[..., 1], hsv[..., 2]
    thr = sat_min if sat_min is not None else float(np.clip(filters.threshold_otsu(sat), 0.04, 0.08))
    mask = (sat > thr) & (val > 0.15) & (thumb.min(-1) < 235)
    mask = morphology.closing(mask, morphology.disk(2))
    mask = morphology.remove_small_objects(mask, max_size=min_area_px)
    return morphology.remove_small_holes(mask, max_size=min_area_px * 4)


def patch_grid(slide, mask, mask_ds, patch_px=PATCH_PX, target_mpp=TARGET_MPP, min_tissue=0.25):
    """Level-0 (x, y) of all non-overlapping patches of `patch_px` px at `target_mpp` with >= `min_tissue` tissue."""
    step0 = patch_px * target_mpp / slide_mpp(slide)                                 # patch side in level-0 px
    W, H = slide.dimensions
    xs, ys = np.arange(0, W - step0 + 1, step0), np.arange(0, H - step0 + 1, step0)
    s = step0 / mask_ds                                                              # patch side in mask px
    coords = []
    for y in ys:
        for x in xs:
            x0, y0 = int(x / mask_ds), int(y / mask_ds)
            cell = mask[y0:y0 + max(1, int(math.ceil(s))), x0:x0 + max(1, int(math.ceil(s)))]
            if cell.size and cell.mean() >= min_tissue:
                coords.append((int(x), int(y)))
    return np.array(coords, dtype=np.int64).reshape(-1, 2), step0


def read_plan(slide, target_mpp=TARGET_MPP, patch_px=PATCH_PX):
    """Which pyramid level to read a patch from and how large the region is at that level (then resized)."""
    ds = target_mpp / slide_mpp(slide)
    level = slide.get_best_level_for_downsample(ds + 1e-3)
    size = int(round(patch_px * ds / slide.level_downsamples[level]))
    return level, size


def read_patch(slide, xy, level, size, out_px):
    img = slide.read_region((int(xy[0]), int(xy[1])), level, (size, size)).convert("RGB")
    return img if size == out_px else img.resize((out_px, out_px), Image.BILINEAR)


# ----------------------------------------------------------------------------------------------------------------------
# CAMELYON lesion annotations (ASAP XML): polygons in level-0 coordinates
# ----------------------------------------------------------------------------------------------------------------------
def read_asap_polygons(xml_path):
    """Returns [(group, [(x, y), ...]), ...]. In CAMELYON16, groups _0/_1 are tumor and _2 are non-tumor holes;
    in CAMELYON17, 'metastases' is tumor and 'normal' are holes."""
    polys = []
    for ann in ET.parse(xml_path).getroot().iter("Annotation"):
        pts = sorted(ann.iter("Coordinate"), key=lambda c: int(c.get("Order")))
        polys.append((ann.get("PartOfGroup"), [(float(c.get("X")), float(c.get("Y"))) for c in pts]))
    return polys


def tumor_mask(xml_path, shape, ds):
    """Rasterize the tumor annotation at the thumbnail resolution (holes cut out)."""
    img = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(img)
    polys = read_asap_polygons(xml_path)
    for fill, is_hole in ((1, False), (0, True)):
        for group, pts in polys:
            if (group in ("_2", "normal", "Exclusion")) == is_hole and len(pts) > 2:
                draw.polygon([(x / ds, y / ds) for x, y in pts], fill=fill)
    return np.asarray(img, dtype=bool)


def patch_tumor_fraction(coords, step0, tmask, ds):
    """Fraction of each patch covered by the tumor annotation (patch-level ground truth for localization)."""
    out = np.zeros(len(coords), dtype=np.float32)
    s = max(1, int(round(step0 / ds)))
    for i, (x, y) in enumerate(coords):
        cell = tmask[int(y / ds):int(y / ds) + s, int(x / ds):int(x / ds) + s]
        out[i] = cell.mean() if cell.size else 0.0
    return out
