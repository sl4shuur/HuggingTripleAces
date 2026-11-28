"""Resolution as a token budget (Module_3/Lecture_2/vlm_architectures.ipynb): how many visual tokens an image of a
given size becomes in different VLMs, and the positions of these tokens on the LLM side (M-RoPE).

The counters re-implement the preprocessing code of the models (no weights needed):
* `qwen2vl_smart_resize`, `qwen2vl_tokens`   -- Qwen2-VL / Qwen2.5-VL (`smart_resize` of transformers);
* `internvl_grid`, `internvl_tokens`         -- InternVL 1.5+ dynamic tiling (`dynamic_preprocess`);
* `llava_next_grid`, `llava_next_tokens`     -- LLaVA-NeXT AnyRes (`select_best_resolution` + unpadding);
* `gemma4_budget_resize`                     -- Gemma 4 token budget (Algorithm 1 of the Gemma 4 report);
* `mrope_positions`, `mrope_cos_sin`         -- 3D positions (t, h, w) of Qwen2-VL, rotary tables for our decoder.
"""
import math

import torch


# ----------------------------------------------------------------------------------------------------------------------
# Sequence length, KV cache
# ----------------------------------------------------------------------------------------------------------------------
def causal_pairs(T):
    """(query, key) pairs j <= i that causal attention computes for T positions."""
    return T * (T + 1) // 2


def kv_bytes_per_position(n_layers, n_kv_heads, d_head, bytes_per_number=2):
    """2 (key and value) * layers * KV heads * head width numbers, 16 bit each by default."""
    return 2 * n_layers * n_kv_heads * d_head * bytes_per_number


# ----------------------------------------------------------------------------------------------------------------------
# Fixed resolution
# ----------------------------------------------------------------------------------------------------------------------
def fixed_tokens(resolution, patch, merge=1):
    """A square image resized to `resolution`: (resolution / patch)^2 / merge^2 tokens (LLaVA-1.5: 336/14 -> 576;
    PaliGemma: 224/448/896 with patch 14 -> 256/1024/4096; nanoVLM / SmolVLM: 512/16 with merge 4 -> 64)."""
    return (resolution // patch) ** 2 // merge ** 2


# ----------------------------------------------------------------------------------------------------------------------
# Qwen2-VL: native resolution, sides rounded to a multiple of patch * merge
# ----------------------------------------------------------------------------------------------------------------------
QWEN2VL_MAX_PIXELS = 12845056           # max_pixels of the preprocessor_config.json of Qwen2-VL-2B/7B-Instruct


def qwen2vl_smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=QWEN2VL_MAX_PIXELS):
    """The same rule as `smart_resize` in transformers (models/qwen2_vl/image_processing_qwen2_vl.py)."""
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def qwen2vl_tokens(h, w, p=14, m=2, min_pixels=56 * 56, max_pixels=QWEN2VL_MAX_PIXELS):
    """Visual tokens of one image in Qwen2-VL, WITHOUT the two service tokens <|vision_start|>, <|vision_end|>."""
    hb, wb = qwen2vl_smart_resize(h, w, p * m, min_pixels, max_pixels)
    return (hb // p) * (wb // p) // (m * m)


# ----------------------------------------------------------------------------------------------------------------------
# InternVL: tiles of 448 + a thumbnail, pixel shuffle 2 x 2 -> 256 tokens per tile
# ----------------------------------------------------------------------------------------------------------------------
def internvl_grid(h, w, image_size=448, min_num=1, max_num=12):
    """(columns, rows) chosen by InternVL's `dynamic_preprocess` (the same rule as `get_optimal_tiled_canvas` of the
    GotOcr2 image processor in transformers): the closest aspect ratio among grids with min_num <= a*b <= max_num; on a
    tie the larger grid, if the image area exceeds half of the grid area."""
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda r: r[0] * r[1])
    aspect, area = w / h, w * h
    best, best_diff = (1, 1), float("inf")
    for i, j in ratios:
        diff = abs(aspect - i / j)
        if diff < best_diff:
            best, best_diff = (i, j), diff
        elif diff == best_diff and area > 0.5 * image_size * image_size * i * j:
            best = (i, j)
    return best


def internvl_tokens(h, w, image_size=448, max_num=12, tokens_per_tile=256, thumbnail=True):
    a, b = internvl_grid(h, w, image_size, 1, max_num)
    n = a * b + (1 if thumbnail and a * b > 1 else 0)
    return n * tokens_per_tile


# ----------------------------------------------------------------------------------------------------------------------
# LLaVA-NeXT (AnyRes): a grid of 336 tiles + the base image; the real count removes padding and adds newline tokens
# ----------------------------------------------------------------------------------------------------------------------
LLAVA_NEXT_PINPOINTS = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]   # (height, width), llava-v1.6


def llava_next_grid(h, w, pinpoints=LLAVA_NEXT_PINPOINTS):
    """`select_best_resolution` of transformers: the canvas that keeps most of the original pixels, then wastes least.
    Returns (height, width) of the canvas."""
    best, best_eff, best_waste = None, 0, float("inf")
    for H, W in pinpoints:
        s = min(W / w, H / h)
        eff = min(int(w * s) * int(h * s), w * h)
        waste = H * W - eff
        if eff > best_eff or (eff == best_eff and waste < best_waste):
            best, best_eff, best_waste = (H, W), eff, waste
    return best


def llava_next_tokens(h, w, tile=336, patch=14, pinpoints=LLAVA_NEXT_PINPOINTS, exact=True):
    """exact=False: (tiles + 1) * 576, the simple count. exact=True: as the LLaVA-NeXT processor of transformers counts
    the <image> tokens: the 576 tokens of the base image + the tile features WITHOUT the padding rows/columns that
    the aspect-preserving resize added + one "newline" token per row of features."""
    H, W = llava_next_grid(h, w, pinpoints)
    per_side = tile // patch                                                     # 24
    base = per_side * per_side                                                   # 576
    if not exact:
        return (H // tile) * (W // tile) * base + base
    cur_h, cur_w = per_side * (H // tile), per_side * (W // tile)
    if w / h > cur_w / cur_h:
        new_h = int(round(h * (cur_w / w), 7))
        cur_h -= 2 * ((cur_h - new_h) // 2)
    else:
        new_w = int(round(w * (cur_h / h), 7))
        cur_w -= 2 * ((cur_w - new_w) // 2)
    return cur_h * cur_w + cur_h + base


# ----------------------------------------------------------------------------------------------------------------------
# Gemma 4: a budget of tokens chosen by the user
# ----------------------------------------------------------------------------------------------------------------------
def gemma4_budget_resize(h, w, n_max, p=16, k=3):
    """Aspect-preserving resize so that, after patch p and k x k pooling, at most n_max tokens remain.
    -> (height, width, tokens). Algorithm 1 of the Gemma 4 report (its Figure 2 example: 572 x 1024, n_max = 10
    -> 96 x 192, 8 tokens)."""
    s = math.sqrt(n_max * (p * k) ** 2 / (h * w))
    th, tw = max(1, math.floor(h * s / (p * k))), max(1, math.floor(w * s / (p * k)))
    return th * p * k, tw * p * k, th * tw


def token_table(h, w):
    """Visual tokens of one h x w image in the LLM sequence for the schemes discussed in the lecture."""
    hq, wq = qwen2vl_smart_resize(h, w)
    hq2, wq2 = qwen2vl_smart_resize(h, w, max_pixels=1280 * 28 * 28)
    a, b = internvl_grid(h, w)
    H, W = llava_next_grid(h, w)
    rows = [
        ("LLaVA-1.5: fixed 336, patch 14", "resized to 336 x 336", fixed_tokens(336, 14)),
        ("LLaVA-NeXT: AnyRes, tiles 336 (tiles + base)", f"{W // 336} x {H // 336} tiles + base",
         llava_next_tokens(h, w, exact=False)),
        ("LLaVA-NeXT: as its processor counts (unpad + newlines)", f"{W // 336} x {H // 336} tiles + base",
         llava_next_tokens(h, w, exact=True)),
        ("InternVL 1.5: tiles 448, pixel shuffle 2x2, n_max = 12",
         f"{a} x {b} tiles" + (" + thumbnail" if a * b > 1 else ""),
         internvl_tokens(h, w)),
        ("Qwen2-VL: native, merge 2x2 (without the 2 start / end tokens)", f"{hq} x {wq}", qwen2vl_tokens(h, w)),
        ("Qwen2-VL, max_pixels = 1280 * 28^2", f"{hq2} x {wq2}", qwen2vl_tokens(h, w, max_pixels=1280 * 28 * 28)),
        ("Gemma 4, budget 280", "%d x %d" % gemma4_budget_resize(h, w, 280)[:2], gemma4_budget_resize(h, w, 280)[2]),
        ("Gemma 4, budget 1120", "%d x %d" % gemma4_budget_resize(h, w, 1120)[:2], gemma4_budget_resize(h, w, 1120)[2]),
        ("PaliGemma-896", "resized to 896 x 896", fixed_tokens(896, 14)),
        ("nanoVLM / SmolVLM tile: 512, patch 16, pixel shuffle 4x4", "resized to 512 x 512", fixed_tokens(512, 16, 4)),
        ("BLIP-2: Q-Former", "224 x 224, 32 queries", 32),
    ]
    return [{"scheme": s, "grid / size": g, "visual tokens in the LLM": n} for s, g, n in rows]


# ----------------------------------------------------------------------------------------------------------------------
# M-RoPE (Qwen2-VL): positions (t, h, w) on the LLM side
# ----------------------------------------------------------------------------------------------------------------------
def mrope_positions(segments, start=0):
    """segments: ("text", n), ("image", rows, cols) or ("video", groups, rows, cols) in reading order; rows / cols are
    the grid AFTER merging. -> LongTensor (3, L) with rows t, h, w.

    text token number n: (n, n, n); visual token (group g, row r, column c) of an element that starts at P:
    (P + g, P + r, P + c); the next element starts at max(all previous) + 1 -- an image of rows x cols occupies only
    max(rows, cols) numbers, not rows * cols."""
    pos = []
    for seg in segments:
        if seg[0] == "text":
            pos += [(start + i,) * 3 for i in range(seg[1])]
            start += seg[1]
            continue
        groups, rows, cols = (1, *seg[1:]) if seg[0] == "image" else seg[1:]
        pos += [(start + g, start + r, start + c) for g in range(groups) for r in range(rows) for c in range(cols)]
        start += max(groups, rows, cols)
    return torch.tensor(pos, dtype=torch.long).T


def mrope_axis_of_pair(n_pairs, sections, interleaved=False):
    """Which axis (0 = t, 1 = h, 2 = w) rotates frequency pair i. Qwen2-VL: consecutive sections, e.g. [16, 24, 24] of
    64 pairs (t gets the highest frequencies, w the lowest). interleaved=True (Qwen3-VL, Qwen3.5): t, h, w, t, h, w, ...
    over the first 3 * sections[1|2] pairs, the rest t (the rule of transformers' `apply_interleaved_mrope`)."""
    assert sum(sections) == n_pairs, (sections, n_pairs)
    if not interleaved:
        return torch.cat([torch.full((s,), a, dtype=torch.long) for a, s in enumerate(sections)])
    axis = torch.zeros(n_pairs, dtype=torch.long)
    for a in (1, 2):
        idx = torch.arange(a, 3 * sections[a], 3)
        axis[idx[idx < n_pairs]] = a
    return axis


def mrope_cos_sin(position_ids, head_dim, theta, sections, interleaved=False):
    """Rotary tables of M-RoPE in the layout of our decoder (language_model.rope_cos_sin: pair i = channels
    (i, i + head_dim/2)). position_ids: (3, B, T) -> cos, sin (B, T, head_dim). For text (t = h = w = n) the tables are
    exactly the ones of 1D RoPE."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))   # (head_dim / 2,)
    freqs = position_ids.float()[..., None] * inv_freq                                          # (3, B, T, d/2)
    axis = mrope_axis_of_pair(head_dim // 2, sections, interleaved).to(position_ids.device)
    f = freqs.gather(0, axis.view(1, 1, 1, -1).expand(1, *freqs.shape[1:]))[0]                   # (B, T, d/2)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos(), emb.sin()
