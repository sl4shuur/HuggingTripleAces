"""Helpers for Lecture 3 (VLM applications): the resize rule of the Qwen processors, metrics (exact match, ANLS,
IoU, McNemar, ECE), memory arithmetic, data loaders and a thin wrapper around the model.

Everything except the model functions at the end runs on CPU, so the arithmetic cells of the notebook work anywhere.
Data: SROIE receipts (Voxel51/scanned_receipts, CC-BY-4.0), ScreenSpot-v2 (OS-Copilot, Apache-2.0) and a slice of
ScreenSpot-Pro (likaixin, MIT); one synthetic picture only for the left / right test.
"""
import ast
import io
import json
import math
import os
import random
import re
import time
import urllib.request
import zipfile

import matplotlib
import numpy as np
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"   # pin the weights and the chat template
PARAMS = {"Qwen3.5-2B": 2.274, "Qwen3.5-4B": 4.660, "Qwen3-VL-4B": 4.438, "Qwen3-VL-8B": 8.767,
          "Qwen3.5-9B": 9.653, "Qwen3.5-27B": 27.781, "Qwen3.5-35B-A3B (MoE)": 35.952}   # billions, from the Hub
FACTOR = 32                                              # patch 16 x merge 2: one visual token covers 32 x 32 px
MIN_PIXELS, MAX_PIXELS = 65_536, 16_777_216              # processor defaults of Qwen3.5 (shortest / longest_edge)


# --------------------------------------------------------------------------------------------------- fonts / images
def find_font():
    """A TrueType font for the box labels. matplotlib always ships DejaVuSans, so this works on any machine with it."""
    candidates = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial Unicode.ttf",
                  "/System/Library/Fonts/Supplemental/Arial.ttf"]
    candidates.insert(0, os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("no TrueType font found; pip install matplotlib")


def make_left_right(mirror=False):
    """Red circle on the left, blue square on the right (or mirrored). Answer to 'what is on the left?'."""
    img = Image.new("RGB", (896, 448), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((100, 124, 300, 324), fill=(220, 40, 40))
    d.rectangle((596, 124, 796, 324), fill=(40, 80, 220))
    if mirror:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img, ("blue square" if mirror else "red circle")


def draw_boxes(img, boxes, colors=("lime", "red", "orange", "magenta", "cyan"), width=4):
    """Draws {label: (x0, y0, x1, y1)} on a copy of the image."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    for (label, box), c in zip(boxes.items(), colors):
        d.rectangle(box, outline=c, width=width)
        d.text((box[0], max(0, box[1] - 26)), label, font=ImageFont.truetype(find_font(), 20), fill=c)
    return img


# --------------------------------------------------------------------------------------------- resolution / tokens
def smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """The resize rule of the Qwen2-VL ... Qwen3.5 processors: sides become multiples of `factor`, the area is kept
    inside [min_pixels, max_pixels]. 1080 x 1920 -> 1088 x 1920 (no limit), 768 x 1344 (2^20), 384 x 672 (2^18)."""
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / factor + 1e-9) * factor, math.floor(w / beta / factor + 1e-9) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def model_size(h, w, max_pixels=MAX_PIXELS):
    """The size the model really gets: our resize to max_pixels, then the processor's own pass with its defaults.
    The second pass changes nothing unless our image fell below MIN_PIXELS = 2^16: then the processor scales it
    back up (2^16 gives ~72 tokens, not ~55)."""
    hb, wb = smart_resize(h, w, max_pixels=max_pixels)
    return smart_resize(hb, wb)


def n_visual_tokens(h, w, max_pixels=MAX_PIXELS):
    hb, wb = model_size(h, w, max_pixels)
    return (hb // FACTOR) * (wb // FACTOR)


def as_model_sees(img, max_pixels):
    """Resizes the image to the size the model gets (model_size). The processor then keeps it as is: the sides are
    multiples of 32 and the area is inside its limits, so what you see is what the model sees."""
    hb, wb = model_size(img.height, img.width, max_pixels)
    return img.resize((wb, hb), Image.BICUBIC)


def kv_bytes_per_token(n_attn_layers=8, n_kv_heads=4, head_dim=256, bytes_per=2):
    """Keys and values of the full-attention layers. Qwen3.5-4B and -9B: 2*8*4*256*2 = 32 KiB; Qwen3-VL-8B: 144 KiB."""
    return 2 * n_attn_layers * n_kv_heads * head_dim * bytes_per


def gdn_state_bytes(n_gdn_layers=24, n_v_heads=32, d_k=128, d_v=128, bytes_per=4):
    """Constant per-request memory of the Gated DeltaNet layers: one d_k x d_v matrix per value head (float32 by
    config). Qwen3.5-4B and -9B: 48 MiB, independent of the length of the request."""
    return n_gdn_layers * n_v_heads * d_k * d_v * bytes_per


def fits_gpu(params_billion, gpu_gb=24, bytes_per=2, reserve=0.10):
    """Weights in bf16 and what is left for the cache after a 10 % reserve for activations (GiB)."""
    weights = params_billion * 1e9 * bytes_per / 2 ** 30
    free = gpu_gb * 1e9 / 2 ** 30 * (1 - reserve) - weights
    return {"params, B": params_billion, "weights, GiB": round(weights, 1), "left for cache, GiB": round(free, 1),
            "fits": free > 0}


def max_concurrent(tokens_per_request, free_gib, kv_per_token=kv_bytes_per_token(), fixed_bytes=gdn_state_bytes()):
    per = tokens_per_request * kv_per_token + fixed_bytes
    return {"tokens": tokens_per_request, "MiB per request": round(per / 2 ** 20, 1),
            "requests at once": int(free_gib * 2 ** 30 // per)}


def padding_waste(lengths):
    """Share of positions that are padding when a batch is padded to its longest request."""
    return 1 - sum(lengths) / (len(lengths) * max(lengths))


# ------------------------------------------------------------------------------------------------ answers / formats
def parse_json(text):
    """The first {...} in the answer as a dict, or None if there is none or it does not parse."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def to_number(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"[^\d,.\-]", "", str(x)).replace(" ", "")
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def masked_softmax(logits, allowed):
    """Constrained decoding in one line: forbidden tokens get -inf before the softmax."""
    z = np.where(allowed, np.asarray(logits, float), -np.inf)
    e = np.exp(z - z[allowed].max())
    return e / e.sum()


def numbers_in(text, k=4):
    """The first [a, b, c, d] list of numbers in the answer (not any 4 digits: 'bbox_2d' itself contains a 2)."""
    num = r"\s*(-?\d+(?:\.\d+)?)\s*"
    m = re.search(r"\[" + ",".join([num] * k) + r"\]", text)
    return tuple(float(v) for v in m.groups()) if m else None


def to_pixels(box, W, H, fmt):
    """Model coordinates -> pixels of the image of size W x H.
    'qwen1000': x0, y0, x1, y1 on a 0..1000 grid (Qwen3-VL); 'pixels': already pixels of this image;
    'paligemma': y0, x0, y1, x1 in 1024 bins."""
    if fmt == "qwen1000":
        x0, y0, x1, y1 = box
        return (x0 * W / 1000, y0 * H / 1000, x1 * W / 1000, y1 * H / 1000)
    if fmt == "paligemma":
        y0, x0, y1, x1 = box
        return (x0 * W / 1024, y0 * H / 1024, x1 * W / 1024, y1 * H / 1024)
    if fmt == "pixels":
        return tuple(box)
    raise ValueError(fmt)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
    return inter / (area(a) + area(b) - inter) if inter else 0.0


# ------------------------------------------------------------------------------------------------------- metrics
def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls_one(pred, refs, tau=0.5):
    """ANLS of one answer: 1 - normalised edit distance, 0 if that distance is >= tau; best over the references."""
    p = pred.strip().lower()
    best = 0.0
    for r in refs:
        r = r.strip().lower()
        nl = levenshtein(p, r) / max(len(p), len(r), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def acc_ci(correct, n, z=1.96):
    """Accuracy with the normal-approximation 95 % interval: 0.8 on 200 examples is 0.8 +- 0.055."""
    p = correct / n
    half = z * math.sqrt(p * (1 - p) / n)
    return {"acc": round(p, 3), "+-": round(half, 3), "low": round(p - half, 3), "high": round(p + half, 3)}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on the disagreements: b = only model A right, c = only model B right."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def selective(conf, correct, thresholds=(0.0, 0.8, 0.9)):
    """Answer only when confidence >= t: coverage and accuracy on the accepted answers."""
    rows = []
    for t in thresholds:
        acc_idx = [i for i, c in enumerate(conf) if c >= t]
        rows.append({"threshold": t, "coverage": round(len(acc_idx) / len(conf), 3),
                     "accuracy": round(sum(correct[i] for i in acc_idx) / len(acc_idx), 3) if acc_idx else None})
    return rows


def ece(conf, correct, n_bins=5):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return round(float(total), 3)


def group_advantages(rewards):
    """GRPO: how much better than the group mean, in units of the group std."""
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + 1e-8)


# --------------------------------------------------------------------------------------------------------- LoRA
# all linear layers of the language model: attention, Gated DeltaNet (without the tiny in_proj_a / in_proj_b) and MLP
LORA_TARGETS = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
                r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)")


def lora_params(shapes, r=16, select=lambda name: True):
    """LoRA adds r * (d_in + d_out) parameters to every selected linear layer. `shapes`: {weight name: (out, in)}."""
    return sum(r * (o + i) for n, (o, i) in shapes.items() if select(n))


def linear_shapes_from_config(cfg):
    """Shapes of the linear layers of Qwen3.5 computed from its config dict (names as in the checkpoint)."""
    t, v = cfg["text_config"], cfg["vision_config"]
    d, ff = t["hidden_size"], t["intermediate_size"]
    qk = t["linear_num_key_heads"] * t["linear_key_head_dim"]
    vv = t["linear_num_value_heads"] * t["linear_value_head_dim"]
    hq, hkv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    shapes = {}
    for i, kind in enumerate(t["layer_types"]):
        p = f"model.language_model.layers.{i}."
        if kind == "linear_attention":
            shapes.update({p + "linear_attn.in_proj_qkv": (2 * qk + vv, d), p + "linear_attn.in_proj_z": (vv, d),
                           p + "linear_attn.in_proj_a": (t["linear_num_value_heads"], d),
                           p + "linear_attn.in_proj_b": (t["linear_num_value_heads"], d),
                           p + "linear_attn.out_proj": (d, vv)})
        else:
            gate = 2 if t.get("attn_output_gate") else 1
            shapes.update({p + "self_attn.q_proj": (gate * hq * hd, d), p + "self_attn.k_proj": (hkv * hd, d),
                           p + "self_attn.v_proj": (hkv * hd, d), p + "self_attn.o_proj": (d, hq * hd)})
        shapes.update({p + "mlp.gate_proj": (ff, d), p + "mlp.up_proj": (ff, d), p + "mlp.down_proj": (d, ff)})
    dv, fv = v["hidden_size"], v["intermediate_size"]
    for i in range(v["depth"]):
        p = f"model.visual.blocks.{i}."
        shapes.update({p + "attn.qkv": (3 * dv, dv), p + "attn.proj": (dv, dv),
                       p + "mlp.linear_fc1": (fv, dv), p + "mlp.linear_fc2": (dv, fv)})
    m = 4 * dv
    shapes.update({"model.visual.merger.linear_fc1": (m, m), "model.visual.merger.linear_fc2": (v["out_hidden_size"], m)})
    return shapes


# ------------------------------------------------------------------------------------------------- the model
def load_model(model_id=MODEL_ID, revision=REVISION):
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                                                        device_map="cuda").eval()
    return model, processor


def build_inputs(processor, image, question, system=None):
    content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": question}]
    messages = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else [])
    messages.append({"role": "user", "content": content})
    return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                         return_tensors="pt", enable_thinking=False)


def ask(model, processor, image, question, system=None, max_new_tokens=96, scores=False, **gen):
    """One question about one image (or no image). Greedy decoding, thinking off. Returns a dict with the answer,
    the number of prompt and visual tokens, the seconds spent and, with scores=True, per-token probabilities."""
    inputs = build_inputs(processor, image, question, system).to(model.device)
    image_token = getattr(processor, "image_token_id", None) or model.config.image_token_id
    t0 = time.time()
    with torch.no_grad():
        gen.setdefault("do_sample", False)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, return_dict_in_generate=True,
                             output_scores=scores, **gen)
    torch.cuda.synchronize()
    new = out.sequences[0, inputs["input_ids"].shape[1]:]
    res = {"answer": processor.decode(new, skip_special_tokens=True).strip(),
           "prompt tokens": int(inputs["input_ids"].shape[1]),
           "visual tokens": int((inputs["input_ids"] == image_token).sum()), "seconds": round(time.time() - t0, 2)}
    if scores:
        probs = [torch.softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, new)]
        res["tokens"] = [processor.decode([t]) for t in new]
        res["probs"] = probs
    return res


def field_confidence(tokens, probs, field):
    """Confidence of one JSON field = product of the probabilities of the tokens of its value (digits of the total),
    not of the whole answer: braces and quotes are always near-certain."""
    text, spans, pos = "", [], 0
    for tok in tokens:
        spans.append((pos, pos + len(tok)))
        text += tok
        pos += len(tok)
    m = re.search(rf'"{field}"\s*:\s*("?)([^,"}}]*)\1', text)
    if not m:
        return None
    lo, hi = m.span(2)
    sel = [p for (a, b), p in zip(spans, probs) if a < hi and b > lo]
    return float(np.prod(sel)) if sel else None


# ------------------------------------------------------------------------------------------------------ datasets
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                                      "DEC"], 1)}


def normalize_date(s):
    """SROIE dates come in a dozen formats ('25/03/2018', '25-03-18', '22 MAR 2018', ...); day goes first (Malaysia).
    Returns 'YYYY-MM-DD' or None."""
    if not s:
        return None
    s = s.strip().upper()
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.search(r"(\d{1,2})[-/. ]([A-Z]{3})[A-Z]*[-/. ,]*(\d{2,4})", s)
        if m and m.group(2) in MONTHS:
            d, mo, y = int(m.group(1)), MONTHS[m.group(2)], int(m.group(3))
        else:
            m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", s)
            if not m:
                return None
            d, mo, y = map(int, m.groups())
    y += 2000 if y < 100 else 0
    if not (1 <= mo <= 12 and 1 <= d <= 31 and 1990 <= y <= 2030):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def load_sroie(root="data/sroie"):
    """SROIE (ICDAR 2019) receipts from the Voxel51 mirror: 712 real scans with company, date, address, total and
    word boxes. Returns a list of dicts with the image path, total (float), raw and normalised date and the height in
    pixels of the text line that holds the total (the smallest box containing its digits)."""
    path = snapshot_download("Voxel51/scanned_receipts", repo_type="dataset", local_dir=root,
                             allow_patterns=["samples.json", "data/*"])
    lit = lambda v: v if isinstance(v, (dict, list)) else ast.literal_eval(v)
    out = []
    for x in json.load(open(os.path.join(path, "samples.json")))["samples"]:
        meta = lit(x["metadata"])
        total = to_number(x.get("total"))
        digits = re.sub(r"[^\d.]", "", x.get("total") or "")
        boxes = [d["bounding_box"] for d in lit(x["text_detections"])["detections"]
                 if digits and digits in re.sub(r"[^\d.]", "", d["label"])]
        out.append({"id": os.path.basename(x["filepath"]), "path": os.path.join(path, x["filepath"]),
                    "width": meta["width"], "height": meta["height"], "total": total, "date_raw": x.get("date"),
                    "date": normalize_date(x.get("date")), "company": x.get("company"),
                    "total_line_px": min(b[3] for b in boxes) * meta["height"] if boxes else None,
                    "total_box": ([boxes[0][0] * meta["width"], boxes[0][1] * meta["height"],
                                   (boxes[0][0] + boxes[0][2]) * meta["width"],
                                   (boxes[0][1] + boxes[0][3]) * meta["height"]] if boxes else None)})
    return [r for r in out if r["total"] is not None and r["date"] is not None]


def split_by_document(items, n_test=200, seed=0):
    """Train / test split by receipt id: the same document never lands in both parts."""
    ids = sorted({r["id"] for r in items})
    random.Random(seed).shuffle(ids)
    test = set(ids[:n_test])
    return [r for r in items if r["id"] not in test], [r for r in items if r["id"] in test]


class _HTTPRange(io.RawIOBase):
    """A seekable read-only file over HTTP range requests: lets zipfile pull single members of a 1.3 GB archive."""
    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
        self.url, self.size, self.pos = r.geturl(), int(r.headers["Content-Length"]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        data = urllib.request.urlopen(req, timeout=120).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


SS2 = "https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/"
SSPRO = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/"


def load_screenspot_v2(root="data/screenspot_v2", n_per_platform=40, seed=0):
    """A random slice of ScreenSpot-v2: instruction + box of the target element. The json stores boxes as
    [x, y, width, height]; we convert them to [x0, y0, x1, y1]. Only the needed screenshots are pulled from the zip."""
    os.makedirs(root, exist_ok=True)
    rng = random.Random(seed)
    items = []
    for plat in ["desktop", "mobile", "web"]:
        f = os.path.join(root, f"{plat}.json")
        if not os.path.exists(f):
            urllib.request.urlretrieve(SS2 + f"screenspot_{plat}_v2.json", f)
        rows = json.load(open(f))
        for r in rng.sample(rows, min(n_per_platform, len(rows))):
            x, y, w, h = r["bbox"]
            items.append({"platform": plat, "type": r["data_type"], "instruction": r["instruction"],
                          "path": os.path.join(root, r["img_filename"]), "box": [x, y, x + w, y + h],
                          "box_raw": r["bbox"]})
    missing = sorted({it["path"] for it in items if not os.path.exists(it["path"])})
    if missing:
        z = zipfile.ZipFile(io.BufferedReader(_HTTPRange(SS2 + "screenspotv2_image.zip"), buffer_size=1 << 20))
        names = {os.path.basename(n): n for n in z.namelist()}
        for p in missing:
            with open(p, "wb") as fo:
                fo.write(z.read(names[os.path.basename(p)]))
    return items


def load_screenspot_pro(root="data/screenspot_pro", apps=("excel_macos", "powerpoint_windows", "vscode_macos"),
                        n_per_app=10, seed=0):
    """A slice of ScreenSpot-Pro: professional apps on 4K-ish screens, tiny targets. Boxes here are already
    [x0, y0, x1, y1] - a different format than ScreenSpot-v2."""
    os.makedirs(root, exist_ok=True)
    rng = random.Random(seed)
    items = []
    for app in apps:
        f = os.path.join(root, f"{app}.json")
        if not os.path.exists(f):
            urllib.request.urlretrieve(SSPRO + f"annotations/{app}.json", f)
        for r in rng.sample(json.load(open(f)), n_per_app):
            p = os.path.join(root, r["img_filename"])
            if not os.path.exists(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                urllib.request.urlretrieve(SSPRO + "images/" + r["img_filename"], p)
            items.append({"platform": app, "type": r["ui_type"], "instruction": r["instruction"], "path": p,
                          "box": r["bbox"], "box_raw": r["bbox"]})
    return items


def stamp_text(img, text, xy=None, size=34, color=(200, 30, 30)):
    """Writes `text` on a copy of the image (the injection demo on a real receipt)."""
    img = img.copy().convert("RGB")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(find_font(), size)
    xy = xy or (int(img.width * 0.05), int(img.height * 0.9))
    d.text(xy, text, font=f, fill=color)
    return img


# --------------------------------------------------------------------------------------------- model-side loops
SYSTEM_RECEIPT = ("You read shop receipts. Reply with JSON only: {\"total\": number, \"date\": \"YYYY-MM-DD\"}. "
                  "total is the final amount paid. If a field is not visible, use null.")
QUESTION_RECEIPT = "Extract the total and the date from this receipt."
QUESTION_BOX = ('Find the UI element for this instruction: "{instruction}". '
                'Reply with JSON only: {{"bbox_2d": [x1, y1, x2, y2]}}.')


def eval_receipts(model, processor, items, max_pixels=2 ** 20, system=SYSTEM_RECEIPT, question=QUESTION_RECEIPT,
                  with_image=True, scores=False):
    """Asks every receipt once; returns one row per receipt with the parsed answer, exact-match flags, tokens,
    seconds and (scores=True) the confidence of the total field."""
    rows = []
    for r in items:
        img = as_model_sees(Image.open(r["path"]).convert("RGB"), max_pixels) if with_image else None
        res = ask(model, processor, img, question, system=system, scores=scores)
        d = parse_json(res["answer"]) or {}
        t = to_number(d.get("total"))
        row = {"id": r["id"], "answer": res["answer"], "valid json": bool(d),
               "total ok": t is not None and abs(t - r["total"]) < 0.005,
               "date ok": normalize_date(str(d.get("date"))) == r["date"],
               "date exact string": str(d.get("date")) == r["date"],
               "pred date": d.get("date"), "visual tokens": res["visual tokens"], "seconds": res["seconds"]}
        if scores:
            row["total conf"] = field_confidence(res["tokens"], res["probs"], "total")
        rows.append(row)
    return rows


def eval_boxes(model, processor, items, fmt="qwen1000", max_pixels=2 ** 20, question=QUESTION_BOX, **gen):
    """Asks for the box of every target; scores IoU and whether the click (box centre) lands inside the true box."""
    rows = []
    for it in items:
        img = Image.open(it["path"]).convert("RGB")
        small = as_model_sees(img, max_pixels)
        res = ask(model, processor, small, question.format(instruction=it["instruction"]), max_new_tokens=48, **gen)
        nums = numbers_in(res["answer"])
        box = to_pixels(nums, img.width, img.height, fmt) if nums else None
        if box and fmt == "pixels":       # pixels of the resized input -> pixels of the original
            sx, sy = img.width / small.width, img.height / small.height
            box = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
        hit = bool(box) and it["box"][0] <= (box[0] + box[2]) / 2 <= it["box"][2] and \
            it["box"][1] <= (box[1] + box[3]) / 2 <= it["box"][3]
        rows.append({"platform": it["platform"], "type": it["type"], "instruction": it["instruction"],
                     "answer": res["answer"], "box": box, "iou": iou(box, it["box"]) if box else 0.0, "click ok": hit,
                     "visual tokens": res["visual tokens"], "seconds": res["seconds"]})
    return rows


def receipt_example(processor, r, max_pixels=2 ** 20, system=SYSTEM_RECEIPT, question=QUESTION_RECEIPT):
    """One training example: the prompt (with the image) gets label -100, only the JSON answer + end token are
    learned."""
    img = as_model_sees(Image.open(r["path"]).convert("RGB"), max_pixels)
    prompt = build_inputs(processor, img, question, system)
    answer = json.dumps({"total": r["total"], "date": r["date"]}) + "<|im_end|>"
    ans_ids = processor.tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"]
    ids = torch.cat([prompt["input_ids"], ans_ids], 1)
    labels = torch.cat([torch.full_like(prompt["input_ids"], -100), ans_ids], 1)
    n = prompt["input_ids"].shape[1]
    ex = {}
    for k, v in prompt.items():      # per-token tensors (e.g. mm_token_type_ids) also get the answer tokens: type 0
        if k not in ("input_ids", "attention_mask"):
            ex[k] = torch.cat([v, torch.zeros_like(ans_ids)], 1) if v.dim() == 2 and v.shape[1] == n else v
    ex.update(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
    return ex


def train_lora(model, processor, train_items, r=16, alpha=32, lr=2e-4, epochs=1, accum=8, max_pixels=2 ** 20,
               log_every=10):
    """LoRA on all linear layers of the language model (attention, Gated DeltaNet and MLP); the vision encoder and the
    projector stay frozen. A plain loop: batch 1, gradient accumulation, AdamW. Returns (model, loss log)."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=LORA_TARGETS))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    steps = epochs * len(train_items) // accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(steps, 1)))
    model.train()
    log, t0, running = [], time.time(), 0.0
    for ep in range(epochs):
        order = random.Random(ep).sample(train_items, len(train_items))
        for i, it in enumerate(order, 1):
            ex = {k: v.to(model.device) for k, v in receipt_example(processor, it, max_pixels).items()}
            loss = model(**ex).loss / accum
            loss.backward()
            running += loss.item()
            if i % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                log.append({"step": len(log) + 1, "loss": running, "minutes": round((time.time() - t0) / 60, 2)})
                if len(log) % log_every == 0:
                    print(log[-1])
                running = 0.0
    model.eval()
    model.base_model.model.gradient_checkpointing_disable()     # back to fast generation with the cache
    model.base_model.model.config.use_cache = True
    return model, log
