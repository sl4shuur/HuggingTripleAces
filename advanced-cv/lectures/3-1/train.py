"""Training and evaluation of the VLM of Lecture 1 (vlm.py) on Flickr30k captions: "Describe the image." -> a caption.

The model: our ViT with SigLIP 2 weights (google/siglip2-base-patch16-512, FROZEN, bf16) + a new modality projector
(trained, fp32 master weights) + our decoder with SmolLM2-360M-Instruct weights (frozen bf16 in stage "a",
trained fp32 in stage "b"); all matrix products under bf16 autocast.

A run is a list of stages, e.g. [["a", 1], ["b", 1]]: stage "a" trains only the projector, stage "b" the projector
and the language model; the number after a stage is in "epochs" of 29,000 examples (one random caption of one image
per example), so a run on fewer images makes the same number of optimizer steps. Every stage has its own AdamW
(projector lr_mp, language model lr_lm), 3% linear warmup and cosine decay to 10% (as nanoVLM's get_lr) and gradient
clipping at 1.0.

Written per run into <results_dir>/runs/:
    <name>_steps.csv    every 10 steps: loss, lr, gradient norm, rho_P = |dW_P| / |W_P|, norm ratio r
    <name>_eval.csv     every `eval_every` steps: loss on the answer tokens of `val_images` validation images
    <name>_samples.json generated captions of the first test images (+ the references)
    <name>.json         final: test loss (answer tokens, 5 captions per image), BLEU-4 (greedy captions vs the 5
                        references), visual gaps, norm ratio, text KL (if the LM was trained), minutes
and, with save_checkpoint, <ckpt_dir>/<name>.pt (the projector, and the decoder if it was trained, in bf16).

Time on one RTX 4090 (estimate, not measured): ~120 ms per step of stage "a" at batch 32 with 64 image tokens
(ViT forward ~70 ms + LM forward/backward ~50 ms), ~150 ms per step of stage "b"; 906 steps per epoch -> ~2 min
(a) / ~2.5 min (b) per epoch, plus ~1 min of evaluation and ~0.5 min of model loading per run.
"""
import json
import math
import os
import time

import pandas as pd
import torch
import torch.nn.functional as F

from language_model import LanguageModel
from lecture_utils import FlickrCaptions, bleu4, get_device, image_transform, load_flickr30k, set_seed
from vlm import VLM_EXTRA_TOKENS, build_vlm, norm_ratio, visual_gaps

VIT_NAME = "google/siglip2-base-patch16-512"
LM_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"

DEFAULT_CONFIG = dict(
    name="stage_a",
    stages=[["a", 1.0]],        # [stage, epochs of `epoch_size` examples]; "a": projector, "b": projector + LM
    factor=4,                   # pixel-shuffle / pooling factor k: 1024 patches -> 1024 / k^2 image tokens
    projector="shuffle",        # "shuffle" (pixel shuffle + linear), "avgpool" (k x k mean + linear), "mlp"
    lr_mp=1e-3,
    lr_lm=2e-5,
    weight_decay=0.01,
    warmup_fraction=0.03,
    min_lr_fraction=0.1,
    batch_size=32,
    train_images=None,          # None: all 29,000 training images
    epoch_size=29000,           # examples per "epoch" (fixed, so that runs on fewer images make as many steps)
    labels="answer",            # "answer": loss on the caption only; "all": on every next token
    prompt="Describe the image.",
    max_caption_tokens=48,
    eval_every=200,
    val_images=256,
    test_images=1000,
    gap_examples=256,
    max_new_tokens=40,
    n_samples=12,
    text_kl_captions=200,
    save_checkpoint=False,
    seed=95431,
    workers=8,
)


# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------
class Collate:
    """(image, caption, index) samples -> a left-padded batch with labels (picklable for DataLoader workers)."""

    def __init__(self, fmt, prompt, loss_on="answer", max_caption_tokens=48):
        self.fmt, self.prompt, self.loss_on, self.max_tokens = fmt, prompt, loss_on, max_caption_tokens

    def __call__(self, samples):
        images = torch.stack([s[0] for s in samples])
        seqs, labs = zip(*[self.fmt.example(self.prompt, s[1], loss_on=self.loss_on,
                                            max_answer_tokens=self.max_tokens) for s in samples])
        ids, mask, labels = self.fmt.pad(list(seqs), list(labs))
        return images, ids, mask, labels, torch.tensor([s[2] for s in samples])


def loader(paths, captions, collate, batch_size, caption, shuffle, workers, drop_last=False):
    ds = FlickrCaptions(paths, captions, image_transform(512, normalize=True), caption=caption)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                                       collate_fn=collate, drop_last=drop_last, pin_memory=torch.cuda.is_available(),
                                       persistent_workers=workers > 0 and shuffle)


def forever(dl):
    while True:
        yield from dl


# ----------------------------------------------------------------------------------------------------------------------
# Optimization
# ----------------------------------------------------------------------------------------------------------------------
def get_lr(step, max_lr, max_steps, warmup_frac=0.03, min_frac=0.1):
    """Linear warmup + cosine decay to min_frac * max_lr, as `get_lr` in nanoVLM's train.py."""
    warmup = max(1, int(max_steps * warmup_frac))
    if step < warmup:
        return max_lr * (step + 1) / warmup
    ratio = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return max_lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * ratio)))


def set_stage(model, stage, cfg):
    """Freezes / unfreezes the modules for a stage and returns the AdamW parameter groups.
    The ViT is always frozen (its forward runs under no_grad). The frozen LM must NOT run under no_grad: the gradient
    of the projector flows back through it."""
    for p in model.vision_encoder.parameters():
        p.requires_grad = False
    for p in model.decoder.parameters():
        p.requires_grad = stage == "b"
    for p in model.MP.parameters():
        p.requires_grad = True
    groups = [{"params": list(model.MP.parameters()), "max_lr": cfg["lr_mp"], "name": "MP"}]
    if stage == "b":
        groups.append({"params": list(model.decoder.parameters()), "max_lr": cfg["lr_lm"], "name": "LM"})
    return groups


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")


# ----------------------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def answer_loss(model, fmt, dl, device, n_captions=1):
    """Mean cross-entropy per answer token. With caption="all" batches every image is used with each of its
    `n_captions` captions (the image is encoded once)."""
    model.eval()
    total, count = 0.0, 0
    for images, caps, _ in dl:
        with autocast(device):
            z = model.encode_images(images.to(device))
            for c in range(n_captions):
                texts = [cs[c] for cs in caps] if isinstance(caps[0], (list, tuple)) else list(caps)
                seqs, labs = zip(*[fmt.example(dl.prompt, t, max_answer_tokens=dl.max_tokens) for t in texts])
                ids, mask, labels = [t.to(device) for t in fmt.pad(list(seqs), list(labs))]
                _, loss = model(ids, attention_mask=mask, labels=labels, image_embd=z)
                n = int((labels != -100).sum())
                total, count = total + loss.item() * n, count + n
    return total / max(1, count)


def stack_images(samples):
    """(image, caption(s), index) -> (images (B, 3, H, W), list of captions, indices); module-level: picklable."""
    return torch.stack([s[0] for s in samples]), [s[1] for s in samples], torch.tensor([s[2] for s in samples])


def eval_loader(paths, captions, fmt, cfg, caption, n_images):
    ds = FlickrCaptions(paths[:n_images], captions[:n_images], image_transform(512, normalize=True), caption=caption)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=min(4, cfg["workers"]),
                                     collate_fn=stack_images)
    dl.prompt, dl.max_tokens = cfg["prompt"], cfg["max_caption_tokens"]
    return dl


@torch.no_grad()
def generate_captions(model, fmt, dl, device, max_new_tokens):
    """Greedy captions for every image of the loader. All prompts have the same length: no padding needed."""
    model.eval()
    prompt = torch.tensor(fmt.prompt_ids(dl.prompt))
    out = []
    for images, _, _ in dl:
        ids = prompt[None].expand(len(images), -1).to(device)
        with autocast(device):
            gen = model.generate(ids, images.to(device), max_new_tokens=max_new_tokens, eos_token_id=fmt.eos_token_id)
        out += [fmt.decode(g.tolist()) for g in gen]
    return out


@torch.no_grad()
def gaps_on(model, fmt, dl, device):
    """Visual gaps (vlm.visual_gaps) averaged over the batches of the loader."""
    model.eval()
    rows = []
    for images, caps, _ in dl:
        seqs, labs = zip(*[fmt.example(dl.prompt, t, max_answer_tokens=dl.max_tokens) for t in caps])
        ids, mask, labels = [t.to(device) for t in fmt.pad(list(seqs), list(labs))]
        with autocast(device):
            rows.append(visual_gaps(model, ids, mask, labels, images=images.to(device),
                                    drop_ids=(fmt.image_token_id, fmt.global_image_token_id)))
    return pd.DataFrame(rows).mean().to_dict()


@torch.no_grad()
def text_kl(decoder, ref_decoder, fmt, texts, device, batch_size=32):
    """Mean KL(p_ref || p) of the next-token distributions on plain text (no image, no template): how much training
    on images changed the language model on text."""
    total, count = 0.0, 0
    for i in range(0, len(texts), batch_size):
        ids, mask, _ = fmt.pad([torch.tensor(fmt.encode(t)) for t in texts[i:i + batch_size]])
        ids, mask = ids.to(device), mask.to(device)
        with autocast(device):
            lp = F.log_softmax(decoder.logits(decoder(decoder.embed(ids), attention_mask=mask)[0]).float(), -1)
            lq = F.log_softmax(ref_decoder.logits(ref_decoder(ref_decoder.embed(ids), attention_mask=mask)[0]).float(), -1)
        kl = (lq.exp() * (lq - lp)).sum(-1)                                   # (B, T)
        total, count = total + float(kl[mask.bool()].sum()), count + int(mask.sum())
    return total / max(1, count)


# ----------------------------------------------------------------------------------------------------------------------
# A run
# ----------------------------------------------------------------------------------------------------------------------
def build(cfg, device):
    model, fmt = build_vlm(VIT_NAME, LM_NAME, factor=cfg["factor"], mode=cfg["projector"])
    trains_lm = any(s == "b" for s, _ in cfg["stages"])
    half = torch.bfloat16 if device == "cuda" else torch.float32               # bf16 autocast is used on CUDA only
    model.vision_encoder.to(device, half)
    model.decoder.to(device, torch.float32 if trains_lm else half)            # fp32 master weights only if trained
    model.MP.to(device, torch.float32)
    return model, fmt, trains_lm


def train(config, data_dir, results_dir, ckpt_dir="checkpoints"):
    cfg = {**DEFAULT_CONFIG, **config}
    name, device = cfg["name"], get_device()
    set_seed(cfg["seed"])
    t0 = time.time()
    model, fmt, trains_lm = build(cfg, device)
    ref_decoder = None
    if trains_lm:   # a frozen copy of the original LM for the text KL
        ref_decoder = LanguageModel.from_pretrained(LM_NAME, extra_tokens=len(VLM_EXTRA_TOKENS))
        ref_decoder.to(device, torch.bfloat16 if device == "cuda" else torch.float32).eval()

    train_paths, train_caps = load_flickr30k(data_dir, "train")
    val_paths, val_caps = load_flickr30k(data_dir, "val")
    test_paths, test_caps = load_flickr30k(data_dir, "test")
    if cfg["train_images"]:
        keep = torch.randperm(len(train_paths), generator=torch.Generator().manual_seed(0))[:cfg["train_images"]]
        train_paths, train_caps = [train_paths[i] for i in keep], [train_caps[i] for i in keep]
    collate = Collate(fmt, cfg["prompt"], cfg["labels"], cfg["max_caption_tokens"])
    batches = forever(loader(train_paths, train_caps, collate, cfg["batch_size"], "random", True, cfg["workers"],
                             drop_last=True))
    val_dl = eval_loader(val_paths, val_caps, fmt, cfg, 0, cfg["val_images"])
    n_tok = fmt.n_image_tokens
    print(f"[{name}] {len(train_paths)} training images, {n_tok} image tokens, stages {cfg['stages']}, "
          f"labels on {cfg['labels']}", flush=True)

    step_rows, eval_rows, step, r_init, trainable = [], [], 0, None, 0
    for stage_idx, (stage, epochs) in enumerate(cfg["stages"]):
        groups = set_stage(model, stage, cfg)
        params = [p for g in groups for p in g["params"]]
        trainable = max(trainable, sum(p.numel() for p in params))
        opt = torch.optim.AdamW(groups, lr=cfg["lr_mp"], weight_decay=cfg["weight_decay"],
                                fused=device == "cuda")
        n_steps = max(1, round(epochs * cfg["epoch_size"] / cfg["batch_size"]))
        model.train()
        model.vision_encoder.eval()
        for s in range(n_steps):
            for g in opt.param_groups:
                g["lr"] = get_lr(s, g["max_lr"], n_steps, cfg["warmup_fraction"], cfg["min_lr_fraction"])
            images, ids, mask, labels, _ = next(batches)
            images, ids, mask, labels = images.to(device), ids.to(device), mask.to(device), labels.to(device)
            with autocast(device):
                with torch.no_grad():
                    h = model.vision_encoder.forward_features(images)          # frozen: no activations kept
                z = model.MP(h)                                                # (B, N_tok, d_llm)
                _, loss = model(ids, attention_mask=mask, labels=labels, image_embd=z)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            log = step % 10 == 0
            if log:
                w_before = model.MP.proj.weight.detach().clone()
            opt.step()
            if log:
                w = model.MP.proj.weight.detach()
                r = norm_ratio(model, ids, z.detach(), ignore_ids=(fmt.pad_token_id,))
                r_init = r if r_init is None else r_init
                step_rows.append({"step": step, "stage": stage, "loss": loss.item(), "grad_norm": grad_norm,
                                  "lr_mp": opt.param_groups[0]["lr"],
                                  "lr_lm": opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else 0.0,
                                  "rho_P": ((w - w_before).norm() / w_before.norm()).item(), "norm_ratio": r,
                                  "minutes": (time.time() - t0) / 60})
            step += 1
            last = stage_idx == len(cfg["stages"]) - 1 and s == n_steps - 1
            if step % cfg["eval_every"] == 0 or last:
                vl = answer_loss(model, fmt, val_dl, device)
                eval_rows.append({"step": step, "stage": stage, "val_loss": vl, "minutes": (time.time() - t0) / 60})
                print(f"[{name}] step {step:5d} ({stage}) | train loss {loss.item():.3f} | val loss {vl:.3f} | "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                model.train()
                model.vision_encoder.eval()

    # ---- final evaluation on the test split -------------------------------------------------------------------------
    train_minutes = (time.time() - t0) / 60
    test_all = eval_loader(test_paths, test_caps, fmt, cfg, "all", cfg["test_images"])
    test_loss = answer_loss(model, fmt, test_all, device, n_captions=5)
    hyps = generate_captions(model, fmt, test_all, device, cfg["max_new_tokens"])
    bleu = bleu4(hyps, test_caps[:len(hyps)])
    gaps = gaps_on(model, fmt, eval_loader(test_paths, test_caps, fmt, cfg, 0, cfg["gap_examples"]), device)
    kl = text_kl(model.decoder, ref_decoder, fmt, [c[0] for c in test_caps[:cfg["text_kl_captions"]]], device) \
        if ref_decoder is not None else 0.0
    distinct = len(set(hyps)) / max(1, len(hyps))

    os.makedirs(os.path.join(results_dir, "runs"), exist_ok=True)
    pd.DataFrame(step_rows).to_csv(os.path.join(results_dir, "runs", f"{name}_steps.csv"), index=False)
    pd.DataFrame(eval_rows).to_csv(os.path.join(results_dir, "runs", f"{name}_eval.csv"), index=False)
    with open(os.path.join(results_dir, "runs", f"{name}_samples.json"), "w", encoding="utf-8") as f:
        json.dump([{"image": i, "path": os.path.basename(test_paths[i]), "generated": hyps[i],
                    "references": test_caps[i]} for i in range(min(cfg["n_samples"], len(hyps)))], f, indent=1,
                  ensure_ascii=False)
    summary = {"name": name, "stages": "+".join(f"{s}{e:g}" for s, e in cfg["stages"]), "factor": cfg["factor"],
               "projector": cfg["projector"], "image_tokens": n_tok, "lr_mp": cfg["lr_mp"],
               "lr_lm": cfg["lr_lm"] if trains_lm else 0.0, "train_images": len(train_paths), "labels": cfg["labels"],
               "steps": step, "test_loss": test_loss, "bleu4": bleu, "distinct_captions": distinct,
               **{f"gap_{k}": v - gaps["real"] for k, v in gaps.items() if k != "real"}, "gap_real_loss": gaps["real"],
               "norm_ratio_init": r_init, "norm_ratio_final": step_rows[-1]["norm_ratio"] if step_rows else None,
               "text_kl": kl, "trainable_params": trainable, "train_minutes": train_minutes,
               "minutes": (time.time() - t0) / 60, "config": cfg}
    with open(os.path.join(results_dir, "runs", f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if cfg["save_checkpoint"]:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt = {"config": cfg, "MP": model.MP.state_dict()}
        if trains_lm:
            ckpt["decoder"] = {k: v.to(torch.bfloat16) for k, v in model.decoder.state_dict().items()}
        torch.save(ckpt, os.path.join(ckpt_dir, f"{name}.pt"))
    print(f"[{name}] done in {summary['minutes']:.1f} min | test loss {test_loss:.3f} | BLEU-4 {bleu:.3f} | "
          f"gap swap {summary['gap_swap']:+.3f}", flush=True)
    return summary


def load_checkpoint(path, device="cpu"):
    """Our VLM with the weights of a saved run: pretrained ViT and LM + the trained projector (and LM)."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = {**DEFAULT_CONFIG, **ckpt["config"]}
    model, fmt = build_vlm(VIT_NAME, LM_NAME, factor=cfg["factor"], mode=cfg["projector"])
    model.MP.load_state_dict(ckpt["MP"])
    if "decoder" in ckpt:
        model.decoder.load_state_dict(ckpt["decoder"])
    return model.to(device).eval(), fmt, cfg


if __name__ == "__main__":
    print(__doc__)
