"""Training and evaluation of one connector of Lecture 2 on Flickr30k captions: "Describe the image." -> a caption.

The training code of Lecture 1 of this module (Module_3/Lecture_1/train.py) with the choice of the connector
(connectors.build_vlm_with_connector):

    projection  pixel shuffle k=4 + MLP (Linear -> GELU -> Linear)                     64 image tokens in the sequence
    xattn       GatedXAttnDense after every 4th of the 32 decoder layers (8 blocks)     1 placeholder in the sequence
    resampler   Perceiver Resampler, 64 latents, 2 layers, + linear into the LLM width  64 image tokens
    patch       NO vision encoder: 32 x 32 x 3 pixel patches -> linear -> LLM            256 image tokens (patch=64: 64)

The protocol of the benchmark (stage "a" of Lecture 1): the ViT (google/siglip2-base-patch16-512, bf16) and the
language model (HuggingFaceTB/SmolLM2-360M-Instruct, bf16) are FROZEN, only the connector is trained (fp32 master
weights, bf16 autocast), the same data, steps, batch and schedule for every connector. Stage "b" (connector + LM)
is kept from Lecture 1 but not used by experiments.py.

A run trains for `stages` epochs of 29,000 examples (one random caption of one image per example), AdamW with 3%
linear warmup and cosine decay to 10%, gradient clipping at 1.0. The tanh gates of the xattn blocks have their own
learning rate `lr_gate`: with Adam a parameter moves by ~lr per step, and a gate that starts at 0 would hardly open in
906 steps at the learning rate of the other weights.

Written per run into <results_dir>/runs/:
    <name>_steps.csv    every 10 steps: loss, lr, gradient norm (connector weights and, for xattn, the gates apart),
                        rho = |dW| / |W| of the connector, norm ratio r (sequence connectors) or the gates tanh(alpha),
                        tanh(beta) (xattn)
    <name>_eval.csv     every `eval_every` steps: loss on the answer tokens of `val_images` validation images
    <name>_samples.json generated captions of the first test images (+ the references)
    <name>.json         final: test loss, BLEU-4, visual gaps, trainable parameters, image tokens in the LLM sequence,
                        prompt length, KV cache per sequence, prefill time (with and without the ViT), minutes
and, with save_checkpoint, <ckpt_dir>/<name>.pt (the connector weights).

Time on one RTX 4090 (estimate, not measured), at batch 32: the frozen ViT forward ~70 ms per step (none for "patch"),
the frozen LM forward + backward ~50 ms with 64 image tokens (less for xattn: the sequence has ~45 positions, plus 8
blocks reading 1024 keys; more for patch 32: ~300 positions); 906 steps per epoch -> 2-2.5 min, plus ~1 min of
evaluation and ~0.5 min of model loading per run. An RTX 5090 is ~1.5x faster.
"""
import json
import math
import os
import statistics
import time

import pandas as pd
import torch

from connectors import (CrossAttentionVLM, build_vlm_with_connector, connector_parameters, gate_parameters,
                        kv_cache_bytes, prefill_hidden)
from lecture_utils import FlickrCaptions, bleu4, get_device, image_transform, load_flickr30k, set_seed
from vlm import norm_ratio, visual_gaps

VIT_NAME = "google/siglip2-base-patch16-512"
LM_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"

DEFAULT_CONFIG = dict(
    name="projection",
    connector="projection",     # "projection" | "xattn" | "resampler" | "patch"
    stages=[["a", 1.0]],        # [stage, epochs of `epoch_size` examples]; "a": connector, "b": connector + LM
    factor=4,                   # projection: pixel-shuffle / pooling factor k (1024 patches -> 1024 / k^2 tokens)
    projector="mlp",            # projection: "mlp" (shuffle + MLP), "shuffle" (shuffle + linear), "avgpool"
    every=4,                    # xattn: a block after every `every`-th decoder layer
    n_latents=64,               # resampler: number of latents = image tokens
    resampler_depth=2,
    patch=32,                   # patch: side of a pixel patch (512 / 32 = 16 -> 256 tokens)
    lr_mp=None,                 # connector learning rate; None: LR_BY_CONNECTOR
    lr_gate=1e-2,               # xattn: learning rate of the tanh gates
    lr_lm=2e-5,
    weight_decay=0.01,
    warmup_fraction=0.03,
    min_lr_fraction=0.1,
    batch_size=32,
    train_images=None,          # None: all 29,000 training images
    epoch_size=29000,           # examples per "epoch"
    labels="answer",            # "answer": loss on the caption only; "all": on every next token
    prompt="Describe the image.",
    max_caption_tokens=48,
    eval_every=200,
    val_images=256,
    test_images=1000,
    gap_examples=256,
    max_new_tokens=40,
    n_samples=12,
    prefill_reps=10,
    save_checkpoint=False,
    seed=95431,
    workers=8,
)
# Small linear / MLP connectors: the projector learning rate of Lecture 1; transformer-like connectors (attention +
# FFN, tens of millions of parameters): a smaller one, as usual for transformer blocks trained with AdamW.
LR_BY_CONNECTOR = {"projection": 1e-3, "patch": 1e-3, "resampler": 3e-4, "xattn": 3e-4}


# ----------------------------------------------------------------------------------------------------------------------
# Data (as in Lecture 1)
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


def stack_images(samples):
    """(image, caption(s), index) -> (images (B, 3, H, W), list of captions, indices); module-level: picklable."""
    return torch.stack([s[0] for s in samples]), [s[1] for s in samples], torch.tensor([s[2] for s in samples])


def eval_loader(paths, captions, fmt, cfg, caption, n_images):
    ds = FlickrCaptions(paths[:n_images], captions[:n_images], image_transform(512, normalize=True), caption=caption)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=min(4, cfg["workers"]),
                                     collate_fn=stack_images)
    dl.prompt, dl.max_tokens = cfg["prompt"], cfg["max_caption_tokens"]
    return dl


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
    """Freezes / unfreezes the modules for a stage and returns the AdamW parameter groups. The ViT is always frozen
    (its forward runs under no_grad). The frozen LM must NOT run under no_grad: the gradient of the connector flows
    back through it (for xattn: through the layers after every block)."""
    for p in model.parameters():
        p.requires_grad = False
    gates = gate_parameters(model)
    gate_ids = {id(p) for p in gates}
    conn = [p for p in connector_parameters(model) if id(p) not in gate_ids]
    for p in conn + gates:
        p.requires_grad = True
    groups = [{"params": conn, "max_lr": cfg["lr_mp"], "name": "connector"}]
    if gates:
        groups.append({"params": gates, "max_lr": cfg["lr_gate"], "name": "gates", "weight_decay": 0.0})
    if stage == "b":
        lm = model.decoder.lm if isinstance(model, CrossAttentionVLM) else model.decoder
        for p in lm.parameters():
            p.requires_grad = True
        groups.append({"params": list(lm.parameters()), "max_lr": cfg["lr_lm"], "name": "LM"})
    return groups


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")


def language_model(model):
    return model.decoder.lm if isinstance(model, CrossAttentionVLM) else model.decoder


# ----------------------------------------------------------------------------------------------------------------------
# Evaluation (as in Lecture 1) + timing of the prefill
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
def time_prefill(model, fmt, images, device, reps=10, warmup=3):
    """Median time (ms) of the prefill of a batch of prompts: (1) ViT + connector + decoder up to the logits of the last
    position, (2) the decoder part only (the image features precomputed). Batch = len(images)."""
    model.eval()
    ids = torch.tensor(fmt.prompt_ids("Describe the image."))[None].expand(len(images), -1).to(device)

    def full():
        z = model.encode_images(images)
        return model.decoder.logits(prefill_hidden(model, ids, z)[:, -1])

    with autocast(device):
        z0 = model.encode_images(images)

    def llm_only():
        return model.decoder.logits(prefill_hidden(model, ids, z0)[:, -1])

    def measure(fn):
        times = []
        for i in range(warmup + reps):
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            with autocast(device):
                fn()
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(1000 * (time.perf_counter() - t))
        return statistics.median(times)

    return measure(full), measure(llm_only)


# ----------------------------------------------------------------------------------------------------------------------
# A run
# ----------------------------------------------------------------------------------------------------------------------
def connector_kwargs(cfg):
    return {k: cfg[k] for k in ("factor", "projector", "every", "n_latents", "resampler_depth", "patch")}


def build(cfg, device):
    model, fmt = build_vlm_with_connector(cfg["connector"], VIT_NAME, LM_NAME, **connector_kwargs(cfg))
    trains_lm = any(s == "b" for s, _ in cfg["stages"])
    low = torch.bfloat16 if device == "cuda" else torch.float32                # bf16 autocast is enabled on CUDA only
    model.vision_encoder.to(device, low)
    language_model(model).to(device, torch.float32 if trains_lm else low)
    for p in connector_parameters(model):                       # fp32 master weights of everything that is trained
        p.data = p.data.to(device, torch.float32)
    model.to(device)
    return model, fmt, trains_lm


def connector_weight_snapshot(params):
    return [p.detach().clone() for p in params if p.dim() >= 2]


def train(config, data_dir, results_dir, ckpt_dir="checkpoints"):
    cfg = {**DEFAULT_CONFIG, **config}
    if cfg["lr_mp"] is None:
        cfg["lr_mp"] = LR_BY_CONNECTOR[cfg["connector"]]
    name, device = cfg["name"], get_device()
    set_seed(cfg["seed"])
    t0 = time.time()
    model, fmt, trains_lm = build(cfg, device)
    is_xattn = isinstance(model, CrossAttentionVLM)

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
    n_tok = len(fmt.image_ids())                               # image positions in the LLM sequence (with markers)
    print(f"[{name}] connector {cfg['connector']}, {len(train_paths)} training images, {n_tok} image positions in the "
          f"sequence, stages {cfg['stages']}", flush=True)

    step_rows, eval_rows, step, r_init, trainable = [], [], 0, None, 0
    for stage_idx, (stage, epochs) in enumerate(cfg["stages"]):
        groups = set_stage(model, stage, cfg)
        params = [p for g in groups for p in g["params"]]
        conn_params, gates = groups[0]["params"], gate_parameters(model)
        trainable = max(trainable, sum(p.numel() for p in params))
        opt = torch.optim.AdamW(groups, lr=cfg["lr_mp"], weight_decay=cfg["weight_decay"], fused=device == "cuda")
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
                z = model.MP(h)                                                # tokens, or the memory of xattn
                _, loss = model(ids, attention_mask=mask, labels=labels, image_embd=z)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            log = step % 10 == 0
            if log:   # gradient norms BEFORE clipping: which parameters receive a signal first
                gn_conn = torch.norm(torch.stack([p.grad.norm() for p in conn_params if p.grad is not None])).item()
                gn_gate = torch.norm(torch.stack([p.grad.norm() for p in gates if p.grad is not None])).item() \
                    if gates else 0.0
                w_before = connector_weight_snapshot(conn_params)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            if log:
                w_after = connector_weight_snapshot(conn_params)
                rho = (torch.norm(torch.stack([(a - b).norm() for a, b in zip(w_after, w_before)])) /
                       torch.norm(torch.stack([b.norm() for b in w_before]))).item()
                row = {"step": step, "stage": stage, "loss": loss.item(), "grad_norm": grad_norm,
                       "grad_norm_connector": gn_conn, "grad_norm_gates": gn_gate,
                       "lr_connector": opt.param_groups[0]["lr"], "rho": rho, "minutes": (time.time() - t0) / 60}
                if is_xattn:
                    blocks = model.decoder.xattn
                    row["tanh_alpha"] = float(torch.stack([torch.tanh(b.alpha.detach()).abs() for b in blocks]).mean())
                    row["tanh_beta"] = float(torch.stack([torch.tanh(b.beta.detach()).abs() for b in blocks]).mean())
                    for j, b in enumerate(blocks):
                        row[f"tanh_alpha_{model.decoder.xattn_after[j]}"] = float(torch.tanh(b.alpha.detach()))
                else:
                    r = norm_ratio(model, ids, z.detach(), ignore_ids=(fmt.pad_token_id,))
                    r_init = r if r_init is None else r_init
                    row["norm_ratio"] = r
                step_rows.append(row)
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
    distinct = len(set(hyps)) / max(1, len(hyps))
    timing_images = next(iter(eval_loader(test_paths, test_caps, fmt, cfg, 0, 32)))[0].to(device)
    prefill_ms, prefill_llm_ms = time_prefill(model, fmt, timing_images, device, cfg["prefill_reps"])

    lm_cfg = language_model(model).cfg
    prompt_len = len(fmt.prompt_ids(cfg["prompt"]))
    with torch.no_grad(), autocast(device):
        n_mem = model.encode_images(timing_images[:1]).shape[1] if is_xattn else 0      # keys / values per block
    n_blocks = len(model.decoder.xattn) if is_xattn else 0
    kv_mib = kv_cache_bytes(lm_cfg, prompt_len + cfg["max_new_tokens"], n_blocks, n_mem) / 2 ** 20

    os.makedirs(os.path.join(results_dir, "runs"), exist_ok=True)
    pd.DataFrame(step_rows).to_csv(os.path.join(results_dir, "runs", f"{name}_steps.csv"), index=False)
    pd.DataFrame(eval_rows).to_csv(os.path.join(results_dir, "runs", f"{name}_eval.csv"), index=False)
    with open(os.path.join(results_dir, "runs", f"{name}_samples.json"), "w", encoding="utf-8") as f:
        json.dump([{"image": i, "path": os.path.basename(test_paths[i]), "generated": hyps[i],
                    "references": test_caps[i]} for i in range(min(cfg["n_samples"], len(hyps)))], f, indent=1,
                  ensure_ascii=False)
    summary = {"name": name, "connector": cfg["connector"], "seed": cfg["seed"],
               "stages": "+".join(f"{s}{e:g}" for s, e in cfg["stages"]),
               "image_positions": n_tok, "prompt_positions": prompt_len, "memory_vectors": n_mem,
               "xattn_blocks": n_blocks, "kv_cache_MiB": kv_mib, "lr_connector": cfg["lr_mp"],
               "lr_gate": cfg["lr_gate"] if is_xattn else 0.0, "train_images": len(train_paths), "steps": step,
               "val_loss": eval_rows[-1]["val_loss"] if eval_rows else None, "test_loss": test_loss, "bleu4": bleu,
               "distinct_captions": distinct,
               **{f"gap_{k}": v - gaps["real"] for k, v in gaps.items() if k != "real"}, "gap_real_loss": gaps["real"],
               "norm_ratio_init": r_init, "norm_ratio_final": step_rows[-1].get("norm_ratio") if step_rows else None,
               "tanh_alpha_final": step_rows[-1].get("tanh_alpha") if step_rows else None,
               "tanh_beta_final": step_rows[-1].get("tanh_beta") if step_rows else None,
               "trainable_params": trainable, "prefill_ms": prefill_ms, "prefill_llm_ms": prefill_llm_ms,
               "prefill_batch": int(timing_images.shape[0]), "train_minutes": train_minutes,
               "minutes": (time.time() - t0) / 60, "config": cfg}
    with open(os.path.join(results_dir, "runs", f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if cfg["save_checkpoint"]:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt = {"config": cfg, "connector": {k: v for k, v in model.state_dict().items()
                                             if k.startswith("MP.") or k.startswith("decoder.xattn.")}}
        torch.save(ckpt, os.path.join(ckpt_dir, f"{name}.pt"))
    print(f"[{name}] done in {summary['minutes']:.1f} min | test loss {test_loss:.3f} | BLEU-4 {bleu:.3f} | "
          f"prefill {prefill_ms:.1f} ms", flush=True)
    return summary


def load_checkpoint(path, device="cpu"):
    """Our VLM with the weights of a saved run: pretrained ViT and LM + the trained connector."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = {**DEFAULT_CONFIG, **ckpt["config"]}
    model, fmt = build_vlm_with_connector(cfg["connector"], VIT_NAME, LM_NAME, **connector_kwargs(cfg))
    missing, unexpected = model.load_state_dict(ckpt["connector"], strict=False)
    assert not unexpected, unexpected[:5]
    return model.to(device).eval(), fmt, cfg


if __name__ == "__main__":
    print(__doc__)
