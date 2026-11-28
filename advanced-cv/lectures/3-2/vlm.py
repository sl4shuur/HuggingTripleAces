"""A vision-language model assembled from scratch (Module_3/Lecture_1/vlm_from_scratch.ipynb), the architecture of nanoVLM:

    image -> ViT with SigLIP 2 weights (vision_transformer.py) -> modality projector (pixel shuffle + linear)
          -> image tokens on the places of <|image|> placeholders in the text -> decoder (language_model.py) -> text

* `ModalityProjector`: pixel shuffle + linear (nanoVLM), average pooling + linear, or an MLP; optional RMSNorm on top;
* `ChatFormat`: the chat template of nanoVLM, image placeholders, labels only on the answer, left padding;
* `replace_img_tokens_with_embd`, `make_labels`, `build_attention_mask`: the token alignment;
* `VisionLanguageModel`: forward with the loss on the answer tokens, greedy generation with a KV cache;
* `load_nanovlm`: the checkpoint of nanoVLM (e.g. lusxvr/nanoVLM-460M-8k) loaded into OUR modules;
* `visual_gaps`, `norm_ratio`: does the model look at the image, and how large are the image tokens.
"""
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

from language_model import LanguageModel, LMConfig, RMSNorm, hub_file, make_attention_mask
from vision_language import load_siglip_vision, pixel_shuffle
from vision_transformer import VisionTransformer

# The special tokens of nanoVLM (models/config.py, `vlm_extra_tokens`), in the same order -> the same ids
VLM_EXTRA_TOKENS = {"image_token": "<|image|>", "global_image_token": "<|global_image|>",
                    **{f"r{i}c{j}": f"<row_{i}_col_{j}>" for i in range(1, 9) for j in range(1, 9)}}
SIGLIP_MEAN, SIGLIP_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)       # SigLIP / SigLIP 2 expect pixels in [-1, 1]


# ----------------------------------------------------------------------------------------------------------------------
# Modality projector
# ----------------------------------------------------------------------------------------------------------------------
def avg_pool_tokens(x, factor=4):
    """(B, N, D) patch tokens on a square grid -> (B, N / f^2, D): the mean of every f x f group of neighbours."""
    B, N, D = x.shape
    s = int(math.isqrt(N))
    assert s * s == N and s % factor == 0
    x = x.transpose(1, 2).reshape(B, D, s, s)
    return F.avg_pool2d(x, factor).flatten(2).transpose(1, 2)


class ModalityProjector(nn.Module):
    """(B, N, d_v) patch tokens -> (B, N / k^2, d_llm) image tokens.

    mode="shuffle": pixel shuffle (k x k neighbours concatenated) + Linear without bias, as nanoVLM;
    mode="avgpool": k x k neighbours averaged + Linear (the same number of tokens, k^2 times fewer parameters);
    mode="mlp":     pixel shuffle + Linear -> GELU -> Linear (LLaVA-1.5 style MLP on top of the shuffle).
    out_norm=True adds an RMSNorm with a learned scale on the output (all image tokens get the same size).
    """

    def __init__(self, d_v=768, d_llm=960, factor=4, mode="shuffle", out_norm=False, init_std=0.02, gamma_init=1.0):
        super().__init__()
        assert mode in ("shuffle", "avgpool", "mlp")
        self.factor, self.mode = factor, mode
        d_in = d_v if mode == "avgpool" else d_v * factor * factor
        self.proj = nn.Linear(d_in, d_llm, bias=False)                         # W_P
        nn.init.normal_(self.proj.weight, mean=0.0, std=init_std)
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(d_llm, d_llm)) if mode == "mlp" else None
        self.norm = RMSNorm(d_llm, eps=1e-6) if out_norm else None
        if self.norm is not None:
            nn.init.constant_(self.norm.weight, gamma_init)

    def tokens_per_image(self, n_patches):
        return n_patches // self.factor ** 2

    def forward(self, h):
        x = avg_pool_tokens(h, self.factor) if self.mode == "avgpool" else pixel_shuffle(h, self.factor)
        z = self.proj(x)
        if self.mlp is not None:
            z = self.mlp(z)
        return self.norm(z) if self.norm is not None else z


# ----------------------------------------------------------------------------------------------------------------------
# Token alignment
# ----------------------------------------------------------------------------------------------------------------------
def replace_img_tokens_with_embd(input_ids, token_embd, image_embd, image_token_id):
    """input_ids (B, T); token_embd (B, T, d); image_embd (n_img, N_tok, d) -> (B, T, d).

    The rows of the placeholders are replaced by the image tokens, in reading order (image 0 token 0, image 0 token 1,
    ...). Works for any number of images in any places of the text, as in nanoVLM.
    """
    out = token_embd.clone()
    mask = input_ids == image_token_id                                         # (B, T)
    assert int(mask.sum()) == image_embd.shape[0] * image_embd.shape[1], \
        f"{int(mask.sum())} placeholders != {image_embd.shape[0]} x {image_embd.shape[1]} image tokens"
    out[mask] = image_embd.reshape(-1, image_embd.shape[-1]).to(out.dtype)
    return out


def make_labels(input_ids, target_mask):
    """input_ids (..., T), target_mask (..., T) bool: which tokens are to be predicted (the answer).

    The label at position t is the id of token t+1 if token t+1 is a target, else -100 (ignored by cross-entropy).
    """
    labels = input_ids.masked_fill(~target_mask, -100)
    labels = labels.roll(-1, dims=-1)
    labels[..., -1] = -100
    return labels


def build_attention_mask(input_ids, pad_mask, image_token_id, bidirectional_image=False):
    """Boolean (B, 1, T, T) mask for the decoder, True = may attend: causal + padding columns closed.

    bidirectional_image=True also lets every image token see every other image token of the same sequence
    (prefix-LM style inside the image, as in PaliGemma for the whole prefix)."""
    T = input_ids.shape[1]
    m = make_attention_mask(T, T, pad_mask, device=input_ids.device)            # (B, 1, T, T)
    if bidirectional_image:
        img = input_ids == image_token_id
        m = m | (img[:, None, :, None] & img[:, None, None, :])
    return m


class ChatFormat:
    """The sequence layout of nanoVLM for one image (one 512 x 512 tile = the global view):

        <|im_start|>user\\n <|global_image|> <|image|> x N_tok  question <|im_end|>\\n <|im_start|>assistant\\n
        answer <|im_end|>

    `tokenizer` is a HuggingFace tokenizer; the special tokens of nanoVLM are added to it (the same ids as in
    nanoVLM checkpoints: 49152 = <|image|>, 49153 = <|global_image|>, ... for SmolLM2).
    """

    def __init__(self, tokenizer, n_image_tokens=64, global_token=True, extra_tokens=VLM_EXTRA_TOKENS):
        self.tok = tokenizer
        missing = [t for t in extra_tokens.values() if t not in tokenizer.get_vocab()]
        if missing:
            tokenizer.add_tokens(missing, special_tokens=True)
        self.n_image_tokens, self.global_token = n_image_tokens, global_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(extra_tokens["image_token"])
        self.global_image_token_id = tokenizer.convert_tokens_to_ids(extra_tokens["global_image_token"])
        self.eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad_token_id = self.eos_token_id                                  # as nanoVLM: pad = eos
        self.vocab_size = len(tokenizer)
        self._user = self.encode("<|im_start|>user\n")
        self._assistant = self.encode("<|im_end|>\n<|im_start|>assistant\n")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode([i for i in ids if i != self.eos_token_id], skip_special_tokens=True).strip()

    def image_ids(self):
        return ([self.global_image_token_id] if self.global_token else []) + [self.image_token_id] * self.n_image_tokens

    def prompt_ids(self, question, with_image=True):
        return self._user + (self.image_ids() if with_image else []) + self.encode(question) + self._assistant

    def example(self, question, answer, with_image=True, loss_on="answer", max_answer_tokens=None):
        """-> (input_ids (T,), labels (T,)). loss_on="answer": labels only on the answer and the closing <|im_end|>;
        loss_on="all": on every next token, including the template, the placeholders and the question."""
        prompt = self.prompt_ids(question, with_image)
        answer_ids = self.encode(answer)[:max_answer_tokens] + [self.eos_token_id]
        ids = torch.tensor(prompt + answer_ids)
        target = torch.zeros(len(ids), dtype=torch.bool)
        if loss_on == "answer":
            target[len(prompt):] = True
        else:
            target[1:] = True
        return ids, make_labels(ids, target)

    def pad(self, sequences, labels=None):
        """Left padding (as VQACollator of nanoVLM): the last position of every row is a real token, which is what
        generation reads. -> input_ids (B, T), attention_mask (B, T), labels (B, T) or None."""
        T = max(len(s) for s in sequences)
        ids = torch.full((len(sequences), T), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros(len(sequences), T, dtype=torch.long)
        lab = torch.full((len(sequences), T), -100, dtype=torch.long) if labels is not None else None
        for i, s in enumerate(sequences):
            ids[i, T - len(s):] = s
            mask[i, T - len(s):] = 1
            if labels is not None:
                lab[i, T - len(s):] = labels[i]
        return ids, mask, lab


# ----------------------------------------------------------------------------------------------------------------------
# The VLM
# ----------------------------------------------------------------------------------------------------------------------
class VisionLanguageModel(nn.Module):
    """nanoVLM: vision_encoder (ViT) -> MP (projector) -> placeholders replaced -> decoder -> head -> cross-entropy."""

    def __init__(self, vision_encoder: VisionTransformer, projector: ModalityProjector, decoder: LanguageModel,
                 image_token_id: int, text_vocab_size: int = None):
        super().__init__()
        self.vision_encoder, self.MP, self.decoder = vision_encoder, projector, decoder
        self.image_token_id = image_token_id
        self.text_vocab_size = text_vocab_size          # ids >= this (the VLM special tokens) are never generated

    def encode_images(self, images):
        """(n_img, 3, H, W) -> (n_img, N_tok, d_llm). The ViT output after its final LayerNorm, all patch tokens."""
        return self.MP(self.vision_encoder.forward_features(images))

    def embed(self, input_ids, images=None, image_embd=None):
        x = self.decoder.embed(input_ids)                                      # (B, T, d_llm)
        if image_embd is None and images is not None:
            image_embd = self.encode_images(images)
        if image_embd is not None:
            x = replace_img_tokens_with_embd(input_ids, x, image_embd, self.image_token_id)
        return x

    def forward(self, input_ids, images=None, attention_mask=None, labels=None, image_embd=None, mask=None,
                return_logits=False):
        """-> (logits (B, T, |V|) or None, loss or None). Labels are already shifted (make_labels): the logit at
        position t is compared with labels[t]. The head is applied only where labels != -100 unless logits are
        requested (the head is 49k x 960: most of the memory of the loss)."""
        x = self.embed(input_ids, images, image_embd)
        hidden, _ = self.decoder(x, attention_mask=attention_mask, mask=mask)  # (B, T, d_llm)
        logits = self.decoder.logits(hidden) if return_logits or labels is None else None
        loss = None
        if labels is not None:
            sel = labels != -100
            lg = logits[sel] if logits is not None else self.decoder.logits(hidden[sel])
            loss = F.cross_entropy(lg.float(), labels[sel])
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, images=None, attention_mask=None, image_embd=None, max_new_tokens=40,
                 eos_token_id=None):
        """Greedy decoding with a KV cache: the image goes through the ViT and the projector ONCE, in the prefill;
        every next step feeds one new token. Returns (B, n_new) ids; after <eos> a row is filled with <eos>."""
        x = self.embed(input_ids, images, image_embd)
        h, cache = self.decoder(x, attention_mask=attention_mask)              # prefill
        pos, out = x.shape[1], []
        done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for _ in range(max_new_tokens):
            logits = self.decoder.logits(h[:, -1]).float()
            if self.text_vocab_size is not None:
                logits[:, self.text_vocab_size:] = -float("inf")
            nxt = logits.argmax(-1)
            if eos_token_id is not None:
                nxt = torch.where(done, torch.full_like(nxt, eos_token_id), nxt)
                done |= nxt == eos_token_id
            out.append(nxt[:, None])
            if eos_token_id is not None and bool(done.all()):
                break
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones_like(nxt[:, None])], dim=1)
            h, cache = self.decoder(self.decoder.embed(nxt[:, None]), attention_mask=attention_mask,
                                    kv_cache=cache, start_pos=pos)              # decode: one position
            pos += 1
        return torch.cat(out, dim=1)


def build_vlm(vit_name="google/siglip2-base-patch16-512", lm_name="HuggingFaceTB/SmolLM2-360M-Instruct",
              factor=4, mode="shuffle", out_norm=False):
    """Pretrained ViT (SigLIP 2) + pretrained decoder (SmolLM2) + a NEW projector -> (model, ChatFormat)."""
    fmt = ChatFormat(AutoTokenizer.from_pretrained(lm_name))                   # 49152 + 66 tokens for SmolLM2
    vit = load_siglip_vision(vit_name)
    extra = max(0, fmt.vocab_size - AutoConfig.from_pretrained(lm_name).vocab_size)
    decoder = LanguageModel.from_pretrained(lm_name, extra_tokens=extra)
    projector = ModalityProjector(vit.patch_embed.proj.out_channels, decoder.cfg.hidden_dim, factor, mode, out_norm)
    fmt.n_image_tokens = projector.tokens_per_image(vit.patch_embed.num_patches)
    text_vocab = decoder.cfg.vocab_size - len(VLM_EXTRA_TOKENS)
    return VisionLanguageModel(vit, projector, decoder, fmt.image_token_id, text_vocab), fmt


# ----------------------------------------------------------------------------------------------------------------------
# A nanoVLM checkpoint in our modules
# ----------------------------------------------------------------------------------------------------------------------
def nanovlm_to_ours(sd, cfg):
    """Renames a nanoVLM state dict (models/vision_language_model.py) to our modules.

    vision_encoder.patch_embedding.conv -> vision_encoder.patch_embed.proj, .position_embedding -> .pos_embed,
    blocks.i.ln1/ln2 -> norm1/norm2, attn.qkv_proj -> attn.qkv, attn.out_proj -> attn.proj, layer_norm -> norm;
    decoder.* and MP.proj keep their names (our decoder uses the names of nanoVLM). The head is tied to the token
    embedding: safetensors stores the shared tensor once, under one of the two names.
    """
    out = {}
    for k, v in sd.items():
        if k.endswith("rotary_embd.inv_freq"):                     # recomputed from rope_theta
            continue
        n = k
        if k.startswith("vision_encoder."):
            n = (k.replace("patch_embedding.conv.", "patch_embed.proj.")
                  .replace("patch_embedding.position_embedding", "pos_embed")
                  .replace(".ln1.", ".norm1.").replace(".ln2.", ".norm2.")
                  .replace(".attn.qkv_proj.", ".attn.qkv.").replace(".attn.out_proj.", ".attn.proj.")
                  .replace("vision_encoder.layer_norm.", "vision_encoder.norm."))
        out[n] = v
    if "decoder.token_embedding.weight" not in out:
        out["decoder.token_embedding.weight"] = out["decoder.head.weight"]
    out.pop("decoder.head.weight", None)
    if out["vision_encoder.pos_embed"].ndim == 2:
        out["vision_encoder.pos_embed"] = out["vision_encoder.pos_embed"][None]
    return out


def model_from_nanovlm_config(cfg, vocab_size):
    vit = VisionTransformer(img_size=cfg["vit_img_size"], patch_size=cfg["vit_patch_size"], num_classes=0,
                            embed_dim=cfg["vit_hidden_dim"], depth=cfg["vit_n_blocks"], num_heads=cfg["vit_n_heads"],
                            mlp_ratio=cfg["vit_inter_dim"] / cfg["vit_hidden_dim"], global_pool="avg",
                            gelu_approx="tanh")
    lm_cfg = LMConfig(vocab_size=vocab_size, hidden_dim=cfg["lm_hidden_dim"], inter_dim=cfg["lm_inter_dim"],
                      n_blocks=cfg["lm_n_blocks"], n_heads=cfg["lm_n_heads"], n_kv_heads=cfg["lm_n_kv_heads"],
                      rope_theta=float(cfg["lm_re_base"]), rms_eps=cfg["lm_rms_eps"],
                      tie_weights=cfg.get("lm_tie_weights", True))
    projector = ModalityProjector(cfg["vit_hidden_dim"], cfg["lm_hidden_dim"], cfg["mp_pixel_shuffle_factor"])
    return vit, LanguageModel(lm_cfg), projector


def load_nanovlm(repo="lusxvr/nanoVLM-460M-8k"):
    """Loads a nanoVLM checkpoint from the Hub INTO OUR VisionTransformer / ModalityProjector / LanguageModel.

    Returns (model, ChatFormat, config dict). The checkpoint was trained on pixels in [0, 1] (nanoVLM's image
    processor has no normalization), so its images must be preprocessed WITHOUT the SigLIP normalization.
    """
    with open(hub_file(repo, "config.json")) as f:
        cfg = json.load(f)
    sd = nanovlm_to_ours(load_file(hub_file(repo, "model.safetensors")), cfg)
    vocab = sd["decoder.token_embedding.weight"].shape[0]
    vit, decoder, projector = model_from_nanovlm_config(cfg, vocab)
    extra = cfg.get("vlm_extra_tokens", VLM_EXTRA_TOKENS)
    fmt = ChatFormat(AutoTokenizer.from_pretrained(cfg.get("lm_tokenizer", cfg["lm_model_type"])),
                     n_image_tokens=cfg["mp_image_token_length"], global_token="global_image_token" in extra,
                     extra_tokens=extra)
    assert fmt.vocab_size == vocab, f"tokenizer has {fmt.vocab_size} tokens, the checkpoint {vocab}"
    model = VisionLanguageModel(vit, projector, decoder, fmt.image_token_id, vocab - len(extra))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "decoder.head.weight"]                # tied to the embedding
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return model.eval(), fmt, cfg


# ----------------------------------------------------------------------------------------------------------------------
# Does the model look at the image?
# ----------------------------------------------------------------------------------------------------------------------
def drop_image_positions(input_ids, attention_mask, labels, ids_to_drop):
    """Removes the placeholder (and image marker) positions from every row: the 'no image' input. Every row has the
    same number of such positions, so the batch stays rectangular."""
    keep = ~torch.isin(input_ids, torch.tensor(list(ids_to_drop), device=input_ids.device))
    B = input_ids.shape[0]
    n = int(keep[0].sum())
    assert bool((keep.sum(1) == n).all())
    return [t[keep].view(B, n) for t in (input_ids, attention_mask, labels)]


@torch.no_grad()
def visual_gaps(model, input_ids, attention_mask, labels, images=None, image_embd=None, drop_ids=None, seed=0):
    """Loss on the answer tokens with the real image tokens and with corrupted ones (the same text and labels):

    zeros: Z_v = 0; noise: Gaussian noise with the rms of Z_v; swap: the image of the neighbour in the batch;
    perm: the image tokens of every image in a random order; no_image: the placeholders removed from the text.
    Returns {variant: loss}; the gap of a variant is loss(variant) - loss(real)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if image_embd is None:
        image_embd = model.encode_images(images)
    z = image_embd

    def loss_with(zv):
        return model(input_ids, attention_mask=attention_mask, labels=labels, image_embd=zv)[1].item()

    noise = torch.randn(z.shape, generator=g).to(z.device, z.dtype) * z.float().pow(2).mean().sqrt().to(z.dtype)
    perm = torch.randperm(z.shape[1], generator=g).to(z.device)
    out = {"real": loss_with(z), "zeros": loss_with(torch.zeros_like(z)), "noise": loss_with(noise),
           "swap": loss_with(z.roll(1, dims=0)), "perm": loss_with(z[:, perm])}
    if drop_ids is not None:
        ids, am, lab = drop_image_positions(input_ids, attention_mask, labels, drop_ids)
        out["no_image"] = model(ids, attention_mask=am, labels=lab)[1].item()
    return out


@torch.no_grad()
def norm_ratio(model, input_ids, image_embd, ignore_ids=()):
    """r = mean L2 norm of the image tokens / mean L2 norm of the text embeddings of the batch."""
    text = ~torch.isin(input_ids, torch.tensor([model.image_token_id, *ignore_ids], device=input_ids.device))
    e = model.decoder.embed(input_ids)[text]
    return (image_embd.float().norm(dim=-1).mean() / e.float().norm(dim=-1).mean()).item()
