"""Connectors between a vision encoder and a language model (Module_3/Lecture_2/vlm_architectures.ipynb).

The three families of connectors (and the encoder-free baseline of the experiment), written from scratch on top of
the modules of Lecture 1 of this module (vision_transformer.py, language_model.py, vlm.py, vision_language.py):

* projection: every visual vector becomes a position of the LLM sequence -- pixel shuffle / average pooling + MLP
  (`vlm.ModalityProjector`) and the variants below (`merge_2d`, `avg_pool_2d`, `similarity_merge`);
* cross-attention: the LLM input stays text; `GatedXAttnDense` blocks (Flamingo, Llama 3.2 Vision) are inserted after
  every k-th layer of our decoder (`CrossAttentionDecoder`, `CrossAttentionVLM`);
* query-based: K learned queries compress the image into K vectors (`QFormer` of BLIP-2, `PerceiverResampler` of
  Flamingo / Idefics2); `blip2_attention_masks` are the three masks of the first BLIP-2 stage;
* encoder-free: raw pixel patches -> one linear layer -> LLM (`Patchify` + `PatchEmbedConnector`, Fuyu / Gemma 4 12B).

`build_vlm_with_connector` assembles any of them with SigLIP 2 + SmolLM2 (the protocol of train.py);
`decoder_attention_probs` recomputes the attention probabilities of our decoder ("where does the image live").
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from language_model import LanguageModel, apply_rope, make_attention_mask, rope_cos_sin
from vision_language import load_siglip_vision, pixel_shuffle
from vlm import VLM_EXTRA_TOKENS, ChatFormat, ModalityProjector, VisionLanguageModel, avg_pool_tokens

__all__ = [
    "pixel_shuffle", "avg_pool_tokens", "merge_2d", "avg_pool_2d", "similarity_merge", "ModalityProjector",
    "CrossAttention", "GatedXAttnDense", "last_image_mask", "CrossAttentionDecoder", "CrossAttentionVLM",
    "QFormerLayer", "QFormer", "blip2_attention_masks", "itc_similarity", "PerceiverResamplerLayer",
    "PerceiverResampler", "Patchify", "PatchEmbedConnector", "build_vlm_with_connector", "assemble_vlm",
    "connector_parameters",
    "gate_parameters", "prefill_hidden", "kv_cache_bytes", "decoder_attention_probs", "attention_share",
]


# ----------------------------------------------------------------------------------------------------------------------
# Projection: token-reduction variants (pixel shuffle and average pooling of Lecture 1 work on square grids)
# ----------------------------------------------------------------------------------------------------------------------
def merge_2d(x, h, w, m=2):
    """Spatial merge on an h x w grid (Qwen2-VL "merger", InternVL / SmolVLM pixel shuffle):
    (B, h*w, d) -> (B, (h/m)*(w/m), m*m*d). The m x m neighbours are concatenated in the order
    top-left, top-right, ..., bottom-right; nothing is lost, the numbers are only rearranged.
    For h == w this is exactly `pixel_shuffle(x, m)` of Lecture 1."""
    B, N, d = x.shape
    assert N == h * w and h % m == 0 and w % m == 0, (N, h, w, m)
    x = x.reshape(B, h // m, m, w // m, m, d).permute(0, 1, 3, 2, 4, 5)       # (B, h', w', m, m, d)
    return x.reshape(B, (h // m) * (w // m), m * m * d)


def avg_pool_2d(x, h, w, m=2):
    """The mean of every m x m block of an h x w grid (Gemma 3: 4 x 4, Gemma 4: 3 x 3):
    (B, h*w, d) -> (B, h*w/m^2, d)."""
    B, N, d = x.shape
    assert N == h * w and h % m == 0 and w % m == 0, (N, h, w, m)
    x = x.transpose(1, 2).reshape(B, d, h, w)
    return F.avg_pool2d(x, m).flatten(2).transpose(1, 2)


def similarity_merge(x, r, sizes=None, return_groups=False):
    """ToMe-like merging of visual tokens before the LLM, greedy and not tied to the grid: r times, the most similar
    pair (cosine) is replaced by its size-weighted mean. x: (N, d) -> (N - r, d), sizes (N - r,) = how many original
    tokens every output token represents. return_groups=True also returns groups (N,): the output token that every
    input token ended up in. O(N^2) per step: an illustration, not an efficient implementation."""
    x = x.float().clone()
    sizes = torch.ones(len(x)) if sizes is None else sizes.float().clone()
    groups = torch.arange(len(x))
    for _ in range(r):
        xn = F.normalize(x, dim=-1)
        sim = xn @ xn.T
        sim.fill_diagonal_(-float("inf"))
        i, j = divmod(int(sim.argmax()), len(x))                               # the first maximum in row-major order
        i, j = min(i, j), max(i, j)
        merged = (x[i] * sizes[i] + x[j] * sizes[j]) / (sizes[i] + sizes[j])
        x[i], sizes[i] = merged, sizes[i] + sizes[j]
        keep = torch.arange(len(x)) != j
        x, sizes = x[keep], sizes[keep]
        groups[groups == j] = i
        groups[groups > j] -= 1
    return (x, sizes, groups) if return_groups else (x, sizes)


# ----------------------------------------------------------------------------------------------------------------------
# Cross-attention (the operation shared by cross-attention, Q-Former and Perceiver Resampler)
# ----------------------------------------------------------------------------------------------------------------------
class CrossAttention(nn.Module):
    """Multi-head attention with queries from `x` (B, T, d_q) and keys / values from `memory` (B, N, d_kv).

    allow: (B, T, N) bool, True = query t may attend to memory vector n (None: everything is allowed).
    with_self_kv=True (Perceiver Resampler): the queries' own inputs x are ALSO keys and values, computed with the
    same W_k, W_v (needs d_q == d_kv); one softmax over the N + T keys.
    kv: precomputed (k, v) of the memory (`self.kv(memory)`) -- the image keys / values do not depend on the text and
    are computed once per image (cached during generation).
    """

    def __init__(self, d_q, d_kv, n_heads=1, d_head=None, d_out=None, bias=False):
        super().__init__()
        d_head = d_head or d_q // n_heads
        self.n_heads, self.d_head = n_heads, d_head
        self.q = nn.Linear(d_q, n_heads * d_head, bias=bias)                   # W_q
        self.k = nn.Linear(d_kv, n_heads * d_head, bias=bias)                  # W_k
        self.v = nn.Linear(d_kv, n_heads * d_head, bias=bias)                  # W_v (values U in the lecture)
        self.o = nn.Linear(n_heads * d_head, d_out or d_q, bias=bias)          # W_o

    def _heads(self, t):                                                       # (B, L, h*d) -> (B, h, L, d)
        B, L, _ = t.shape
        return t.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

    def kv(self, memory):
        return self._heads(self.k(memory)), self._heads(self.v(memory))

    def forward(self, x, memory=None, allow=None, kv=None, with_self_kv=False, return_probs=False):
        B, T, _ = x.shape
        q = self._heads(self.q(x))                                             # (B, h, T, d)
        k, v = kv if kv is not None else self.kv(memory)                       # (B, h, N, d)
        if with_self_kv:
            k_s, v_s = self.kv(x)
            k, v = torch.cat([k, k_s], dim=2), torch.cat([v, v_s], dim=2)
            if allow is not None:
                allow = torch.cat([allow, torch.ones(B, T, T, dtype=torch.bool, device=x.device)], dim=-1)
        mask = allow[:, None] if allow is not None else None                    # (B, 1, T, N[+T])
        if return_probs:
            s = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)               # (B, h, T, N[+T])
            if mask is not None:
                s = s.masked_fill(~mask, float("-inf"))
            p = s.softmax(-1)
            y = p @ v
        else:
            y = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask)
        out = self.o(y.transpose(1, 2).reshape(B, T, -1))
        return (out, p) if return_probs else out


# ----------------------------------------------------------------------------------------------------------------------
# Cross-attention-based VLM: gated xattn-dense blocks inside OUR decoder
# ----------------------------------------------------------------------------------------------------------------------
class GatedXAttnDense(nn.Module):
    """One Flamingo "gated xattn-dense" block. H: (B, T, d_llm) text states; V: (B, N, d_v) visual vectors;
    allow: (B, T, N) or (B, T) bool (which text positions see the image).

        H'  = H  + tanh(alpha) * CrossAttn(LN(H), V)        alpha = 0 at init
        H'' = H' + tanh(beta)  * FFN(LN(H'))                beta  = 0 at init

    Rows that see no image get NEITHER the attention output NOR the FFN output (Llama 3.2 Vision multiplies both by
    the "row has an image" mask), so a text-only request goes through the block unchanged for any alpha, beta.
    """

    def __init__(self, d_llm, d_v, n_heads=1, d_head=None, ffn_mult=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_llm), nn.LayerNorm(d_llm)
        self.attn = CrossAttention(d_llm, d_v, n_heads, d_head, d_out=d_llm)
        self.ffn = nn.Sequential(nn.Linear(d_llm, ffn_mult * d_llm), nn.GELU(), nn.Linear(ffn_mult * d_llm, d_llm))
        self.alpha = nn.Parameter(torch.zeros(1))                                # attention gate: closed at init
        self.beta = nn.Parameter(torch.zeros(1))                                 # FFN gate: closed at init

    def kv(self, V):
        return self.attn.kv(V)

    def forward(self, H, V=None, allow=None, kv=None, return_probs=False):
        B, T, _ = H.shape
        N = kv[0].shape[2] if kv is not None else V.shape[1]
        if allow is None:
            allow = torch.ones(B, T, N, dtype=torch.bool, device=H.device)
        elif allow.dim() == 2:
            allow = allow[:, :, None].expand(B, T, N)
        has_img = allow.any(-1, keepdim=True)                                   # (B, T, 1)
        safe = allow | ~has_img                       # a fully masked row would give NaN; its output is zeroed below
        res = self.attn(self.ln1(H), V, safe, kv, return_probs=return_probs)
        Y, P = res if return_probs else (res, None)
        g = has_img.to(H.dtype)
        H = H + torch.tanh(self.alpha).to(H.dtype) * (Y.to(H.dtype) * g)
        H = H + torch.tanh(self.beta).to(H.dtype) * (self.ffn(self.ln2(H)).to(H.dtype) * g)
        return (H, P) if return_probs else H


def last_image_mask(img_index_of_token, img_index_of_patch):
    """Flamingo: a text token sees only the patches of the LAST image before it.
    img_index_of_token: (B, T), -1 before the first image; img_index_of_patch: (B, N) -> allow (B, T, N) bool."""
    return img_index_of_token.unsqueeze(-1) == img_index_of_patch.unsqueeze(1)


class CrossAttentionDecoder(nn.Module):
    """Our LanguageModel (language_model.py, usually frozen) + a GatedXAttnDense block AFTER every `every`-th layer.

    With 32 layers and every=4 the blocks sit after layers 3, 7, ..., 31 (8 blocks), the same ratio as in
    Llama 3.2 11B Vision (8 cross-attention layers in a stack of 40). The block width follows the LLM: n_heads and
    d_head of its self-attention. The decoder is a drop-in replacement of LanguageModel: forward(x, attention_mask,
    kv_cache, start_pos, mask) + memory (B, N, d_v) or memory_kv (one (k, v) per block) + allow (B, T) bool.
    """

    def __init__(self, lm: LanguageModel, d_v, every=4, n_heads=None, d_head=None, ffn_mult=4):
        super().__init__()
        self.lm, self.cfg = lm, lm.cfg
        self.xattn_after = [i for i in range(lm.cfg.n_blocks) if (i + 1) % every == 0]
        self.xattn = nn.ModuleList([
            GatedXAttnDense(lm.cfg.hidden_dim, d_v, n_heads or lm.cfg.n_heads, d_head or lm.cfg.head_dim, ffn_mult)
            for _ in self.xattn_after])
        self._slot = {layer: j for j, layer in enumerate(self.xattn_after)}

    def embed(self, input_ids):
        return self.lm.embed(input_ids)

    def logits(self, hidden):
        return self.lm.logits(hidden)

    def memory_kv(self, memory):
        return [blk.kv(memory) for blk in self.xattn]

    def forward(self, x, attention_mask=None, kv_cache=None, start_pos=0, mask=None, memory=None, allow=None,
                memory_kv=None):
        B, T, _ = x.shape
        T_total = start_pos + T
        position_ids = torch.arange(start_pos, T_total, device=x.device)[None].expand(B, -1)
        cos, sin = rope_cos_sin(position_ids, self.cfg.head_dim, self.cfg.rope_theta, device=x.device)
        if mask is None:
            mask = make_attention_mask(T, T_total, attention_mask, device=x.device)
        if memory_kv is None and memory is not None:
            memory_kv = self.memory_kv(memory)
        kv_cache = kv_cache if kv_cache is not None else [None] * len(self.lm.blocks)
        new_cache = []
        for i, (block, cache) in enumerate(zip(self.lm.blocks, kv_cache)):
            x, cache = block(x, cos, sin, mask, cache)
            new_cache.append(cache)
            if memory_kv is not None and i in self._slot:
                j = self._slot[i]
                x = self.xattn[j](x, allow=allow, kv=memory_kv[j])
        return self.lm.norm(x), new_cache


class CrossAttentionVLM(nn.Module):
    """ViT -> (optional memory projection) -> visual memory V (B, N, d_v) read by the xattn blocks of the decoder.

    The text keeps ONE placeholder token per image (as <|image|> in Llama 3.2 Vision): it marks where the image is,
    and the positions from it on see the image in cross-attention (one image per sequence in this implementation).
    The interface is the one of vlm.VisionLanguageModel: encode_images, forward(..., image_embd=...), generate, so the
    training loop and the evaluation of train.py (and vlm.visual_gaps) work unchanged. Here image_embd = V.
    """

    def __init__(self, vision_encoder, decoder: CrossAttentionDecoder, image_token_id, text_vocab_size=None,
                 memory_proj=None):
        super().__init__()
        self.vision_encoder, self.decoder = vision_encoder, decoder
        self.MP = memory_proj if memory_proj is not None else nn.Identity()
        self.image_token_id, self.text_vocab_size = image_token_id, text_vocab_size

    def encode_images(self, images):
        return self.MP(self.vision_encoder.forward_features(images))              # (B, N, d_v)

    def sees_image(self, input_ids):
        """(B, T) bool: the positions at and after the image placeholder."""
        return (input_ids == self.image_token_id).long().cumsum(-1) > 0

    def connector_parameters(self):
        return list(self.MP.parameters()) + list(self.decoder.xattn.parameters())

    def forward(self, input_ids, images=None, attention_mask=None, labels=None, image_embd=None, mask=None,
                return_logits=False):
        x = self.decoder.embed(input_ids)
        if image_embd is None and images is not None:
            image_embd = self.encode_images(images)
        allow = self.sees_image(input_ids) if image_embd is not None else None
        hidden, _ = self.decoder(x, attention_mask=attention_mask, mask=mask, memory=image_embd, allow=allow)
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
        """Greedy decoding: the image keys / values of every block are computed ONCE (memory_kv), the text uses the
        usual KV cache of the decoder. New tokens see the image if their row has one."""
        x = self.decoder.embed(input_ids)
        if image_embd is None and images is not None:
            image_embd = self.encode_images(images)
        mkv = self.decoder.memory_kv(image_embd) if image_embd is not None else None
        allow = self.sees_image(input_ids)
        row_has = allow.any(-1, keepdim=True)                                     # (B, 1)
        h, cache = self.decoder(x, attention_mask=attention_mask, allow=allow, memory_kv=mkv)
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
            h, cache = self.decoder(self.decoder.embed(nxt[:, None]), attention_mask=attention_mask, kv_cache=cache,
                                    start_pos=pos, allow=row_has, memory_kv=mkv)
            pos += 1
        return torch.cat(out, dim=1)


# ----------------------------------------------------------------------------------------------------------------------
# Query-based: Q-Former (BLIP-2) and Perceiver Resampler (Flamingo, Idefics2)
# ----------------------------------------------------------------------------------------------------------------------
class FeedForward(nn.Sequential):
    def __init__(self, d, mult=4):
        super().__init__(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))


class QFormerLayer(nn.Module):
    """Learned queries Q (B, K, d): self-attention among the queries -> cross-attention to the patches V -> FFN.
    Pre-norm residual blocks (BLIP-2 initializes the Q-Former from BERT, which is post-norm, and inserts the
    cross-attention every other layer; the structure is the same)."""

    def __init__(self, d, d_v, n_heads=12, ffn_mult=4, cross=True):
        super().__init__()
        self.ln_self, self.self_attn = nn.LayerNorm(d), CrossAttention(d, d, n_heads)
        self.ln_cross = nn.LayerNorm(d) if cross else None
        self.cross_attn = CrossAttention(d, d_v, n_heads, d_out=d) if cross else None
        self.ln_ffn, self.ffn = nn.LayerNorm(d), FeedForward(d, ffn_mult)

    def forward(self, Q, V):
        h = self.ln_self(Q)
        Q = Q + self.self_attn(h, h)                                              # Q~ = Q + SelfAttn(Q)
        if self.cross_attn is not None:
            Q = Q + self.cross_attn(self.ln_cross(Q), V)                          # Q_1 = Q~ + (P U) W_o
        return Q + self.ffn(self.ln_ffn(Q))                                       # Q_2 = Q_1 + FFN(Q_1)


class QFormer(nn.Module):
    """V (B, N, d_v) -> Z (B, K, d_llm). K = n_queries learned queries, the same for every image (BLIP-2: K = 32,
    d = 768). The text branch of BLIP-2 (used by the ITC / ITM / ITG losses of stage 1) is not implemented."""

    def __init__(self, d_v, d_llm, n_queries=32, d=768, depth=2, n_heads=12, ffn_mult=4, cross_every=1):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)            # Q_0
        self.layers = nn.ModuleList([QFormerLayer(d, d_v, n_heads, ffn_mult, cross=(i % cross_every == 0))
                                     for i in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d_llm)                                             # W_fc: to the width of the LLM

    def tokens_per_image(self, n_patches=None):
        return self.queries.shape[0]

    def forward(self, V):
        Q = self.queries[None].expand(V.shape[0], -1, -1)
        for layer in self.layers:
            Q = layer(Q, V)
        return self.fc(self.norm(Q))


def blip2_attention_masks(K, T):
    """The three self-attention masks of BLIP-2 stage 1 over [K queries | T text tokens] (True = row may see column):
    ITC -- queries and text do not see each other; ITM -- everything sees everything;
    ITG -- queries see queries only, text sees all queries and the previous text (causal)."""
    n = K + T
    q = torch.zeros(n, dtype=torch.bool)
    q[:K] = True
    t = ~q
    itc = (q[:, None] & q[None]) | (t[:, None] & t[None])
    itm = torch.ones(n, n, dtype=torch.bool)
    causal_text = torch.tril(torch.ones(n, n, dtype=torch.bool)) & t[:, None] & t[None]
    itg = (q[:, None] & q[None]) | (t[:, None] & q[None]) | causal_text
    return {"ITC": itc, "ITM": itm, "ITG": itg}


def itc_similarity(Zq, t_cls):
    """BLIP-2 ITC: the similarity of an (image, text) pair = max over the K query outputs of the cosine.
    Zq: (B_img, K, d), t_cls: (B_txt, d) -> (B_img, B_txt)."""
    Zq, t = F.normalize(Zq, dim=-1), F.normalize(t_cls, dim=-1)
    return torch.einsum("ikd,jd->ijk", Zq, t).max(-1).values


class PerceiverResamplerLayer(nn.Module):
    """Latents L (B, K, d) attend to [patches V ; the latents themselves] with ONE softmax (keys and values of both
    are computed with the same W_k, W_v), then an FFN. As in Flamingo: separate LayerNorms for the media and the
    latents."""

    def __init__(self, d, n_heads=12, ffn_mult=4):
        super().__init__()
        self.ln_media, self.ln_latents = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CrossAttention(d, d, n_heads)
        self.ln_ffn, self.ffn = nn.LayerNorm(d), FeedForward(d, ffn_mult)

    def forward(self, L, V):
        L = L + self.attn(self.ln_latents(L), self.ln_media(V), with_self_kv=True)
        return L + self.ffn(self.ln_ffn(L))


class PerceiverResampler(nn.Module):
    """V (B, N, d_v) -> (B, n_latents, d_out): any number of patches -> a fixed number of tokens.
    d_out != None adds the linear layer into the width of the LLM (the "resampler + linear" connector)."""

    def __init__(self, d_v, n_latents=64, depth=2, n_heads=12, ffn_mult=4, d_out=None, out_init_std=0.02):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(n_latents, d_v) * 0.02)          # L_0
        self.layers = nn.ModuleList([PerceiverResamplerLayer(d_v, n_heads, ffn_mult) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_v)
        self.proj = nn.Linear(d_v, d_out, bias=False) if d_out is not None else None
        if self.proj is not None:
            nn.init.normal_(self.proj.weight, std=out_init_std)

    def tokens_per_image(self, n_patches=None):
        return self.latents.shape[0]

    def forward(self, V):
        L = self.latents[None].expand(V.shape[0], -1, -1).to(V.dtype)
        for layer in self.layers:
            L = layer(L, V)
        L = self.norm(L)
        return self.proj(L) if self.proj is not None else L


# ----------------------------------------------------------------------------------------------------------------------
# Encoder-free: raw pixel patches straight into the LLM
# ----------------------------------------------------------------------------------------------------------------------
def patchify(img, p):
    """(B, c, H, W) -> (B, (H/p)*(W/p), c*p*p): patches in reading order, every patch flattened channel-first."""
    B, c, H, W = img.shape
    assert H % p == 0 and W % p == 0, (H, W, p)
    x = img.unfold(2, p, p).unfold(3, p, p)                                      # (B, c, R, C, p, p)
    return x.permute(0, 2, 3, 1, 4, 5).reshape(B, (H // p) * (W // p), c * p * p)


class Patchify(nn.Module):
    """The "vision encoder" of an encoder-free model: no parameters, only cutting into patches. Has the
    forward_features interface of our ViT, so it plugs into vlm.VisionLanguageModel."""

    def __init__(self, patch=32):
        super().__init__()
        self.patch = patch

    def forward_features(self, img):
        return patchify(img, self.patch)


class PatchEmbedConnector(nn.Module):
    """Pixel patches (B, R*C, c*p*p) or images (B, c, H, W) -> patch tokens (B, R*C, d_llm):

        z_(r,c) = LN(W_e x_(r,c) + row_r + col_c)

    W_e is the only "visual" layer; row / col are learned 2D position embeddings; the LayerNorm brings every patch
    token to one scale (gain_init: e.g. the rms of the LLM's token embeddings, so that patch tokens and words are
    of the same size). For a flat input the grid is assumed square, or given by grid=(R, C)."""

    def __init__(self, patch, d_llm, in_chans=3, max_grid=64, norm=True, gain_init=1.0, pos_init_std=0.02):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(patch * patch * in_chans, d_llm)                    # W_e
        self.row, self.col = nn.Embedding(max_grid, d_llm), nn.Embedding(max_grid, d_llm)
        nn.init.normal_(self.row.weight, std=pos_init_std)
        nn.init.normal_(self.col.weight, std=pos_init_std)
        self.norm = nn.LayerNorm(d_llm) if norm else None
        if self.norm is not None:
            nn.init.constant_(self.norm.weight, gain_init)

    def tokens_per_image(self, n_patches):
        return n_patches

    def forward(self, x, grid=None):
        if x.dim() == 4:
            R, C = x.shape[2] // self.patch, x.shape[3] // self.patch
            x = patchify(x, self.patch)
        else:
            R, C = grid if grid is not None else (int(math.isqrt(x.shape[1])),) * 2
            assert R * C == x.shape[1], (R, C, x.shape)
        r = torch.arange(R, device=x.device).repeat_interleave(C)
        c = torch.arange(C, device=x.device).repeat(R)
        z = self.proj(x) + self.row(r) + self.col(c)
        return self.norm(z) if self.norm is not None else z


# ----------------------------------------------------------------------------------------------------------------------
# Assembly with SigLIP 2 + SmolLM2 (the models of Lecture 1)
# ----------------------------------------------------------------------------------------------------------------------
CONNECTORS = ("projection", "xattn", "resampler", "patch")


def build_vlm_with_connector(connector="projection", vit_name="google/siglip2-base-patch16-512",
                             lm_name="HuggingFaceTB/SmolLM2-360M-Instruct", **kwargs):
    """Pretrained ViT (SigLIP 2: 1024 patch vectors of width 768 for 512 x 512) + pretrained decoder (SmolLM2-360M:
    32 layers of width 960) + a NEW connector (see `assemble_vlm`) -> (model, ChatFormat)."""
    assert connector in CONNECTORS, connector
    fmt = ChatFormat(AutoTokenizer.from_pretrained(lm_name))                    # + the special tokens of nanoVLM
    extra = max(0, fmt.vocab_size - AutoConfig.from_pretrained(lm_name).vocab_size)
    decoder = LanguageModel.from_pretrained(lm_name, extra_tokens=extra)
    vit = None if connector == "patch" else load_siglip_vision(vit_name)
    return assemble_vlm(connector, vit, decoder, fmt, **kwargs)


def assemble_vlm(connector, vit, decoder, fmt, factor=4, projector="mlp", every=4, n_latents=64, resampler_depth=2,
                 resampler_heads=12, patch=32, image_size=512):
    """Puts a NEW connector between a ViT (our VisionTransformer, or None for "patch") and a decoder (our
    LanguageModel) and fixes the number of image placeholders of the ChatFormat.

    projection: vlm.ModalityProjector (pixel shuffle k=`factor` + `projector` = "mlp" | "shuffle" | "avgpool");
    xattn:      GatedXAttnDense after every `every`-th decoder layer; one <|image|> placeholder in the text;
    resampler:  PerceiverResampler (`n_latents` latents, `resampler_depth` layers) + linear into the LLM width;
    patch:      no ViT: `patch` x `patch` x 3 pixel patches of the `image_size` image -> PatchEmbedConnector -> LLM.
    """
    assert connector in CONNECTORS, connector
    text_vocab = decoder.cfg.vocab_size - len(VLM_EXTRA_TOKENS)
    d_llm = decoder.cfg.hidden_dim
    if connector == "patch":
        assert image_size % patch == 0
        grid = image_size // patch
        gain = decoder.token_embedding.weight.detach().float().pow(2).mean().sqrt().item()   # rms of a word vector
        mp = PatchEmbedConnector(patch, d_llm, max_grid=grid, gain_init=gain)
        fmt.n_image_tokens = grid * grid
        return VisionLanguageModel(Patchify(patch), mp, decoder, fmt.image_token_id, text_vocab), fmt
    d_v, n_patches = vit.patch_embed.proj.out_channels, vit.patch_embed.num_patches
    if connector == "xattn":
        fmt.n_image_tokens, fmt.global_token = 1, False
        dec = CrossAttentionDecoder(decoder, d_v, every=every)
        return CrossAttentionVLM(vit, dec, fmt.image_token_id, text_vocab), fmt
    if connector == "projection":
        mp = ModalityProjector(d_v, d_llm, factor, projector)
    else:
        mp = PerceiverResampler(d_v, n_latents, resampler_depth, n_heads=resampler_heads, d_out=d_llm)
    fmt.n_image_tokens = mp.tokens_per_image(n_patches)
    return VisionLanguageModel(vit, mp, decoder, fmt.image_token_id, text_vocab), fmt


def connector_parameters(model):
    """What is new (and trained) in a VLM: the projector / resampler / patch embedding, or the xattn blocks."""
    if hasattr(model, "connector_parameters"):
        return model.connector_parameters()
    return list(model.MP.parameters())


def gate_parameters(model):
    """The tanh gates alpha, beta of all xattn blocks ([] for the other connectors)."""
    if not isinstance(model, CrossAttentionVLM):
        return []
    return [p for blk in model.decoder.xattn for p in (blk.alpha, blk.beta)]


def prefill_hidden(model, input_ids, image_embd, attention_mask=None):
    """The prefill of the decoder (all prompt positions at once) for any connector -> hidden states (B, T, d)."""
    if isinstance(model, CrossAttentionVLM):
        x = model.decoder.embed(input_ids)
        return model.decoder(x, attention_mask=attention_mask, memory=image_embd,
                             allow=model.sees_image(input_ids))[0]
    return model.decoder(model.embed(input_ids, image_embd=image_embd), attention_mask=attention_mask)[0]


def kv_cache_bytes(lm_cfg, n_positions, n_xattn_blocks=0, n_memory=0, d_attn=None, bytes_per_number=2):
    """Inference memory of one sequence: the KV cache of the decoder, 2 * n_layers * n_kv * d_head numbers per
    position, + the image keys / values of the xattn blocks, 2 * n_blocks * N_img * d_attn numbers (computed once)."""
    per_pos = 2 * lm_cfg.n_blocks * lm_cfg.n_kv_heads * lm_cfg.head_dim
    d_attn = d_attn or lm_cfg.n_heads * lm_cfg.head_dim
    return bytes_per_number * (per_pos * n_positions + 2 * n_xattn_blocks * n_memory * d_attn)


# ----------------------------------------------------------------------------------------------------------------------
# Where does the image live inside the LLM? Attention probabilities of our decoder
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def decoder_attention_probs(decoder: LanguageModel, x, attention_mask=None, mask=None):
    """Runs our LanguageModel on inputs_embeds x (B, T, d) and returns the attention probabilities of every layer,
    a list of (B, n_heads, T, T) float tensors. SDPA does not return them, so q and k are recomputed from the input
    of every block (same RoPE, same GQA, same mask) -- the forward itself is the usual one."""
    B, T, _ = x.shape
    cfg = decoder.cfg
    position_ids = torch.arange(T, device=x.device)[None].expand(B, -1)
    cos, sin = rope_cos_sin(position_ids, cfg.head_dim, cfg.rope_theta, device=x.device)
    if mask is None:
        mask = make_attention_mask(T, T, attention_mask, device=x.device)
    probs = []
    for block in decoder.blocks:
        a, h = block.attn, block.norm1(x)
        q = a.q_proj(h).view(B, T, a.n_heads, a.head_dim).transpose(1, 2)
        k = a.k_proj(h).view(B, T, a.n_kv_heads, a.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(a.n_heads // a.n_kv_heads, dim=1)
        s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(a.head_dim)
        probs.append(s.masked_fill(~mask, float("-inf")).softmax(-1))
        x, _ = block(x, cos, sin, mask)
    return probs


def attention_share(probs, query_mask, key_mask):
    """Mean over heads and over the query positions of the attention mass on the key positions:
    probs: list of (B, h, T, T); query_mask, key_mask: (B, T) bool -> tensor (n_layers,)."""
    out = []
    for p in probs:
        mass = (p * key_mask[:, None, None, :].to(p.dtype)).sum(-1).mean(1)       # (B, T)
        out.append(mass[query_mask].mean())
    return torch.stack(out)
