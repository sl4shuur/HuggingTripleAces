"""A LLaMA-style decoder-only language model written from scratch (Module_3/Lecture_1/vlm_from_scratch.ipynb).

The architecture is the one of SmolLM2 (and LLaMA, Mistral, Qwen2): pre-norm blocks with RMSNorm, rotary position
embeddings (RoPE), grouped-query attention (GQA) with a KV cache and a SwiGLU MLP; the output head shares its
weights with the token embedding. Module names follow nanoVLM (models/language_model.py), and
`LanguageModel.from_pretrained` copies the weights of a HuggingFace LLaMA-type checkpoint into it.

The model takes VECTORS, not token ids: `forward(x)` expects `inputs_embeds` of shape (B, T, d). Use `embed(ids)` to
look the ids up and `logits(h)` to apply the head. This is what a VLM needs: image tokens are vectors that have no row
in the embedding table.
"""
import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig


@dataclass
class LMConfig:
    vocab_size: int = 49152          # SmolLM2 tokenizer (the VLM adds its special tokens on top)
    hidden_dim: int = 960
    inter_dim: int = 2560
    n_blocks: int = 32
    n_heads: int = 15
    n_kv_heads: int = 5
    rope_theta: float = 100000.0
    rms_eps: float = 1e-5
    tie_weights: bool = True

    @property
    def head_dim(self):
        return self.hidden_dim // self.n_heads


# ----------------------------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """y = g * x / rms(x), rms(x) = sqrt(mean(x^2) + eps). No mean subtraction and no bias (unlike LayerNorm).

    Computed in fp32 and cast back, exactly like LlamaRMSNorm in transformers (matters in bf16).
    """

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cos_sin(position_ids, head_dim, theta, device=None):
    """Rotary embedding tables. position_ids: (B, T) -> cos, sin: (B, T, head_dim).

    Pair i of channels (i, i + head_dim/2) is rotated by the angle pos * theta^(-2i/head_dim).
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = position_ids.float()[..., None] * inv_freq                          # (B, T, head_dim / 2)
    emb = torch.cat([freqs, freqs], dim=-1)                                       # (B, T, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """x: (B, h, T, d); cos, sin: (B, T, d). Rotates every pair of channels by its position-dependent angle."""
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    return x * cos + rotate_half(x) * sin


def make_attention_mask(T_q, T_kv, pad_mask=None, device=None):
    """Boolean mask (B or 1, 1, T_q, T_kv), True = may attend.

    The T_q queries are the LAST T_q positions of the T_kv keys (T_kv - T_q of them are already in the KV cache), so
    query i may see keys j <= T_kv - T_q + i (causal). pad_mask: (B, T_kv) with 1 for real tokens and 0 for padding:
    padding columns are closed. Every query may always see itself, so that a padding row is never fully masked
    (a fully masked row would give NaN in softmax; its output is never used anyway).
    """
    q_pos = torch.arange(T_kv - T_q, T_kv, device=device)[:, None]
    k_pos = torch.arange(T_kv, device=device)[None, :]
    causal = k_pos <= q_pos                                                       # (T_q, T_kv)
    mask = causal[None, None]
    if pad_mask is not None:
        mask = mask & pad_mask.bool()[:, None, None, :T_kv]
    return mask | (k_pos == q_pos)[None, None]


class LanguageModelGroupedQueryAttention(nn.Module):
    """Causal self-attention with n_heads query heads sharing n_kv_heads key/value heads (GQA) and a KV cache."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        assert cfg.hidden_dim % cfg.n_heads == 0 and cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.hidden_dim, bias=False)

    def forward(self, x, cos, sin, mask, cache=None):
        """x: (B, T, d) new positions; cache: None or (k, v) of the previous positions, each (B, n_kv, T_past, d_h).
        mask: (B or 1, 1, T, T_past + T) boolean. Returns (B, T, d) and the updated cache."""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)      # (B, h, T, d_h)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)   # (B, h_kv, T, d_h)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)       # rotate by the absolute position
        if cache is not None:                                         # keys/values of the past are already rotated
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        groups = self.n_heads // self.n_kv_heads                      # every K/V head serves `groups` query heads
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # softmax(q k^T / sqrt(d_h)) v
        return self.out_proj(y.transpose(1, 2).reshape(B, T, -1)), new_cache


class LanguageModelMLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_dim, cfg.inter_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.inter_dim, bias=False)
        self.down_proj = nn.Linear(cfg.inter_dim, cfg.hidden_dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LanguageModelBlock(nn.Module):
    """Pre-norm decoder block: x + Attn(RMSNorm(x)), then x + MLP(RMSNorm(x))."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_dim, cfg.rms_eps)
        self.attn = LanguageModelGroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg.hidden_dim, cfg.rms_eps)
        self.mlp = LanguageModelMLP(cfg)

    def forward(self, x, cos, sin, mask, cache=None):
        a, cache = self.attn(self.norm1(x), cos, sin, mask, cache)
        x = x + a
        return x + self.mlp(self.norm2(x)), cache


# ----------------------------------------------------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------------------------------------------------
class LanguageModel(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.blocks = nn.ModuleList([LanguageModelBlock(cfg) for _ in range(cfg.n_blocks)])
        self.norm = RMSNorm(cfg.hidden_dim, cfg.rms_eps)
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tie_weights:
            self.head.weight = self.token_embedding.weight            # E is both the input table and the head

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed(self, input_ids):
        return self.token_embedding(input_ids)                        # (B, T) -> (B, T, d)

    def logits(self, hidden):
        return self.head(hidden)                                      # (B, T, d) -> (B, T, |V|)

    def forward(self, x, attention_mask=None, kv_cache=None, start_pos=0, mask=None):
        """x: inputs_embeds (B, T, d). attention_mask: (B, T_total) padding mask over ALL positions incl. cached ones.
        kv_cache: None (prefill) or the list returned by the previous call. start_pos: position of x[:, 0].
        mask: optional explicit boolean mask (B or 1, 1, T, T_total) that replaces the causal + padding mask
        (e.g. bidirectional attention inside the image). Returns hidden states (B, T, d) after the final norm and the
        new cache (one (k, v) per block)."""
        B, T, _ = x.shape
        T_total = start_pos + T
        position_ids = torch.arange(start_pos, T_total, device=x.device)[None].expand(B, -1)
        cos, sin = rope_cos_sin(position_ids, self.cfg.head_dim, self.cfg.rope_theta, device=x.device)
        if mask is None:
            mask = make_attention_mask(T, T_total, attention_mask, device=x.device)
        kv_cache = kv_cache if kv_cache is not None else [None] * len(self.blocks)
        new_cache = []
        for block, cache in zip(self.blocks, kv_cache):
            x, cache = block(x, cos, sin, mask, cache)
            new_cache.append(cache)
        return self.norm(x), new_cache

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=30, eos_token_id=None, use_cache=True, attention_mask=None):
        """Greedy decoding from token ids (B, T). With use_cache=False the whole sequence is recomputed at every step
        (the reference to check the KV cache). Returns the new ids (B, <= max_new_tokens)."""
        x = self.embed(input_ids)
        h, cache = self(x, attention_mask=attention_mask)
        pos, new = x.shape[1], []
        for _ in range(max_new_tokens):
            nxt = self.logits(h[:, -1]).argmax(-1, keepdim=True)          # (B, 1)
            new.append(nxt)
            if eos_token_id is not None and bool((torch.cat(new, 1) == eos_token_id).any(1).all()):
                break
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones_like(nxt)], dim=1)
            if use_cache:
                h, cache = self(self.embed(nxt), attention_mask=attention_mask, kv_cache=cache, start_pos=pos)
            else:
                x = torch.cat([x, self.embed(nxt)], dim=1)
                h, _ = self(x, attention_mask=attention_mask)
            pos += 1
        return torch.cat(new, dim=1)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, name="HuggingFaceTB/SmolLM2-360M-Instruct", extra_tokens=0):
        """Copies the weights of a HuggingFace LLaMA-type checkpoint (SmolLM2, LLaMA, ...) into our LanguageModel.

        The same name mapping as nanoVLM (models/language_model.py). `extra_tokens` new rows (special tokens of the
        VLM) are appended to the embedding table, initialised N(0, 0.02^2) as in nanoVLM.
        """
        hf = AutoConfig.from_pretrained(name)
        cfg = LMConfig(vocab_size=hf.vocab_size + extra_tokens, hidden_dim=hf.hidden_size,
                       inter_dim=hf.intermediate_size, n_blocks=hf.num_hidden_layers,
                       n_heads=hf.num_attention_heads, n_kv_heads=hf.num_key_value_heads,
                       rope_theta=hf_rope_theta(hf), rms_eps=hf.rms_norm_eps,
                       tie_weights=bool(getattr(hf, "tie_word_embeddings", True)))
        assert getattr(hf, "head_dim", cfg.head_dim) == cfg.head_dim, "head_dim != hidden / heads is not supported"
        model = cls(cfg)
        try:   # sharded checkpoints have an index file, small ones a single model.safetensors
            with open(hub_file(name, "model.safetensors.index.json")) as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        except Exception:
            files = ["model.safetensors"]
        mapping = {"model.embed_tokens.weight": "token_embedding.weight", "model.norm.weight": "norm.weight"}
        if not cfg.tie_weights:
            mapping["lm_head.weight"] = "head.weight"
        for i in range(cfg.n_blocks):
            a, b = f"model.layers.{i}.", f"blocks.{i}."
            for src, dst in [("self_attn.q_proj", "attn.q_proj"), ("self_attn.k_proj", "attn.k_proj"),
                             ("self_attn.v_proj", "attn.v_proj"), ("self_attn.o_proj", "attn.out_proj"),
                             ("mlp.gate_proj", "mlp.gate_proj"), ("mlp.up_proj", "mlp.up_proj"),
                             ("mlp.down_proj", "mlp.down_proj"), ("input_layernorm", "norm1"),
                             ("post_attention_layernorm", "norm2")]:
                mapping[f"{a}{src}.weight"] = f"{b}{dst}.weight"
        sd = model.state_dict()
        loaded = set()
        for fn in files:
            with safe_open(hub_file(name, fn), framework="pt") as f:
                for key in f.keys():
                    if key not in mapping:
                        continue
                    t, ours = f.get_tensor(key), mapping[key]
                    if t.shape[0] != sd[ours].shape[0] and ours in ("token_embedding.weight", "head.weight"):
                        sd[ours][:t.shape[0]] = t                     # new rows keep their N(0, 0.02) init
                    else:
                        assert t.shape == sd[ours].shape, (key, t.shape, sd[ours].shape)
                        sd[ours].copy_(t)
                    loaded.add(ours)
        missing = set(mapping.values()) - loaded
        assert not missing, f"not found in the checkpoint: {sorted(missing)[:5]}"
        model.load_state_dict(sd)
        if cfg.tie_weights:
            model.head.weight = model.token_embedding.weight
        return model.eval()


def hub_file(name, filename):
    """A file of a Hub repo (downloaded once into the HF cache) or of a local folder with the same layout."""
    if os.path.isdir(name):
        path = os.path.join(name, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path
    return hf_hub_download(name, filename)


def hf_rope_theta(hf_config):
    """rope_theta moved into `rope_parameters` in transformers 5; older configs have it as an attribute."""
    params = getattr(hf_config, "rope_parameters", None)
    if isinstance(params, dict) and "rope_theta" in params:
        return float(params["rope_theta"])
    return float(getattr(hf_config, "rope_theta", 10000.0))
