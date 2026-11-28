"""MIL aggregators for whole-slide classification, all with one interface.

    out = model(h, y=None)        h: (N, D) patch features of ONE slide (a bag), y: slide label (training only)
    out["logits"]: (C,)           slide-level class scores
    out["attn"]:   (N,)           how much each patch contributed (for heatmaps; method-specific meaning)
    out["loss"]:   scalar         extra training loss of the method (instance / distillation / regularization), if any

Every model starts with the same projection D -> 512 (Linear, ReLU, Dropout 0.25), as in CLAM and Camelyon+.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HID = 512


def projection(in_dim, dim=HID, dropout=0.25):
    return nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout))


# ----------------------------------------------------------------------------------------------------------------------
# Instance-pooling baselines
# ----------------------------------------------------------------------------------------------------------------------
class MeanMIL(nn.Module):
    """Average the patch embeddings, classify the average. Every patch counts the same."""

    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.fc, self.head = projection(in_dim), nn.Linear(HID, n_classes)

    def forward(self, h, y=None):
        h = self.fc(h)
        return {"logits": self.head(h.mean(0)), "attn": torch.full((len(h),), 1 / len(h), device=h.device)}


class MaxMIL(nn.Module):
    """Classify every patch, take the maximum score per class: the standard MIL assumption ("a bag is positive if
    at least one instance is positive")."""

    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.fc, self.head = projection(in_dim), nn.Linear(HID, n_classes)

    def forward(self, h, y=None):
        s = self.head(self.fc(h))                                                # (N, C) instance scores
        return {"logits": s.max(0).values, "attn": s[:, -1].softmax(0)}


# ----------------------------------------------------------------------------------------------------------------------
# Attention-based MIL (Ilse et al., 2018) and CLAM (Lu et al., 2021)
# ----------------------------------------------------------------------------------------------------------------------
class AttentionScore(nn.Module):
    """a_i = w^T (tanh(V h_i) [* sigmoid(U h_i)]): one score per patch and branch (pre-softmax)."""

    def __init__(self, dim=HID, hidden=256, branches=1, gated=True, dropout=0.25):
        super().__init__()
        self.V = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(dropout))
        self.U = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), nn.Dropout(dropout)) if gated else None
        self.w = nn.Linear(hidden, branches)

    def forward(self, h, return_hidden=False):                                   # (N, dim) -> (branches, N)
        a = self.V(h)
        if self.U is not None:
            a = a * self.U(h)
        return (self.w(a).T, a) if return_hidden else self.w(a).T


class ABMIL(nn.Module):
    """z = sum_i softmax(a)_i h_i: a learned, input-dependent weighted average. gated=True is "Gated-ABMIL"."""

    def __init__(self, in_dim, n_classes, gated=False):
        super().__init__()
        self.fc, self.score = projection(in_dim), AttentionScore(gated=gated)
        self.head = nn.Linear(HID, n_classes)

    def forward(self, h, y=None):
        h = self.fc(h)
        a = self.score(h)[0].softmax(0)
        return {"logits": self.head(a @ h), "attn": a}


class CLAM(nn.Module):
    """Gated attention + instance-level clustering: the k most attended patches of the true class are pushed to be
    "positive" for that class and the k least attended "negative", with a small instance classifier per class.
    multi_branch=True (CLAM-MB): one attention branch and one classifier per class. Bag loss weight 0.7, as CLAM.
    (CLAM uses a smooth top-1 SVM loss for instances; we use cross-entropy.)"""

    def __init__(self, in_dim, n_classes, multi_branch=False, k=8, inst_weight=0.3, subtyping=False):
        super().__init__()
        self.C, self.k, self.w, self.mb, self.subtyping = n_classes, k, inst_weight, multi_branch, subtyping
        self.fc = projection(in_dim)
        self.score = AttentionScore(branches=n_classes if multi_branch else 1)
        self.heads = nn.ModuleList([nn.Linear(HID, 1) for _ in range(n_classes)]) if multi_branch else nn.Linear(HID, n_classes)
        self.inst = nn.ModuleList([nn.Linear(HID, 2) for _ in range(n_classes)])

    def forward(self, h, y=None):
        h = self.fc(h)
        a = self.score(h).softmax(-1)                                            # (B, N), B = 1 or C
        z = a @ h                                                                # (B, HID)
        logits = torch.cat([head(z[c]) for c, head in enumerate(self.heads)]) if self.mb else self.heads(z[0])
        out = {"logits": logits, "attn": a[-1] if self.mb else a[0]}
        if y is not None and self.training:
            k = min(self.k, len(h) // 2)
            losses = []
            for c in range(self.C):
                ac = a[c] if self.mb else a[0]
                top, bottom = ac.topk(k).indices, (-ac).topk(k).indices
                if c == y:                                                       # in-class: top positive, bottom negative
                    x, t = h[torch.cat([top, bottom])], torch.cat([torch.ones(k), torch.zeros(k)])
                elif self.subtyping:                                             # out-of-class: its top patches are negative
                    x, t = h[top], torch.zeros(k)
                else:
                    continue
                losses.append(F.cross_entropy(self.inst[c](x), t.long().to(h.device)))
            out["loss"] = self.w * torch.stack(losses).mean()
            out["bag_weight"] = 1 - self.w
        return out


# ----------------------------------------------------------------------------------------------------------------------
# DSMIL (Li et al., 2021): dual stream, max instance + attention by similarity to the critical instance
# ----------------------------------------------------------------------------------------------------------------------
class DSMIL(nn.Module):
    """Stream 1: instance classifier, max-pooling -> the "critical" instance of each class.
    Stream 2: attention of every patch = softmax similarity of its query to the critical instance's query;
    the class embeddings are classified by a 1-D convolution. Final score: average of the two streams."""

    def __init__(self, in_dim, n_classes, q_dim=128):
        super().__init__()
        self.fc = projection(in_dim)
        self.inst = nn.Linear(HID, n_classes)
        self.q = nn.Sequential(nn.Linear(HID, q_dim), nn.Tanh())
        self.v = nn.Sequential(nn.Dropout(0.0), nn.Linear(HID, HID))
        self.fcc = nn.Conv1d(n_classes, n_classes, kernel_size=HID)

    def forward(self, h, y=None):
        h = self.fc(h)
        s = self.inst(h)                                                         # (N, C)
        crit = s.argmax(0)                                                       # (C,) critical instance per class
        Q = self.q(h)
        A = (Q @ Q[crit].T / math.sqrt(Q.shape[1])).softmax(0)                  # (N, C)
        B = A.T @ self.v(h)                                                      # (C, HID)
        bag = self.fcc(B.unsqueeze(0)).view(-1)                                 # (C,)
        return {"logits": 0.5 * (bag + s.max(0).values), "attn": A[:, -1]}


# ----------------------------------------------------------------------------------------------------------------------
# TransMIL (Shao et al., 2021): Transformer over patches + a convolutional positional encoding (PPEG)
# ----------------------------------------------------------------------------------------------------------------------
class TransLayer(nn.Module):
    def __init__(self, dim=HID, heads=8):
        super().__init__()
        self.norm, self.attn = nn.LayerNorm(dim), nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x, need_weights=False):
        y = self.norm(x)
        # exact attention via PyTorch's fused kernel (TransMIL approximates it with Nystrom attention)
        w_q, w_k, w_v = self.attn.in_proj_weight.chunk(3)
        b_q, b_k, b_v = self.attn.in_proj_bias.chunk(3)
        heads = lambda t: t.view(1, -1, self.attn.num_heads, x.shape[-1] // self.attn.num_heads).transpose(1, 2)
        q, k, v = heads(F.linear(y, w_q, b_q)), heads(F.linear(y, w_k, b_k)), heads(F.linear(y, w_v, b_v))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
        out = x + self.attn.out_proj(o)
        if need_weights:                                                         # [CLS] -> patch attention, averaged over heads
            return out, (q[:, :, :1] @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1).mean(1)[0, 0]
        return out


class PPEG(nn.Module):
    """Pyramid position encoding generator: depthwise 7x7, 5x5, 3x3 convolutions over the patch sequence
    folded into a square grid (patch order, not true slide positions, as in TransMIL)."""

    def __init__(self, dim=HID):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim) for k in (7, 5, 3)])

    def forward(self, x, side):
        cls, feat = x[:, :1], x[:, 1:]
        g = feat.transpose(1, 2).reshape(1, -1, side, side)
        g = g + sum(c(g) for c in self.convs)
        return torch.cat([cls, g.flatten(2).transpose(1, 2)], 1)


class TransMIL(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.fc = projection(in_dim, dropout=0.0)
        self.cls = nn.Parameter(torch.randn(1, 1, HID) * 0.02)
        self.l1, self.ppeg, self.l2 = TransLayer(), PPEG(), TransLayer()
        self.norm, self.head = nn.LayerNorm(HID), nn.Linear(HID, n_classes)

    def forward(self, h, y=None):
        n = len(h)
        h = self.fc(h).unsqueeze(0)
        side = math.ceil(math.sqrt(n))
        h = torch.cat([h, h[:, : side * side - n]], 1)                          # pad to a square by repeating patches
        x = torch.cat([self.cls, h], 1)
        x = self.ppeg(self.l1(x), side)
        x, a = self.l2(x, need_weights=True)
        return {"logits": self.head(self.norm(x[0, 0])), "attn": a[1:n + 1] / a[1:n + 1].sum()}


# ----------------------------------------------------------------------------------------------------------------------
# DTFD-MIL (Zhang et al., 2022): double-tier feature distillation over random pseudo-bags
# ----------------------------------------------------------------------------------------------------------------------
class DTFD(nn.Module):
    """Tier 1: split the bag into K random pseudo-bags, each gets the slide label and its own ABMIL prediction.
    Tier 2: one feature per pseudo-bag (its attention-weighted mean, "AFS") -> a second ABMIL -> slide prediction.
    More (noisy) training bags from few slides; the second tier corrects pseudo-bags without tumour."""

    def __init__(self, in_dim, n_classes, n_pseudo=4):
        super().__init__()
        self.K = n_pseudo
        self.fc = projection(in_dim)
        self.score1, self.head1 = AttentionScore(), nn.Linear(HID, n_classes)
        self.score2, self.head2 = AttentionScore(), nn.Linear(HID, n_classes)

    def forward(self, h, y=None):
        h = self.fc(h)
        g = torch.Generator(device="cpu").manual_seed(0) if not self.training else None
        perm = torch.randperm(len(h), generator=g).to(h.device)
        chunks = [c for c in perm.chunk(self.K) if len(c)]
        z1, logits1, attn = [], [], torch.zeros(len(h), device=h.device)
        for idx in chunks:
            a = self.score1(h[idx])[0].softmax(0)
            z = a @ h[idx]
            z1.append(z)
            logits1.append(self.head1(z))
            attn[idx] = a
        z1 = torch.stack(z1)
        a2 = self.score2(z1)[0].softmax(0)
        for j, idx in enumerate(chunks):                                         # patch weight = tier-1 x tier-2 weight
            attn[idx] = attn[idx] * a2[j]
        out = {"logits": self.head2(a2 @ z1), "attn": attn}
        if y is not None and self.training:
            out["loss"] = F.cross_entropy(torch.stack(logits1), y.expand(len(chunks)))
        return out


# ----------------------------------------------------------------------------------------------------------------------
# ASMIL (Ye et al., ICLR 2026): attention-stabilized MIL
# ----------------------------------------------------------------------------------------------------------------------
def normalized_sigmoid(z, dim=-1, eps=1e-8):
    """NSF: sigmoid(z_i) / sum_j sigmoid(z_j). Unlike softmax, a single large score cannot take all the weight:
    every score saturates at 1, so the h highest patches get at most ~1/h each."""
    s = torch.sigmoid(z)
    return s / (s.sum(dim, keepdim=True) + eps)


class MultiTokenAttention(nn.Module):
    """ACMIL-style multi-branch attention: T gated-attention branches give T slide tokens; a second attention
    pools the tokens into the slide embedding. Token dropping removes a random fraction of tokens in training."""

    def __init__(self, in_dim, n_classes, n_tokens=8, drop=0.5):
        super().__init__()
        self.T, self.drop = n_tokens, drop
        self.fc = projection(in_dim)
        self.score = AttentionScore(branches=n_tokens)
        self.pool = AttentionScore(branches=1)
        self.head = nn.Linear(HID, n_classes)

    def forward(self, h):
        h = self.fc(h)
        z = self.score(h)                                                        # (T, N) pre-softmax scores
        tokens = z.softmax(-1) @ h                                               # (T, HID)
        if self.training and self.drop > 0:
            keep = torch.randperm(self.T, device=h.device)[: max(1, round(self.T * (1 - self.drop)))]
            tokens = tokens[keep]
        b = self.pool(tokens)[0].softmax(0)
        return self.head(b @ tokens), z


class ASMIL(nn.Module):
    """The attention of MIL models oscillates from epoch to epoch and concentrates on a few patches. ASMIL adds an
    *anchor*: an EMA copy of the model (momentum 0.999, no gradient) whose scores, normalized by NSF instead of
    softmax, are the target of a KL term on the online attention: L = CE + beta * KL(NSF(z_anchor) || softmax(z)).
    Plus token dropping (B = 0.5). The anchor is not used at inference.
    As in the official code, the anchor scores are divided by a temperature before NSF and the KL is averaged over
    all tokens *and patches* (a sum over patches would make it ~N times stronger than the CE and the attention
    collapses to uniform, i.e. Mean-MIL). The official code never updates its EMA anchor; here it is a proper EMA
    initialized from the model."""

    def __init__(self, in_dim, n_classes, n_tokens=8, drop=0.5, beta=1.0, momentum=0.999, temp=0.1):
        super().__init__()
        self.net = MultiTokenAttention(in_dim, n_classes, n_tokens, drop)
        self.anchor = copy.deepcopy(self.net).requires_grad_(False)
        self.beta, self.m, self.temp = beta, momentum, temp

    @torch.no_grad()
    def update_anchor(self):
        for pa, p in zip(self.anchor.parameters(), self.net.parameters()):
            pa.mul_(self.m).add_(p.detach(), alpha=1 - self.m)

    def forward(self, h, y=None):
        logits, z = self.net(h)
        a = z.softmax(-1)
        out = {"logits": logits, "attn": a.mean(0)}
        if y is not None and self.training:
            with torch.no_grad():
                self.anchor.eval()
                target = normalized_sigmoid(self.anchor(h)[1] / self.temp, -1)
            kl = (target * (target.clamp_min(1e-12).log() - z.log_softmax(-1))).mean()
            out["loss"] = self.beta * kl
        return out


# ----------------------------------------------------------------------------------------------------------------------
# CAR-MIL (ECCV 2026): counterfactual attention regularization
# ----------------------------------------------------------------------------------------------------------------------
class CARMIL(nn.Module):
    """ABMIL plus a second, "counterfactual" attention network over the same patches and with the same classifier.
    The counterfactual attention must stay close to the factual one (L1 on the scores) but lead to a *different*
    prediction on the true class: the difference of the two predictions is trained to classify the slide. The
    model can only achieve this if its prediction depends on the few patches where the two attentions differ.
    L = CE(F(u), y) + alpha * CE(softmax(F(u) - F(u_cf)), y) + lambda * mean|u - u_cf|.
    As in the official code: the two attentions share the gated attention network and differ only in its last
    layer, alpha = lambda = 0.2, and the regularization fine-tunes a trained gated ABMIL (here: the first half of
    the epochs is plain gated ABMIL). From scratch, the counterfactual term cancels the CE gradient on the shared
    classifier (u_cf ~ u) and the model does not learn."""

    def __init__(self, in_dim, n_classes, alpha=0.2, lam=0.2, warmup=0.5):
        super().__init__()
        self.fc = projection(in_dim)
        self.score = AttentionScore()
        self.w_cf = nn.Linear(self.score.w.in_features, 1)
        self.head = nn.Linear(HID, n_classes)
        self.alpha, self.lam, self.warmup, self.cf_on = alpha, lam, warmup, False

    def set_epoch(self, epoch, epochs):
        self.cf_on = epoch > self.warmup * epochs

    def forward(self, h, y=None):
        h = self.fc(h)
        u, hidden = self.score(h, return_hidden=True)
        u = u[0]
        logits = self.head(u.softmax(0) @ h)
        out = {"logits": logits, "attn": u.softmax(0)}
        if y is not None and self.training and self.cf_on:
            u_cf = self.w_cf(hidden).T[0]
            logits_cf = self.head(u_cf.softmax(0) @ h)
            out["loss"] = (self.alpha * F.cross_entropy((logits - logits_cf)[None], y[None])
                           + self.lam * (u - u_cf).abs().mean())
        return out


MODELS = {
    "mean": MeanMIL,
    "max": MaxMIL,
    "abmil": ABMIL,
    "gated_abmil": lambda d, c: ABMIL(d, c, gated=True),
    "clam_sb": CLAM,
    "clam_mb": lambda d, c: CLAM(d, c, multi_branch=True, subtyping=c > 2),
    "dsmil": DSMIL,
    "transmil": TransMIL,
    "dtfd": DTFD,
    "asmil": ASMIL,
    "carmil": CARMIL,
}


def build_model(name, in_dim, n_classes):
    return MODELS[name](in_dim, n_classes)
