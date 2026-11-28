"""Four recent MIL methods (2025-2026), with the interface of Lecture 1 (`../4-1/mil_models.py`):

    out = model(h, y=None, ...)   h: (N, D) patch features of ONE slide
    out["logits"]: (C,)   out["attn"]: (N,) per-patch evidence (sums to 1)   out["loss"]: extra training loss

    MAMMOTH     (Shao et al., ICLR 2026)      mixture of low-rank experts that replaces the first linear layer of any MIL
    CAPRMIL     (Lolos et al., 2025)          Transolver-style context tokens before a Mean-MIL aggregator
    nnMIL       (Luo et al., 2025)            gated attention in random feature sub-spaces + a training recipe
    ResTopoMIL  (2026)                        prototype histogram + residual graph branch trained against shuffled coordinates

MAMMOTH, CAPRMIL and nnMIL follow the official code (github.com/mahmoodlab/mammoth, mandlos/CAPRMIL, Luoxd1996/nnMIL);
ResTopoMIL has no public code and is implemented from the paper (arXiv 2605.17449).
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "4-1"))
from mil_models import HID, MODELS as L1_MODELS  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------------
# MAMMOTH (Shao et al., ICLR 2026): a soft mixture of low-rank experts in place of the patch-embedding linear layer
# ----------------------------------------------------------------------------------------------------------------------
class ExpertWiseRMSNorm(nn.Module):
    """RMS norm per expert over the concatenated heads."""

    def __init__(self, dim, heads, experts):
        super().__init__()
        self.scale = (dim * heads) ** 0.5
        self.gamma = nn.Parameter(torch.ones(experts, dim * heads))

    def forward(self, x):                                                        # (S, E, H, d)
        S, E, H, d = x.shape
        x = F.normalize(x.reshape(S, E, H * d), dim=-1, eps=1e-8) * self.scale * self.gamma
        return x.reshape(S, E, H, d)


class LowRankExperts(nn.Module):
    """Expert k of head h: z = ReLU(RMSNorm(W_k (Phi_h u + b_h) + c_k)), with the rank-r factor Phi_h shared by all
    experts (`share_lora_weights=True` in the official code), so E experts cost about as much as one linear layer."""

    def __init__(self, in_dim, out_dim, rank, experts, heads, dropout=0.1):
        super().__init__()
        self.shared = nn.Parameter(torch.empty(heads, in_dim, rank))
        self.shared_bias = nn.Parameter(torch.randn(heads, rank))                # as in the official code (not re-init)
        self.expert = nn.Parameter(torch.empty(experts, heads, rank, out_dim))
        self.bias = nn.Parameter(torch.empty(experts, heads, out_dim))
        for w in (self.shared, self.expert):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5), nonlinearity="relu")
        nn.init.uniform_(self.bias, -1 / math.sqrt(self.expert.shape[1] * rank * out_dim),
                         1 / math.sqrt(self.expert.shape[1] * rank * out_dim))
        self.norm, self.drop = ExpertWiseRMSNorm(out_dim, heads, experts), nn.Dropout(dropout)

    def forward(self, u):                                                        # (S, E, H, in_dim)
        z = torch.einsum("sehi,hir->sehr", u, self.shared) + self.shared_bias
        z = torch.einsum("sehr,ehro->seho", z, self.expert) + self.bias
        return self.drop(F.relu(self.norm(z)))


class Mammoth(nn.Module):
    """N patches (N, D) -> E*S expert tokens (E*S, dim).

    1. queries x_i = LN(W_q h_i), split into H heads;
    2. every (expert e, head h) owns S learnable slots s; dispatch weights are a softmax over the N PATCHES of <x_i, s>:
       each slot is a soft cluster centre that pools the patches most similar to it, u_s = sum_i softmax_i(<x_i,s>) x_i;
    3. each expert transforms its slot summaries with its own low-rank linear map; heads are concatenated.
    The aggregator then sees E*S = 300 tokens instead of N ~ 10^4 patches. Defaults = official recommendation
    (E=30, S=10, H=16, slot_dim=256, rank chosen so the layer has about the parameter count of Linear(D, dim)).
    """

    def __init__(self, in_dim, dim=HID, experts=30, slots=10, heads=16, slot_dim=256, dropout=0.1):
        super().__init__()
        self.E, self.S, self.H = experts, slots, heads
        rank = int((in_dim * dim - in_dim * slot_dim) / (slot_dim + experts * dim) + 0.5)       # `auto_rank`
        self.wq = nn.Linear(in_dim, slot_dim)
        nn.init.xavier_uniform_(self.wq.weight)
        nn.init.zeros_(self.wq.bias)
        self.norm = nn.LayerNorm(slot_dim, bias=False)
        self.slot_norm = nn.LayerNorm(slot_dim // heads, bias=False)
        self.slots = nn.Parameter(torch.empty(experts, heads, slots, slot_dim // heads))
        nn.init.xavier_uniform_(self.slots)
        self.experts = LowRankExperts(slot_dim // heads, dim // heads, rank, experts, heads, dropout)
        self.dispatch = None                                                    # (N, E*S), for patch-level maps

    def forward(self, h):                                                        # (N, D) -> (E*S, dim)
        x = rearrange(self.norm(self.wq(h)), "n (h d) -> n h d", h=self.H)
        logits = torch.einsum("nhd,ehsd->nehs", x, self.slot_norm(self.slots))
        w = logits.float().softmax(0).to(x.dtype)                                # softmax over patches
        u = torch.einsum("nhd,nehs->sehd", x, w)
        out = rearrange(self.experts(u), "s e h d -> (e s) (h d)")
        self.dispatch = rearrange(w.detach().mean(2), "n e s -> n (e s)")       # head-averaged, token order (e s)
        return out


class WithMammoth(nn.Module):
    """A Lecture 1 aggregator whose first layer (`fc`: Linear D->512, ReLU, Dropout) is replaced by MAMMOTH.
    The aggregator attends over the 300 expert tokens; patch-level evidence is mapped back through the dispatch
    weights: attn_i = sum_t dispatch[i, t] * attn_t (each column of dispatch sums to 1, so attn still sums to 1)."""

    def __init__(self, base, in_dim, n_classes):
        super().__init__()
        self.base = L1_MODELS[base](in_dim, n_classes)
        self.base.fc, self.mammoth = nn.Identity(), Mammoth(in_dim)              # the aggregator sees the tokens

    def forward(self, h, y=None):
        out = self.base(self.mammoth(h), y)
        out["token_attn"] = out["attn"]
        out["attn"] = self.mammoth.dispatch @ out["attn"]
        return out


# ----------------------------------------------------------------------------------------------------------------------
# CAPRMIL (Lolos et al., 2025): Transolver "physics attention" over M soft-cluster tokens, then Mean-MIL
# ----------------------------------------------------------------------------------------------------------------------
class SliceAttention(nn.Module):
    """1) soft clustering W = softmax_m(x_i W_c / tau) per head, 2) cluster tokens S_m = sum_i W_im f_i / sum_i W_im,
    3) self-attention among the M tokens (M x M, so linear in N), 4) broadcast back O_i = sum_m W_im S'_m."""

    def __init__(self, dim, heads=8, clusters=4, dropout=0.1):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.in_x, self.in_f = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.cluster = nn.Linear(self.dh, clusters)
        nn.init.orthogonal_(self.cluster.weight)
        self.q, self.k, self.v = (nn.Linear(self.dh, self.dh, bias=False) for _ in range(3))
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.full((heads, 1, 1), 0.5))        # learnable, per head
        self.assign = None

    def forward(self, x):                                                        # (N, dim)
        xm = rearrange(self.in_x(x), "n (h d) -> h n d", h=self.h)
        fm = rearrange(self.in_f(x), "n (h d) -> h n d", h=self.h)
        w = (self.cluster(xm) / self.temperature).softmax(-1)                    # (H, N, M), rows sum to 1
        tokens = torch.einsum("hnd,hnm->hmd", fm, w) / (w.sum(1)[..., None] + 1e-5)
        q, k, v = self.q(tokens), self.k(tokens), self.v(tokens)
        tokens = self.drop((q @ k.transpose(-1, -2) * self.dh ** -0.5).softmax(-1)) @ v
        self.assign = w.detach()
        return self.out(rearrange(torch.einsum("hmd,hnm->hnd", tokens, w), "h n d -> n (h d)"))


class CAPRMIL(nn.Module):
    """Linear(D, 128)-LN-GELU-Dropout, one pre-norm Transolver block (slice attention + MLP x4), mean pooling, linear.
    Hyper-parameters: the paper's best ablation on CAMELYON16 (M=4 clusters, H=8 heads, MLP ratio 4; 0.31M params).
    Because the head is linear and the pooling is a mean, the slide logit is exactly the mean of per-patch logits:
    the per-patch margin (tumour logit - mean of the other logits) is each patch's exact share of the slide margin,
    a faithful heat map (attn = its softmax)."""

    def __init__(self, in_dim, n_classes, dim=128, heads=8, clusters=4, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
        self.ln1, self.attn = nn.LayerNorm(dim), SliceAttention(dim, heads, clusters, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim),
                                 nn.Dropout(dropout))
        self.drop, self.head = nn.Dropout(dropout), nn.Linear(dim, n_classes)

    def forward(self, h, y=None):
        x = self.proj(h)
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        s = self.head(x)                                                         # (N, C) per-patch logits
        return {"logits": s.mean(0), "attn": (s[:, -1] - s[:, :-1].mean(1)).softmax(0)}


# ----------------------------------------------------------------------------------------------------------------------
# nnMIL (Luo et al., 2025): gated attention computed in a random H-dim feature sub-space, pooling in the full space
# ----------------------------------------------------------------------------------------------------------------------
class NNMIL(nn.Module):
    """Training: a random subset S of H=256 of the D feature dimensions feeds the attention network
    (V_S, U_S = the columns S of V, U in R^{H x D}); pooling z = sum_i a_i h_i and the linear head use all D dims.
    Evaluation: K overlapping sub-spaces (a fixed random permutation of the dims, windows of H, stride H/4; K=13 for
    D=1024) give K predictions -> mean logits, and their disagreement is the uncertainty."""

    def __init__(self, in_dim, n_classes, hidden=256, dropout=0.25, stride_divisor=4, seed=42):
        super().__init__()
        self.D, self.H = in_dim, min(hidden, in_dim)
        self.V, self.U, self.w = nn.Linear(in_dim, self.H), nn.Linear(in_dim, self.H), nn.Linear(self.H, 1)
        self.drop, self.head = nn.Dropout(dropout), nn.Linear(in_dim, n_classes)
        perm = torch.randperm(in_dim, generator=torch.Generator().manual_seed(seed))
        starts = list(range(0, in_dim - self.H + 1, max(1, self.H // stride_divisor)))
        if starts[-1] != in_dim - self.H:
            starts.append(in_dim - self.H)
        self.register_buffer("chunks", torch.stack([perm[s:s + self.H] for s in starts]), persistent=False)

    def attend(self, h, idx):
        sub = h.index_select(1, idx)
        a = torch.tanh(F.linear(sub, self.V.weight.index_select(1, idx), self.V.bias))
        b = torch.sigmoid(F.linear(sub, self.U.weight.index_select(1, idx), self.U.bias))
        return self.w(self.drop(a) * self.drop(b))[:, 0].softmax(0)              # (N,)

    def forward(self, h, y=None):
        if self.training:
            a = self.attend(h, torch.randperm(self.D, device=h.device)[: self.H])
            return {"logits": self.head(a @ h), "attn": a}
        A = torch.stack([self.attend(h, idx) for idx in self.chunks])            # (K, N)
        logits = self.head(A @ h)                                                # (K, C)
        p = logits.softmax(-1)
        pm = p.mean(0)
        total = -(pm * (pm + 1e-8).log()).sum()
        aleatoric = -(p * (p + 1e-8).log()).sum(-1).mean()
        return {"logits": logits.mean(0), "attn": A.mean(0), "uncertainty": {
            "total": total, "aleatoric": aleatoric, "mi": total - aleatoric, "p_std": p[:, -1].std()}}


# ----------------------------------------------------------------------------------------------------------------------
# ResTopoMIL (arXiv 2605.17449): statistical anchor + topological residual trained against shuffled coordinates
# ----------------------------------------------------------------------------------------------------------------------
def knn_graph(coords, k=8, chunk=4096):
    """Symmetric k-NN graph of patch coordinates as a normalized sparse adjacency D^-1/2 (A + I) D^-1/2."""
    c = coords.float()
    N = len(c)
    k = min(k, N - 1)
    nbr = torch.cat([torch.cdist(c[i:i + chunk], c).topk(k + 1, largest=False).indices[:, 1:]
                     for i in range(0, N, chunk)]) if k > 0 else torch.zeros(N, 0, dtype=torch.long, device=c.device)
    rows = torch.arange(N, device=c.device).repeat_interleave(k)
    idx = torch.cat([torch.stack([rows, nbr.reshape(-1)]), torch.stack([nbr.reshape(-1), rows]),
                     torch.arange(N, device=c.device).repeat(2, 1)], 1)
    A = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1], device=c.device), (N, N)).coalesce()
    i, j = A.indices()                                                          # duplicate edges -> weight 1
    deg = torch.zeros(N, device=c.device).index_add_(0, i, torch.ones_like(i, dtype=torch.float))
    return torch.sparse_coo_tensor(A.indices(), deg[i].rsqrt() * deg[j].rsqrt(), (N, N)).coalesce()


class ResTopoMIL(nn.Module):
    """f(X) = sg[f_stat(X)] + f_topo(X).

    Statistical anchor: soft assignment of every patch to K=32 prototypes (init: MiniBatch k-means on training patches),
        a_ik = softmax_k(-||h_i - c_k||^2 / tau), z_stat = mean_i a_i, f_stat = MLP(z_stat). Permutation invariant.
    Topological residual: two-layer GCN on the 8-NN graph of patch coordinates, mean pooling, linear:
        H^{l+1} = ReLU(D^-1/2 (A+I) D^-1/2 H^l W^l),  z_topo = mean_i H^2_i,  f_topo = W_topo z_topo.
    Shuffled view: the same features on the same graph, but assigned to randomly permuted positions
    (identical to rebuilding the graph from permuted coordinates). L_texture = max(0, m - (1 - cos(z_topo, z~_topo))).
    """

    def __init__(self, in_dim, n_classes, K=32, hidden=512, dropout=0.25, margin=0.3, lam=1.0, tau=1.0):
        super().__init__()
        self.codebook = nn.Parameter(torch.randn(K, in_dim) * 0.01)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))
        self.stat_mlp = nn.Sequential(nn.Linear(K, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        self.gcn1, self.gcn2 = nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden)
        self.drop, self.topo_head = nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        self.margin, self.lam = margin, lam
        self.stage = "stat"            # "stat": stage 1, only f_stat | "topo": stage 2, frozen f_stat | "joint": ablation

    def init_codebook(self, feats, seed=0):
        """MiniBatch k-means on a random sample of training patches; tau := median squared distance of a patch to
        its prototype (the paper initialises tau = 1, which on UNI features, ||h_i - c_k||^2 ~ 10^3, gives one-hot
        assignments with zero gradient)."""
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(len(self.codebook), random_state=seed, n_init=3, batch_size=4096).fit(feats)
        c = torch.from_numpy(km.cluster_centers_).float()
        self.codebook.data.copy_(c)
        d = torch.cdist(torch.from_numpy(feats[:20000]).float(), c).min(1).values ** 2
        self.log_tau.data.fill_(math.log(d.median().item()))

    def statistical(self, h):
        a = (-torch.cdist(h, self.codebook) ** 2 / self.log_tau.exp()).softmax(-1)
        return self.stat_mlp(a.mean(0))

    def topological(self, h, A):
        x = self.drop(F.relu(torch.sparse.mm(A, self.gcn1(h))))
        x = self.drop(F.relu(torch.sparse.mm(A, self.gcn2(x))))
        return x.mean(0), x

    def forward(self, h, y=None, A=None):
        f_stat = self.statistical(h)
        if self.stage == "stat":
            return {"logits": f_stat, "attn": torch.full((len(h),), 1 / len(h), device=h.device)}
        z, nodes = self.topological(h, A)
        logits = (f_stat.detach() if self.stage == "topo" else f_stat) + self.topo_head(z)
        w = self.topo_head.weight
        s = nodes @ (w[-1] - w[:-1].mean(0))                                     # node-level residual margin
        out = {"logits": logits, "attn": s.softmax(0), "f_stat": f_stat, "f_topo": self.topo_head(z)}
        if y is not None and self.training:
            z_shuf, _ = self.topological(h[torch.randperm(len(h), device=h.device)], A)
            out["loss"] = self.lam * F.relu(self.margin - (1 - F.cosine_similarity(z, z_shuf, 0)))
        return out


MODELS = {
    **{f"mammoth_{b}": (lambda b: lambda d, c: WithMammoth(b, d, c))(b) for b in ("mean", "max", "abmil", "transmil")},
    "caprmil": CAPRMIL,
    "nnmil": NNMIL,
    "restopomil": ResTopoMIL,
    "restopomil_joint": ResTopoMIL,
}


def build_model(name, in_dim, n_classes):
    """Lecture 2 models; `nnrecipe_<x>` / plain Lecture 1 names give the Lecture 1 aggregator <x>."""
    name = name.removeprefix("nnrecipe_")
    return (MODELS.get(name) or L1_MODELS[name])(in_dim, n_classes)
