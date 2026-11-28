"""Hypernetwork: manifest (set of text elements) -> LoRA A/B for every (layer, module) of the base LLM.

Architecture (Text-to-LoRA style, adapted to a *set* of tool/parameter descriptions):

  elements --frozen sentence encoder--> E (S x 384)
           --Linear + kind-embedding--> 2-layer Transformer over the set (no positions: order-invariant)
           --masked mean pool--> app code z (d)
  for each (layer l, module m):  h = MLP(z + layer_emb[l] + module_emb[m])
           A_lm = head_A[m](h) / sqrt(d_in)   (r x d_in)
           B_lm = head_B[m](h)                (d_out x r), head_B zero-initialised -> starts as the base model

`generic=True` replaces z with a single learned vector: the same parameterisation, but one adapter
for every app. That is the "does app-specific weight generation matter?" ablation.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn

TARGET_MODULES = ("q_proj", "v_proj")  # v1 default
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")


# ------------------------------------------------------------------ LoRA injection
class LoRAContext:
    """Holds the per-sequence LoRA tensors for the current forward pass."""

    def __init__(self, scale: float):
        self.scale = scale
        self.weights: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] | None = None

    @contextmanager
    def use(self, weights):
        self.weights = weights
        try:
            yield
        finally:
            self.weights = None


class BatchedLoRALinear(nn.Module):
    """y = base(x) + scale * B_i (A_i x) with a different (A_i, B_i) per batch row i."""

    def __init__(self, base: nn.Linear, ctx: LoRAContext, key: tuple[int, str]):
        super().__init__()
        self.base, self.ctx, self.key = base, ctx, key

    def forward(self, x):
        y = self.base(x)
        w = self.ctx.weights
        if not w or self.key not in w:
            return y
        A, B = w[self.key]  # (n, r, d_in), (n, d_out, r)
        h = torch.einsum("btd,brd->btr", x.to(A.dtype), A)
        return y + (torch.einsum("btr,bor->bto", h, B) * self.ctx.scale).to(y.dtype)


def inject_lora(model, ctx: LoRAContext, targets=TARGET_MODULES):
    """Wrap target projections of every decoder layer. Returns [(layer, module, d_in, d_out)]."""
    specs = []
    layers = model.model.layers
    for li, layer in enumerate(layers):
        for name in targets:
            parent = layer.mlp if name in MLP_MODULES else layer.self_attn
            lin = getattr(parent, name)
            if isinstance(lin, BatchedLoRALinear):
                lin = lin.base
            setattr(parent, name, BatchedLoRALinear(lin, ctx, (li, name)))
            specs.append((li, name, lin.in_features, lin.out_features))
    return specs


def module_path(name: str) -> str:
    """Sub-module path inside a decoder layer, as PEFT names it."""
    return f"mlp.{name}" if name in MLP_MODULES else f"self_attn.{name}"


# ------------------------------------------------------------------ hypernetwork
class HyperNet(nn.Module):
    """v1 architecture. Phase-2 variants (t2l/hypernet_v2.py) subclass it and reuse its parts."""

    def __init__(self, specs, emb_dim=384, rank=8, d=256, hidden=512, n_enc_layers=2, generic=False,
                 encoder="minilm", arch="v1"):
        super().__init__()
        self.config = dict(specs=[list(s) for s in specs], emb_dim=emb_dim, rank=rank, d=d, hidden=hidden,
                           n_enc_layers=n_enc_layers, generic=generic, encoder=encoder, arch=arch)
        self.specs = [tuple(s) for s in specs]
        self.rank, self.generic = rank, generic
        self.modules_ = sorted({s[1] for s in self.specs})
        n_layers = max(s[0] for s in self.specs) + 1

        self.inp = nn.Linear(emb_dim, d)
        self.kind = nn.Embedding(3, d)
        enc_layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=4 * d, dropout=0.0, batch_first=True,
                                               norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_enc_layers, enable_nested_tensor=False)
        self.z_norm = nn.LayerNorm(d)
        self.generic_z = nn.Parameter(torch.randn(d) * 0.02) if generic else None

        self.layer_emb = nn.Embedding(n_layers, d)
        self.mod_emb = nn.Embedding(len(self.modules_), d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.LayerNorm(hidden))
        dims = {s[1]: (s[2], s[3]) for s in self.specs}
        self.head_A = nn.ModuleDict({m: nn.Linear(hidden, rank * dims[m][0]) for m in self.modules_})
        self.head_B = nn.ModuleDict({m: nn.Linear(hidden, dims[m][1] * rank) for m in self.modules_})
        for m in self.modules_:
            nn.init.zeros_(self.head_B[m].weight)
            nn.init.zeros_(self.head_B[m].bias)
        self.dims = dims
        self.b_scale = 1.0 / math.sqrt(hidden)
        self.register_buffer("_l_idx", torch.tensor([s[0] for s in self.specs]), persistent=False)
        self.register_buffer("_m_idx", torch.tensor([self.modules_.index(s[1]) for s in self.specs]),
                             persistent=False)

    def contextualize(self, emb, kinds, pad_mask):
        """emb (n,S,E), kinds (n,S) long, pad_mask (n,S) bool True = padding -> x (n,S,d)."""
        x = self.inp(emb) + self.kind(kinds)
        return self.encoder(x, src_key_padding_mask=pad_mask)

    def pool(self, x, pad_mask):
        keep = (~pad_mask).unsqueeze(-1).to(x.dtype)
        z = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.z_norm(z)

    def encode(self, emb, kinds, pad_mask):
        """-> app vector z (n,d)."""
        if self.generic:
            return self.generic_z.unsqueeze(0).expand(emb.shape[0], -1)
        return self.pool(self.contextualize(emb, kinds, pad_mask), pad_mask)

    def slot_embeddings(self):
        """(P,d): one embedding per (layer, module) slot."""
        return self.layer_emb(self._l_idx) + self.mod_emb(self._m_idx)

    def lora_heads(self, h, head_A, head_B, rank):
        """h (n,P,hidden) -> {(layer, module): (A (n,rank,d_in), B (n,d_out,rank))}."""
        out = {}
        n = h.shape[0]
        for m in self.modules_:
            idx = [i for i, s in enumerate(self.specs) if s[1] == m]
            hm = h[:, idx]
            d_in, d_out = self.dims[m]
            A = head_A[m](hm).view(n, len(idx), rank, d_in) / math.sqrt(d_in)
            # damped: with Adam every head weight moves ~lr per step and B sums `hidden` of them,
            # so an undamped head changes the LoRA ~hidden x faster than ordinary LoRA training
            B = head_B[m](hm).view(n, len(idx), d_out, rank) * self.b_scale
            for j, i in enumerate(idx):
                out[(self.specs[i][0], m)] = (A[:, j], B[:, j])
        return out

    def forward(self, emb, kinds, pad_mask, elem=None):
        z = self.encode(emb, kinds, pad_mask)  # (n,d)
        cond = z[:, None, :] + self.layer_emb(self._l_idx)[None] + self.mod_emb(self._m_idx)[None]  # (n,P,d)
        h = self.mlp(cond)  # (n,P,hidden)
        return self.lora_heads(h, self.head_A, self.head_B, self.rank)

    @staticmethod
    def expand(weights, index: torch.Tensor):
        """Map per-app weights (n_apps, ...) to per-sequence weights via index (batch,)."""
        return {k: (A[index], B[index]) for k, (A, B) in weights.items()}


# ------------------------------------------------------------------ element encoder
class ElementEncoder:
    """Frozen sentence encoder with a text->embedding cache (tools repeat across virtual apps)."""

    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2", device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.cache: dict[str, torch.Tensor] = {}

    def embed(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            e = self.model.encode(missing, convert_to_tensor=True, batch_size=128, show_progress_bar=False,
                                  normalize_embeddings=True).float().cpu()
            for t, v in zip(missing, e):
                self.cache[t] = v
        return torch.stack([self.cache[t] for t in texts])

    def batch(self, element_lists, device):
        """element_lists: list of [(kind, text)] -> emb (n,S,E), kinds (n,S), pad_mask (n,S)."""
        S = max(len(e) for e in element_lists)
        n = len(element_lists)
        emb = torch.zeros(n, S, self.dim)
        kinds = torch.zeros(n, S, dtype=torch.long)
        pad = torch.ones(n, S, dtype=torch.bool)
        for i, els in enumerate(element_lists):
            emb[i, :len(els)] = self.embed([t for _, t in els])
            kinds[i, :len(els)] = torch.tensor([k for k, _ in els])
            pad[i, :len(els)] = False
        return emb.to(device), kinds.to(device), pad.to(device)


def hn_targets(hn: HyperNet) -> tuple[str, ...]:
    """Target modules in injection order, recovered from the checkpoint's specs."""
    return tuple(dict.fromkeys(s[1] for s in hn.specs))


def save_hypernet(hn: HyperNet, path, extra: dict | None = None):
    torch.save({"config": hn.config, "state_dict": hn.state_dict(), "extra": extra or {}}, path)


def build_hypernet(arch, specs, **kw):
    """arch: v1 | slices (E6) | xattn (E7)."""
    if arch == "v1":
        return HyperNet(specs, **kw)
    from .hypernet_v2 import ARCHS
    return ARCHS[arch](specs, **kw)


def make_encoder(name, B):
    """name: minilm (v1) | qwen (E12: the frozen base model's own token states). B = load_base() dict."""
    if name == "minilm":
        return ElementEncoder(device=B["device"])
    from .hypernet_v2 import QwenElementEncoder
    return QwenElementEncoder(B["model"], B["tok"], B["device"])


def load_hypernet(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["config"])
    specs = cfg.pop("specs")
    arch = cfg.pop("arch", "v1")  # v1 checkpoints predate these keys
    hn = build_hypernet(arch, specs, **cfg).to(device)
    hn.load_state_dict(ck["state_dict"])
    hn.eval()
    return hn, ck.get("extra", {})
