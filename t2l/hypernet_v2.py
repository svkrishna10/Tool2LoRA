"""Phase-2 hypernetwork variants (docs/ROADMAP.md). All produce a *standard* LoRA, so the Pi path is unchanged.

E6  SliceHyperNet       ΔW = B_app A_app (rank r) + Σ_tools B_t A_t (rank r_tool each).
                        Capacity grows with the number of tools; nothing is averaged into one vector.
E7  XAttnHyperNet       every (layer, module) slot has its own learned query that cross-attends over all
                        manifest elements, instead of everyone sharing one pooled app vector.
E12 QwenElementEncoder  manifest elements encoded by the frozen base model itself (per-token, final
                        normalised hidden state = what `llama.cpp --embeddings --pooling none` returns),
                        so exact identifiers reach the hypernetwork as the model's own token states.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hypernet import HyperNet


def _mlp(d, hidden):
    return nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))


def element_vectors(x, kinds, pad, elem=None):
    """Pool token positions into elements. -> vec (n,E,d), ekind (n,E), valid (n,E).
    With one position per element (MiniLM) this is the identity."""
    n, S, _ = x.shape
    if elem is None:
        elem = torch.arange(S, device=x.device).expand(n, S)
    elem = elem.masked_fill(pad, -1)
    E = int(elem.max().item()) + 1
    onehot = F.one_hot(elem.clamp(min=0), E).to(x.dtype) * (~pad).unsqueeze(-1).to(x.dtype)  # (n,S,E)
    cnt = onehot.sum(1)  # (n,E)
    vec = torch.einsum("nse,nsd->ned", onehot, x) / cnt.clamp(min=1).unsqueeze(-1)
    ekind = torch.einsum("nse,ns->ne", onehot, kinds.to(x.dtype)) / cnt.clamp(min=1)
    return vec, ekind.round().long(), cnt > 0


class SliceHyperNet(HyperNet):
    """E6: app-level LoRA (rank = `rank`) + one rank-`tool_rank` slice per tool, concatenated on the rank axis."""

    def __init__(self, specs, tool_rank=2, **kw):
        kw.pop("arch", None)
        super().__init__(specs, arch="slices", **kw)
        self.config["tool_rank"] = tool_rank
        self.tool_rank = tool_rank
        d, hidden = self.config["d"], self.config["hidden"]
        self.tool_mlp = _mlp(d, hidden)
        self.tool_head_A = nn.ModuleDict({m: nn.Linear(hidden, tool_rank * self.dims[m][0]) for m in self.modules_})
        self.tool_head_B = nn.ModuleDict({m: nn.Linear(hidden, self.dims[m][1] * tool_rank) for m in self.modules_})
        for m in self.modules_:
            nn.init.zeros_(self.tool_head_B[m].weight)
            nn.init.zeros_(self.tool_head_B[m].bias)

    def forward(self, emb, kinds, pad_mask, elem=None):
        x = self.contextualize(emb, kinds, pad_mask)
        z = self.pool(x, pad_mask)
        slots = self.slot_embeddings()  # (P,d)
        app = self.lora_heads(self.mlp(z[:, None] + slots[None]), self.head_A, self.head_B, self.rank)

        vec, ekind, valid = element_vectors(x, kinds, pad_mask, elem)
        is_tool = (ekind == 1) & valid  # (n,E)
        T = int(is_tool.sum(1).max().item())
        order = torch.argsort((~is_tool).int(), dim=1, stable=True)[:, :T]  # tool elements first
        tvec = torch.gather(vec, 1, order.unsqueeze(-1).expand(-1, -1, vec.shape[-1]))  # (n,T,d)
        tmask = torch.gather(is_tool, 1, order)  # (n,T) False = padding tool
        n, P = tvec.shape[0], slots.shape[0]
        ht = self.tool_mlp(tvec[:, :, None] + slots[None, None])  # (n,T,P,hidden)
        tools = self.lora_heads(ht.reshape(n * T, P, -1), self.tool_head_A, self.tool_head_B, self.tool_rank)

        out, r = {}, self.tool_rank
        for key, (A_app, B_app) in app.items():
            A_t, B_t = tools[key]  # (n*T, r, d_in), (n*T, d_out, r)
            d_in, d_out = A_t.shape[-1], B_t.shape[1]
            A_t = A_t.reshape(n, T * r, d_in)
            B_t = B_t.reshape(n, T, d_out, r) * tmask[:, :, None, None].to(B_t.dtype)  # padded tools contribute 0
            B_t = B_t.permute(0, 2, 1, 3).reshape(n, d_out, T * r)
            out[key] = (torch.cat([A_app, A_t], 1), torch.cat([B_app, B_t], 2))
        return out


class XAttnHyperNet(HyperNet):
    """E7: per-slot learned queries cross-attend over all (contextualised) manifest elements."""

    def __init__(self, specs, n_heads=4, **kw):
        kw.pop("arch", None)
        super().__init__(specs, arch="xattn", **kw)
        d = self.config["d"]
        self.queries = nn.Parameter(torch.randn(len(self.specs), d) * 0.02)
        self.q_norm = nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, n_heads, batch_first=True)

    def forward(self, emb, kinds, pad_mask, elem=None):
        x = self.contextualize(emb, kinds, pad_mask)
        z = self.pool(x, pad_mask)
        q = (self.queries + self.slot_embeddings())[None] + z[:, None]  # (n,P,d)
        a, _ = self.xattn(self.q_norm(q), x, x, key_padding_mask=pad_mask, need_weights=False)
        return self.lora_heads(self.mlp(q + a), self.head_A, self.head_B, self.rank)


ARCHS = {"slices": SliceHyperNet, "xattn": XAttnHyperNet}


class QwenElementEncoder:
    """E12: per-token final hidden states of the frozen base model (LoRA off), layer-normalised.

    Each element is encoded as its own short sequence (max `max_tokens`). Returns the same tensors as
    ElementEncoder.batch plus `elem` (n,S): the element index of every token position.
    """

    def __init__(self, model, tok, device, max_tokens=48):
        self.model, self.tok, self.device, self.max_tokens = model, tok, device, max_tokens
        self.dim = model.config.hidden_size
        self.cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _encode(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            was_training, side = self.model.training, self.tok.padding_side
            self.model.eval()
            self.tok.padding_side = "right"
            for i in range(0, len(missing), 64):
                chunk = missing[i:i + 64]
                x = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=self.max_tokens,
                             add_special_tokens=False).to(self.device)
                h = self.model.model(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
                h = F.layer_norm(h.float(), (h.shape[-1],))
                for t, hh, m in zip(chunk, h, x.attention_mask):
                    self.cache[t] = hh[m.bool()].to(torch.bfloat16 if self.device == "cuda" else torch.float32)
            self.tok.padding_side = side
            if was_training:
                self.model.train()
        return [self.cache[t] for t in texts]

    def batch(self, element_lists, device):
        rows = []
        for els in element_lists:
            states = self._encode([t for _, t in els])
            rows.append((states, [k for k, _ in els]))
        S = max(sum(s.shape[0] for s in st) for st, _ in rows)
        n = len(rows)
        emb = torch.zeros(n, S, self.dim, device=device)
        kinds = torch.zeros(n, S, dtype=torch.long, device=device)
        pad = torch.ones(n, S, dtype=torch.bool, device=device)
        elem = torch.full((n, S), -1, dtype=torch.long, device=device)
        for i, (states, ks) in enumerate(rows):
            p = 0
            for e, (s, k) in enumerate(zip(states, ks)):
                L = s.shape[0]
                emb[i, p:p + L] = s.to(device=device, dtype=emb.dtype)
                kinds[i, p:p + L] = k
                pad[i, p:p + L] = False
                elem[i, p:p + L] = e
                p += L
        return emb, kinds, pad, elem
