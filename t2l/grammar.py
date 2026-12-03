"""Constrained decoding from the app manifest (opt-in; nothing else changes unless it is used).

The output is forced to be `<tool_call>\\n` + a JSON object that is valid against *one* of the app's
tools: {"name": <that tool>, "arguments": <that tool's JSON Schema>}. Tool names, parameter names,
enums, types, patterns and `required` are all enforced, so a call can be wrong but never invalid.
The schema costs zero prompt tokens: it constrains decoding instead of sitting in context.

On the Pi the same thing is a llama.cpp GBNF grammar compiled from the same JSON Schema
(`app_call_schema` below is the single source of truth for both).
"""
from __future__ import annotations

import json

import torch

from .common import tool_schema

CALL_PREFIX = "<tool_call>\n"


DATE_RE = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
DATETIME_RE = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-9]{2})?$"
MAX_STR = 120


def _tighten(spec):
    """Make the decoding grammar finite and engine-independent:
    - `format: date/date-time` -> explicit patterns. JSON Schema date-time allows unbounded fractional
      seconds (the model looped on `.000177777...`), and llama.cpp's built-in date-time rule requires a
      timezone that this data never has.
    - free strings get maxLength so a constrained model can't run on until max_new_tokens."""
    if isinstance(spec, list):
        return [_tighten(s) for s in spec]
    if not isinstance(spec, dict):
        return spec
    s = {k: _tighten(v) for k, v in spec.items()}
    if s.get("type") == "string" and "enum" not in s and "pattern" not in s:
        fmt = s.pop("format", None)
        if fmt == "date":
            s["pattern"] = DATE_RE
        elif fmt == "date-time":
            s["pattern"] = DATETIME_RE
        else:  # patterns are already bounded; XGrammar ignores maxLength next to a pattern
            s.setdefault("maxLength", MAX_STR)
    return s


def app_call_schema(manifest: dict) -> dict:
    return {"anyOf": [{"type": "object",
                       "properties": {"name": {"const": t["name"]}, "arguments": _tighten(tool_schema(t))},
                       "required": ["name", "arguments"], "additionalProperties": False}
                      for t in manifest["tools"]]}


class GrammarCache:
    """Compiles one grammar per app (keyed by app_id + tool names) and reuses it."""

    def __init__(self, tokenizer):
        import xgrammar as xgr
        self.xgr = xgr
        self.info = xgr.TokenizerInfo.from_huggingface(tokenizer)
        self.compiler = xgr.GrammarCompiler(self.info)
        self.cache = {}

    def get(self, manifest):
        key = (manifest["app_id"], tuple(t["name"] for t in manifest["tools"]))
        if key not in self.cache:
            # One grammar text for both engines (XGrammar here, llama.cpp GBNF on the device). Versus plain
            # JSON-schema compilation it (1) accepts the arguments in any order (schema order rejected 3.7% of
            # gold calls) and (2) allows the trailing newline, so the model's natural closing token `"}}\n`
            # is not forbidden (forbidding it made the model append extra optional arguments).
            from .gbnf import schema_to_gbnf
            g = self.xgr.Grammar.from_ebnf(schema_to_gbnf(app_call_schema(manifest)))
            self.cache[key] = self.compiler.compile_grammar(g)
        return self.cache[key]


from transformers import LogitsProcessor  # noqa: E402


class GrammarLogitsProcessor(LogitsProcessor):
    """HF logits processor driving one XGrammar matcher per batch row."""

    def __init__(self, gcache: GrammarCache, compiled, batch_size: int, prompt_len: int):
        xgr = gcache.xgr
        self.xgr = xgr
        self.matchers = [xgr.GrammarMatcher(compiled) for _ in range(batch_size)]
        self.bitmask = xgr.allocate_token_bitmask(batch_size, gcache.info.vocab_size)
        self.vocab = gcache.info.vocab_size
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] > self.prompt_len:
            for i, m in enumerate(self.matchers):
                if not m.is_terminated():
                    m.accept_token(int(input_ids[i, -1]))
        active = [i for i, m in enumerate(self.matchers) if not m.is_terminated()]
        for i in active:
            self.matchers[i].fill_next_token_bitmask(self.bitmask, i)
        if active:
            head = scores[:, : self.vocab]
            self.xgr.apply_token_bitmask_inplace(head, self.bitmask.to(scores.device), indices=active)
            if scores.shape[1] > self.vocab:  # padded embedding rows are never valid
                scores[active, self.vocab:] = float("-inf")
        return scores
