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


def app_call_schema(manifest: dict) -> dict:
    return {"anyOf": [{"type": "object",
                       "properties": {"name": {"const": t["name"]}, "arguments": tool_schema(t)},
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
            self.cache[key] = self.compiler.compile_json_schema(json.dumps(app_call_schema(manifest)),
                                                                any_whitespace=False)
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
