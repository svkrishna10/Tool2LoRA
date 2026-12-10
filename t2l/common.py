"""Shared helpers: paths, IO, manifest canonicalisation, prompts (modes A/B/C), parsing, metrics."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DATA = ROOT / "edge_tool_dataset_v3_1" / "edge_tool_dataset_v3_1"
DATA = ROOT / "data" / "v3_2"
CURRENT_YEAR_LINE = "The current year is 2026."


# ----------------------------------------------------------------------------- IO
def data_file(name: str) -> Path:
    """A dataset name in data/v3_2 ("test_800") or a path to a .jsonl file ("para/test_800_nat.jsonl")."""
    return Path(name) if name.endswith(".jsonl") else DATA / f"{name}.jsonl"


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_manifests(directory=None) -> dict[str, dict]:
    directory = Path(directory or DATA / "manifests")
    out = {}
    for p in sorted(directory.glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        out[m["app_id"]] = m
    return out


def load_manifest(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def request_text(rec: dict) -> str:
    return rec["messages"][0]["content"]


def gold_call(rec: dict) -> dict:
    return rec["target"]["calls"][0]


# ------------------------------------------------------------ manifest -> text set
def tool_schema(tool: dict) -> dict:
    """Accept both the v1 manifest (`parameters`) and the MCP-style v2 (`inputSchema`)."""
    return tool.get("parameters") or tool.get("inputSchema") or {"type": "object", "properties": {}}


def type_str(spec: dict) -> str:
    if "enum" in spec:
        return "|".join(str(e) for e in spec["enum"])
    t = spec.get("type", "any")
    if t == "array":
        return f"list[{type_str(spec.get('items', {}))}]"
    if t == "object":
        props = spec.get("properties", {})
        return "{" + ", ".join(f"{k}: {type_str(v)}" for k, v in props.items()) + "}"
    if spec.get("format") in ("date", "date-time"):
        return spec["format"]
    return {"integer": "int", "number": "float", "string": "str", "boolean": "bool"}.get(t, t)


def param_constraints(spec: dict) -> str:
    bits = []
    if "minimum" in spec or "maximum" in spec:
        bits.append(f"range {spec.get('minimum', '')}..{spec.get('maximum', '')}")
    if "pattern" in spec:
        bits.append(f"pattern {spec['pattern']}")
    if "default" in spec:
        bits.append(f"default {spec['default']}")
    return ("; " + "; ".join(bits)) if bits else ""


def manifest_elements(manifest: dict, tools: list[dict] | None = None) -> list[tuple[int, str]]:
    """The hypernetwork input: a *set* of short texts.

    kind 0 = app header, 1 = tool, 2 = parameter. Execution metadata (permissions, risk,
    timeouts) is deliberately excluded: it matters to the executor, not to the language model.
    """
    tools = manifest["tools"] if tools is None else tools
    els = [(0, f"App {manifest['name']} ({manifest.get('domain', '')}): {manifest.get('description', '')}")]
    for t in tools:
        schema = tool_schema(t)
        req = set(schema.get("required", []))
        els.append((1, f"Tool {t['name']}: {t.get('description', '')}"))
        for pname, spec in schema.get("properties", {}).items():
            els.append((2, f"Tool {t['name']} parameter {pname} "
                           f"({type_str(spec)}, {'required' if pname in req else 'optional'})"
                           f": {spec.get('description', '')}{param_constraints(spec)}"))
    return els


def manifest_hash(manifest: dict) -> str:
    canon = json.dumps({"app_id": manifest["app_id"], "version": manifest.get("app_version"),
                        "tools": manifest["tools"]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- prompts
def signature(tool: dict) -> str:
    schema = tool_schema(tool)
    req = set(schema.get("required", []))
    args = [f"{p}{'' if p in req else '?'}: {type_str(s)}" for p, s in schema.get("properties", {}).items()]
    return f"{tool['name']}({', '.join(args)})"


def qwen_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": tool_schema(t)}} for t in tools]


def build_messages(mode: str, manifest: dict, tools: list[dict], user_text: str):
    """Returns (messages, tools_for_template_or_None).

    A: full JSON schemas in context via Qwen's native tool template (baseline).
    B: compact one-line signatures only (~10x shorter) — the adapter carries the rest.
    C: no tool information at all — the adapter must carry everything.
    """
    head = f"You are the assistant for the {manifest['name']} app. {CURRENT_YEAR_LINE}"
    if mode == "A":
        return [{"role": "system", "content": head},
                {"role": "user", "content": user_text}], qwen_tools(tools)
    if mode == "B":
        sigs = "\n".join("- " + signature(t) for t in tools)
        sys = (f"{head}\nCall exactly one of these tools (? = optional):\n{sigs}\n"
               'Reply as <tool_call>{"name": ..., "arguments": {...}}</tool_call>.')
        return [{"role": "system", "content": sys}, {"role": "user", "content": user_text}], None
    if mode == "C":
        sys = f"{head}\nReply with exactly one tool call."
        return [{"role": "system", "content": sys}, {"role": "user", "content": user_text}], None
    raise ValueError(mode)


def render_prompt(tokenizer, mode, manifest, tools, user_text) -> str:
    msgs, tl = build_messages(mode, manifest, tools, user_text)
    kw = {"tools": tl} if tl else {}
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False, **kw)
    except TypeError:  # templates without enable_thinking
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def render_target(call: dict, eos: str = "<|im_end|>") -> str:
    body = json.dumps({"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False)
    return f"<tool_call>\n{body}\n</tool_call>{eos}"


# --------------------------------------------------------------------------- parsing
_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_call(text: str) -> dict | None:
    m = _CALL_RE.search(text)
    cand = m.group(1) if m else None
    if cand is None:
        s, e = text.find("{"), text.rfind("}")
        if s == -1 or e <= s:
            return None
        cand = text[s:e + 1]
    try:
        obj = json.loads(cand)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "name" not in obj:
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return {"name": obj["name"], "arguments": args if isinstance(args, dict) else {}}


# --------------------------------------------------------------------------- metrics
def _norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        return v.strip().casefold()
    if isinstance(v, list):
        return tuple(_norm(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _norm(x)) for k, x in v.items()))
    return v


def score_call(pred: dict | None, gold: dict, tool_by_name: dict | None = None) -> dict:
    gp = {k: _norm(v) for k, v in gold["arguments"].items()}
    if pred is None:
        return {"parsed": 0, "tool": 0, "exact": 0, "tp": 0, "fp": 0, "fn": len(gp), "schema_valid": 0,
                "hallucinated_keys": 0}
    pp = {k: _norm(v) for k, v in pred["arguments"].items()}
    tool_ok = int(pred["name"] == gold["name"])
    tp = sum(1 for k, v in pp.items() if k in gp and gp[k] == v) if tool_ok else 0
    fp = len(pp) - tp if tool_ok else len(pp)
    fn = len(gp) - tp
    schema_valid = 0
    halluc = 0
    if tool_by_name is not None and pred["name"] in tool_by_name:
        schema = tool_schema(tool_by_name[pred["name"]])
        halluc = sum(1 for k in pred["arguments"] if k not in schema.get("properties", {}))
        try:
            import jsonschema
            jsonschema.validate(pred["arguments"], schema)
            schema_valid = 1
        except Exception:
            schema_valid = 0
    return {"parsed": 1, "tool": tool_ok, "exact": int(tool_ok and pp == gp), "tp": tp, "fp": fp, "fn": fn,
            "schema_valid": schema_valid, "hallucinated_keys": halluc}


def aggregate(scores: list[dict]) -> dict:
    n = max(len(scores), 1)
    tp = sum(s["tp"] for s in scores)
    fp = sum(s["fp"] for s in scores)
    fn = sum(s["fn"] for s in scores)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"n": len(scores),
            "parse_rate": sum(s["parsed"] for s in scores) / n,
            "tool_acc": sum(s["tool"] for s in scores) / n,
            "exact_match": sum(s["exact"] for s in scores) / n,
            "arg_precision": p, "arg_recall": r, "arg_f1": 2 * p * r / max(p + r, 1e-9),
            "schema_valid": sum(s["schema_valid"] for s in scores) / n,
            "hallucinated_keys_per_call": sum(s["hallucinated_keys"] for s in scores) / n}


# ------------------------------------------------------------------ lexical baseline
def _stem(w: str) -> str:
    return w[:5]


def lexical_pick(manifest: dict, user_text: str) -> str:
    """No-model baseline: tool whose name/description words overlap the request most."""
    q = {_stem(w) for w in re.findall(r"[a-z]+", user_text.lower())}

    def s(t):
        name = {_stem(w) for w in t["name"].split("_")}
        desc = {_stem(w) for w in re.findall(r"[a-z]+", t.get("description", "").lower())}
        return len(name & q) * 3 + len(desc & q)

    return max(manifest["tools"], key=s)["name"]
