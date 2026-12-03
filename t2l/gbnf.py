"""JSON Schema (the subset our manifests use) -> llama.cpp GBNF grammar.

Mirrors XGrammar's behaviour in t2l/grammar.py so the Pi decodes exactly like the evaluation:
  * properties in schema order, optional ones may be skipped, no additional properties
  * compact separators `, ` and `: ` (what json.dumps produces, i.e. what the model was trained on)
  * an optional trailing newline after the JSON: the model usually closes with the single token `"}}\\n`,
    and forbidding that token pushes it into adding extra optional arguments
Plus: numbers get at most as many integer digits as their `maximum` allows (no `1000000000000000`).

Supported: object/properties/required, string (enum, const, pattern, maxLength), integer, number,
boolean, array (items), anyOf. Regex patterns: literals, [classes], (groups), ?, *, +, {n}, {n,m}.
"""
from __future__ import annotations

import json
import re

CHAR = r'char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})'


def lit(s: str) -> str:
    """GBNF string literal for the exact text s."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


class _Builder:
    def __init__(self):
        self.rules: dict[str, str] = {}
        self.n = 0

    def add(self, name: str, body: str) -> str:
        base, i = re.sub(r"[^a-zA-Z0-9-]+", "-", name).strip("-") or "r", 0
        key = base
        while key in self.rules and self.rules[key] != body:
            i += 1
            key = f"{base}-{i}"
        self.rules[key] = body
        return key

    # ------------------------------------------------------------------ values
    def value(self, s: dict, name: str) -> str:
        if "anyOf" in s:
            return self.add(name, " | ".join(self.value(x, f"{name}-{i}") for i, x in enumerate(s["anyOf"])))
        if "const" in s:
            return self.add(name, lit(json.dumps(s["const"], ensure_ascii=False)))
        if "enum" in s:
            return self.add(name, " | ".join(lit(json.dumps(v, ensure_ascii=False)) for v in s["enum"]))
        t = s.get("type")
        if t == "object" or "properties" in s:
            return self.obj(s, name)
        if t == "string":
            if "pattern" in s:
                return self.add(name, '"\\"" ' + regex_to_gbnf(s["pattern"]) + ' "\\""')
            hi = s.get("maxLength")
            lo = s.get("minLength", 0)
            rep = f"{{{lo},{hi}}}" if hi is not None else ("*" if not lo else f"{{{lo},}}")
            return self.add(name, f'"\\"" char{rep} "\\""')
        if t == "integer":
            return self.add(name, self.digits(s, integer=True))
        if t == "number":
            return self.add(name, self.digits(s, integer=False))
        if t == "boolean":
            return self.add(name, '"true" | "false"')
        if t == "array":
            item = self.value(s.get("items", {"type": "string", "maxLength": 120}), name + "-item")
            return self.add(name, f'"[" ({item} (", " {item})*)? "]"')
        if t == "null":
            return self.add(name, '"null"')
        # untyped: any JSON scalar
        return self.add(name, '"\\"" char{0,120} "\\"" | "-"? [0-9]{1,15} ("." [0-9]{1,6})? | "true" | "false"')

    @staticmethod
    def digits(s: dict, integer: bool) -> str:
        mx, mn = s.get("maximum"), s.get("minimum")
        width = len(str(int(abs(mx)))) if isinstance(mx, (int, float)) else 15
        if isinstance(mn, (int, float)):
            width = max(width, len(str(int(abs(mn)))))
        neg = "" if (isinstance(mn, (int, float)) and mn >= 0) else '"-"? '
        whole = f'("0" | [1-9] [0-9]{{0,{max(0, width - 1)}}})'
        return neg + whole + ("" if integer else ' ("." [0-9]{1,6})?')

    def obj(self, s: dict, name: str) -> str:
        """Keys in ANY order, each at most once, all required keys present.

        One rule per subset of already-written keys (2^n rules; tools have <= 8 parameters). Schema-order
        grammars (XGrammar's JSON-schema mode, llama.cpp's converter) reject 3.7% of our gold calls and
        stop the model from adding an argument it skipped earlier."""
        props = list(s.get("properties", {}).items())
        n = len(props)
        if n > 10:
            raise ValueError(f"{name}: {n} properties is too many for the subset grammar")
        req = sum(1 << i for i, (k, _) in enumerate(props) if k in set(s.get("required", [])))
        kv = [self.add(f"{name}-kv-{k}", f'{lit(json.dumps(k) + ": ")} {self.value(v, f"{name}-{k}")}')
              for k, v in props]
        for mask in range((1 << n) - 1, -1, -1):
            alts = [('", " ' if mask else "") + f"{kv[i]} {name}-s{mask | (1 << i)}"
                    for i in range(n) if not mask & (1 << i)]
            if mask & req == req:
                alts.append('""')
            self.rules[f"{name}-s{mask}"] = " | ".join(alts) if alts else '""'
        return self.add(name, f'"{{" {name}-s0 "}}"')


def regex_to_gbnf(pattern: str) -> str:
    """Translate the simple anchored regexes used in manifests to a GBNF sequence."""
    p = pattern[1:] if pattern.startswith("^") else pattern
    p = p[:-1] if p.endswith("$") else p
    out, i = [], 0

    def atom():
        nonlocal i
        c = p[i]
        if c == "[":
            j = p.index("]", i + 1)
            cls = p[i:j + 1]
            i = j + 1
            return cls
        if c == "(":
            depth, j = 0, i
            while True:
                if p[j] == "(":
                    depth += 1
                elif p[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = p[i + 1:j]
            i = j + 1
            return "(" + " | ".join(regex_to_gbnf(alt) for alt in inner.split("|")) + ")"
        if c == "\\":
            i += 2
            e = p[i - 1]
            return {"d": "[0-9]", "s": "[ \\t]", "w": "[a-zA-Z0-9_]"}.get(e, lit(e))
        if c == ".":
            i += 1
            return "char"
        i += 1
        return lit(c)

    while i < len(p):
        a = atom()
        if i < len(p) and p[i] in "?*+":
            a += p[i]
            i += 1
        elif i < len(p) and p[i] == "{":
            j = p.index("}", i)
            a += p[i:j + 1]
            i = j + 1
        out.append(a)
    return " ".join(out) if out else '""'


def schema_to_gbnf(schema: dict, trailing_newline=True) -> str:
    b = _Builder()
    call = b.value(schema, "call")
    root = f'{call} "\\n"?' if trailing_newline else call
    lines = [f"root ::= {root}"] + [f"{k} ::= {v}" for k, v in b.rules.items()] + [CHAR]
    return "\n".join(lines) + "\n"
