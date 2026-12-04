"""Turn code-flavored interview text into words a voice can read naturally."""

from __future__ import annotations

import re

_DOTTED = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_IDENT_PIECE_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_EXPR_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|->|=>|>=|<=|==|!=|\S")
_SNAKE_RE = re.compile(r"(?<![\w./@-])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?![A-Za-z0-9_])(\(\))?(?![./@-]\w)")
_PROSE_OPS = tuple((re.compile(rf"\s*{p}\s*"), f" {s} ") for p, s in (
    (">=", "greater than or equal to"), ("<=", "less than or equal to"),
    ("!=", "not equal to"), ("==", "equal to"), ("[-=]>", "to"),
))
_SPELLED = frozenset("ms ttl lru id kv url uri api db sse ui io os ip sql rpc cpu".split())
_UPPER_WORDS = frozenset("JSON REST YAML NULL TRUE FALSE NONE POST HEAD".split())
_EXPR_WORDS = {
    "-": "minus", "+": "plus", "*": "times", "/": "divided by", "%": "modulo", "=": "equals", "==": "equals",
    "!=": "is not equal to", ">=": "is greater than or equal to", "<=": "is less than or equal to",
    ">": "is greater than", "<": "is less than", "->": "returns", "=>": "returns", ".": "dot", ",": ",",
}
_TYPE_MAP = {
    "str": "string", "string": "string", "int": "integer", "float": "float", "number": "number",
    "bool": "boolean", "boolean": "boolean", "bytes": "byte string", "dict": "dictionary", "mapping": "dictionary",
    "map": "dictionary", "record": "dictionary", "list": "list", "sequence": "list", "iterable": "list",
    "array": "list", "tuple": "tuple", "set": "set", "frozenset": "set", "any": "value", "object": "object",
}


def speak_identifier(name: str) -> str:
    out = []
    for c in name.replace(".", " dot ").replace("_", " ").split():
        for p in ([c] if c == "dot" else _IDENT_PIECE_RE.findall(c) or [c]):
            if p.isupper() and len(p) > 1:
                is_w = p in _UPPER_WORDS or (len(p) > 4 and sum(ch in "AEIOU" for ch in p) * 3 >= len(p))
                out.append(p.lower() if is_w else " ".join(p))
            else:
                out.append(" ".join(p.upper()) if p.lower() in _SPELLED else p)
    return " ".join(out)


def _split_top(text: str, sep: str = ",") -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth = max(0, depth + (1 if ch in "([{" else -1 if ch in ")]}" else 0))
        if ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [p.strip() for p in (*parts, text[start:]) if p.strip()]


def _join_and(items: list[str]) -> str:
    if len(items) <= 1 or (len(items) == 2 and not any("," in x for x in items)):
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _speak_type(text: str, *, plural: bool = False, depth: int = 0, require_known: bool = False) -> str | None:
    if depth > 8:
        return None
    if (text := text.strip()).endswith("[]") and len(text) > 2:
        inner = _speak_type(text[:-2], plural=True, depth=depth + 1)
        return f"{'lists' if plural else 'list'} of {inner}" if inner else None
    if is_angle := bool(re.match(r"^[A-Za-z_][A-Za-z0-9_.]*<.*>$", text, re.DOTALL)):
        text = text.replace("<", "[").replace(">", "]")
    def _sub(xs: list[str], pl: bool = False) -> list[str] | None:
        out = [_speak_type(x, plural=pl, depth=depth + 1) for x in xs]
        return [s for s in out if s] if all(out) else None
    if len(union := _split_top(text, "|")) > 1:
        sp = _sub(union, plural)
        conc = [s for m, s in zip(union, sp) if m.lower() != "none"] if sp else []
        return f"{'optional ' if conc and len(conc) < len(union) else ''}{' or '.join(conc or sp)}" if sp else None
    if not (m := re.fullmatch(rf"({_DOTTED})(?:\[(.*)\])?", text, re.DOTALL)):
        return None
    name, args = m[1].rsplit(".", 1)[-1], (None if m[2] is None else _split_top(m[2]))
    lo, noun, sfx = name.lower(), _TYPE_MAP.get(name.lower()), ("s" if plural else "")
    if args == [] or (require_known and not noun and lo not in ("optional", "none") and not is_angle):
        return None
    if lo == "none":
        return "nothing" if args is None else None
    if lo == "optional" and args and len(args) == 1:
        return f"optional {sp[0]}" if (sp := _sub(args, plural)) else None
    base = "dictionaries" if noun == "dictionary" and plural else f"{noun or speak_identifier(name)}{sfx}"
    if args is None:
        return base
    if noun == "tuple":
        if not (mem := [a for a in args if a != "..."]) or not (sp := _sub(mem, True)):
            return None
        same = len(set(sp)) == 1
        hd = {2: "pair", 3: "triple"}.get(len(args), "tuple") if len(mem) == len(args) and same else "tuple"
        return f"{hd}{sfx} of {sp[0] if same else _join_and(_sub(mem) or [])}"
    if noun == "dictionary" and len(args) == 2:
        return f"{base} from {kv[0]} to {kv[1]}" if (kv := _sub(args, True)) else None
    return f"{base} of {_join_and(sp)}" if (sp := _sub(args, noun is not None)) else None


def _speak_expression(text: str) -> str:
    words, prev = [], ""
    for tok in _EXPR_TOKEN_RE.findall(text):
        follows = bool(prev and (prev in ")]" or _IDENT_RE.fullmatch(prev)))
        word = (
            speak_identifier(tok) if _IDENT_RE.fullmatch(tok) else tok if tok[0].isdigit()
            else "at" if tok == "[" and follows else ("of" if follows else "the quantity") if tok == "("
            else "," if tok == ")" else _EXPR_WORDS.get(tok)
        )
        if word is not None:
            words.append(word)
        prev = tok
    return re.sub(r",{2,}", ",", re.sub(r"\s+,", ",", " ".join(words))).strip(" ,")


def speak_code(code: str, _depth: int = 0) -> str:
    def _art(p: str) -> str:
        return f"{'an' if p[:1].lower() in 'aeiou' else 'a'} {p}"
    def _ann(s: str, strip_def: bool = False) -> str | None:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(\S.*)$", s, re.DOTALL)
        ty = _speak_type(m[2].split("=", 1)[0] if strip_def else m[2]) if m else None
        return f"{speak_identifier(m[1])}, {_art(ty)}" if m and ty else None
    if not (code := code.strip()) or code == ":":
        return "a colon" if code else ""
    if _depth > 8:
        return _speak_expression(code)
    if re.fullmatch(rf"{_DOTTED}:?", code):
        return speak_identifier(code.rstrip(":"))
    call = re.match(rf"^({_DOTTED})\((.*)\)\s*(?:->\s*(.+))?$", code, re.DOTALL)
    if call and code.count("(") == code.count(")"):
        args = [
            _ann(a, True) or speak_code(a.split("=", 1)[0] if _IDENT_RE.match(a) else a, _depth + 1)
            for raw in _split_top(call[2]) if (a := raw.lstrip("*")) or True
        ]
        ret = _speak_type(call[3]) if call[3] else None
        tail = f", returning {_art(ret) if ret else _speak_expression(call[3])}" if call[3] else ""
        return speak_identifier(call[1]) + (f" of {_join_and(args)}" if args else "") + tail
    if res := (_ann(code) or ((bare := _speak_type(code, require_known=True)) and _art(bare))):
        return res
    if code[0] in "([" and code[-1] in ")]":
        ends = _split_top(code[1:-1])
        if {code[0], code[-1]} in ({"(", "]"}, {"[", ")"}) and len(ends) == 2:
            l0, l1 = ("inclusive" if code[0] == "[" else "exclusive"), ("inclusive" if code[-1] == "]" else "exclusive")
            return f"from {_speak_expression(ends[0])}, {l0}, to {_speak_expression(ends[1])}, {l1}"
        return ", ".join(_speak_expression(p) for p in ends)
    return _speak_expression(code)


def speak_prose(text: str) -> str:
    def _big_o(m: re.Match[str]) -> str:
        return "O of " + " ".join(m[1].replace("^2", " squared").replace("^3", " cubed").replace("*", " times ").split())
    text = re.sub(r"\bO\(([^()]{1,24})\)", _big_o, text)
    for pat, repl in _PROSE_OPS:
        text = pat.sub(repl, text)
    return _SNAKE_RE.sub(lambda m: speak_identifier(m[1]), text)


def speak_text(text: str) -> str:
    pieces = re.split(r"`([^`]+)`", text)
    out = [speak_prose(p) if i % 2 == 0 else speak_code(p) for i, p in enumerate(pieces)]
    for i in range(1, len(out) - 1, 2):
        if re.search(r", (?:an? |returning )", out[i]) and re.match(r"\s+\w", pieces[i + 1]):
            out[i] += ","
    return "".join(out)
