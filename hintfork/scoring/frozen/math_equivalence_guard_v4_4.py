from pathlib import Path
from functools import lru_cache
import re

HERE = Path(__file__).resolve().parent
from math_verify import parse, verify, LatexExtractionConfig
import sympy as sp


def final_answer(text):
    text = str(text)
    candidates = []
    for m in re.finditer("(?im)^[ \\t]*(?:final[ \\t]+)?answer[ \\t]*[:：][ \\t]*(.*)$", text):
        value = m.group(1).strip()
        if value:
            candidates.append((m.start(), value))
    for m in re.finditer("\\\\boxed\\s*\\{", text):
        begin = m.end()
        depth = 1
        for i in range(begin, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                candidates.append((m.start(), text[begin:i]))
                break
    if candidates:
        return max(candidates, key=lambda x: x[0])[1]
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else ""


def normalize_surface(text):
    s = str(text).strip().strip("*").strip()
    for part in ["\\(", "\\)", "\\[", "\\]", "\\left", "\\right", "\\displaystyle"]:
        s = s.replace(part, "")
    s = (
        s.replace("$", "")
        .replace("−", "-")
        .replace("–", "-")
        .replace("π", "\\pi")
        .replace("：", ":")
        .replace("，", ",")
    )
    s = re.sub("\\\\number\\s*\\{([^{}]*)\\}", "\\1", s)
    s = re.sub("(?:\\{\\s*\\})?\\s*\\^\\s*(?:\\{\\s*\\\\circ\\s*\\}|\\\\circ)", "", s)
    s = s.replace("°", "").replace("\\circ", "")
    s = re.sub("(?<!\\\\)\\bsqrt\\s*\\(([^()]*)\\)", "\\\\sqrt{\\1}", s)
    s = re.sub("√\\s*(\\d+(?:\\.\\d+)?)", "\\\\sqrt{\\1}", s)
    s = re.sub("(?<![A-Za-z\\\\])pi(?![A-Za-z])", lambda _: "\\pi", s)
    s = s.replace("≤", "\\leq ").replace("≥", "\\geq ").replace("≠", "\\ne ")
    s = s.replace("\\,", " ").replace("\\!", " ").replace("\\;", " ")
    s = re.sub(
        "\\\\(?:text|mathrm)\\s*\\{\\s*((?:c|d|k|m)?m|kg|g|s|hours?|minutes?|seconds?|degrees?|radians?|square units?|cubic units?)\\s*\\}",
        " \\1",
        s,
        flags=re.I,
    )
    s = re.sub(
        "\\s*(?:square\\s+units?|cubic\\s+units?|square\\s+cm|cubic\\s+cm|meters?|metres?|centimeters?|centimetres?|decimeters?|decimetres?|nautical\\s+miles|minutes?|seconds?|hours?|degrees?|radians?|students?|pages?|apples?|cubes?|triangles?|questions\\s+per\\s+student|points²)\\s*[.。]*$",
        "",
        s,
        flags=re.I,
    )
    s = re.sub("(?<=[0-9})])\\s*(?:cm|dm|mm|km|m|kg|g|s)(?:²|³|\\^\\s*\\{?[23]\\}?)?\\s*$", "", s)
    if "=" in s:
        s = re.sub(
            "\\(\\s*([A-Za-z]\\s*(?:[<>]|\\\\geq|\\\\leq)[^()]*)\\)\\s*$",
            lambda m: ", " + m.group(1).strip(),
            s,
        )
    return s.strip().strip(".。").strip()


def atomize_segments(s):
    protected = {}

    def keep(m):
        content = m.group(1)
        if re.fullmatch("[A-Z]{2,}", content):
            return "\\theta_{" + content.lower() + "}"
        key = "zzprotected" + str(len(protected)) + "zz"
        protected[key] = m.group(0)
        return key

    s = re.sub("\\\\(?:mathrm|text|operatorname)\\{([^{}]*)\\}", keep, s)
    s = re.sub(
        "(?<![A-Za-z])([A-Z]{2,})(?![A-Za-z])", lambda m: "\\theta_{" + m.group(1).lower() + "}", s
    )
    for key, value in protected.items():
        s = s.replace(key, value)
    return s


@lru_cache(maxsize=32768)
def expression(s):
    if not s:
        return None
    parsed = parse(
        "$" + atomize_segments(s) + "$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=3,
    )
    return parsed[0] if parsed else None


def split_top(s):
    parts = []
    start = 0
    depth = 0
    for i, c in enumerate(s):
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c in ",;" and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    parts.append(s[start:].strip())
    return parts


def reference_kind(gold, question=""):
    g = normalize_surface(gold)
    if g in {"=", "<", ">", "\\leq", "\\geq", "\\ne"}:
        return "comparison"
    if g.count(":") >= 2:
        return "ratio"
    if re.fullmatch("[+-]?\\d+(?:\\.\\d+)?(?:\\s+[+-]?\\d+(?:\\.\\d+)?)+", g):
        return "ordered_values"
    if g.startswith("(") and g.endswith(")") and (len(split_top(g[1:-1])) > 1):
        if re.search("coordinates?|ordered\\s+pair|point\\s+P.*correspond", question, re.I) and (
            not re.search("(?:range|set of values|value range)", question, re.I)
        ):
            return "coordinate"
    return "expression"


def components(s, kind):
    if kind == "ratio":
        parts = s.split(":")
    else:
        s = re.sub("^\\s*(?:point\\s*)?[A-Z][A-Za-z0-9\\']*\\s*=\\s*(?=[([])", "", s)
        if s.startswith("(") and s.endswith(")") or (s.startswith("[") and s.endswith("]")):
            s = s[1:-1]
        parts = split_top(re.sub("\\s+and\\s+", ",", s, flags=re.I))
        if len(parts) == 1 and kind == "ordered_values":
            parts = s.split()
        if kind == "coordinate" and any(("=" in p for p in parts)):
            labelled = [re.fullmatch("\\s*([xy])\\s*=\\s*(.+)", p, re.I) for p in parts]
            if len(parts) != 2 or not all(labelled):
                return [None]
            values = {m.group(1).lower(): m.group(2) for m in labelled}
            if set(values) != {"x", "y"}:
                return [None]
            parts = [values["x"], values["y"]]
    return [expression(p) for p in parts]


def expr_equal(gold, pred):
    if gold is None or pred is None:
        return False
    return bool(
        verify(
            [gold], [pred], float_rounding=6, numeric_precision=15, strict=True, timeout_seconds=3
        )
    )


def grade_raw(prediction, gold, question=""):
    g = normalize_surface(gold)
    p = normalize_surface(prediction)
    kind = reference_kind(gold, question)
    if kind == "comparison":
        words = {
            "equal": "=",
            "equals": "=",
            "equal to": "=",
            "less than": "<",
            "greater than": ">",
            "≤": "\\leq",
            "≥": "\\geq",
            "!=": "\\ne",
        }
        pp = words.get(p.lower(), p)
        return {
            "score": float(pp == g),
            "kind": kind,
            "gold_parsed": True,
            "prediction_parsed": bool(pp),
            "gold_normalized": g,
            "prediction_normalized": p,
        }
    if kind in {"coordinate", "ordered_values", "ratio"}:
        gg = components(g, kind)
        pp = components(p, kind)
        ok = len(gg) == len(pp) and all((x is not None for x in gg + pp))
        if ok and kind == "ratio":
            if not all(
                (
                    isinstance(value, sp.Expr) and (not getattr(value, "is_Matrix", False))
                    for value in gg + pp
                )
            ):
                return {
                    "score": 0.0,
                    "kind": kind,
                    "gold_parsed": True,
                    "prediction_parsed": True,
                    "gold_normalized": g,
                    "prediction_normalized": p,
                    "comparison_supported": False,
                    "comparison_status": "not_comparable_non_scalar_ratio",
                    "not_comparable_reason": "ratio_operands_require_scalar_SymPy_Expr",
                    "gold_component_types": [type(value).__name__ for value in gg],
                    "prediction_component_types": [type(value).__name__ for value in pp],
                }
            ok = bool(gg[0] != 0 and pp[0] != 0) and all(
                (expr_equal(sp.cancel(x / gg[0]), sp.cancel(y / pp[0])) for x, y in zip(gg, pp))
            )
        elif ok:
            ok = all((expr_equal(x, y) for x, y in zip(gg, pp)))
        gp = bool(gg) and all((x is not None for x in gg))
        return {
            "score": float(ok) if gp else None,
            "kind": kind,
            "gold_parsed": gp,
            "prediction_parsed": bool(pp) and all((x is not None for x in pp)),
            "gold_normalized": g,
            "prediction_normalized": p,
        }
    gg = expression(g)
    pp = expression(p)
    return {
        "score": float(expr_equal(gg, pp)) if gg is not None else None,
        "kind": kind,
        "gold_parsed": gg is not None,
        "prediction_parsed": pp is not None,
        "gold_normalized": g,
        "prediction_normalized": p,
        "gold_expression": str(gg),
        "prediction_expression": str(pp),
    }


def grade(text, gold, question=""):
    answer = final_answer(text)
    out = grade_raw(answer, gold, question)
    out["extracted_answer"] = answer
    return out


def reward(text, gold, question=""):
    out = grade(text, gold, question)
    if not out["gold_parsed"]:
        raise ValueError("Unparsed reference answer; stop instead of assigning false failure")
    return out["score"]
