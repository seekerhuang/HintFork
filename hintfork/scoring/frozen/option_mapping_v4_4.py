from functools import lru_cache
import importlib.util
from pathlib import Path
import re
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sp = importlib.util.spec_from_file_location(
    "scalar_guard_scorer_v2_dependency_v4_4", HERE / "scoring_legacy_v4_4.py"
)
old = importlib.util.module_from_spec(sp)
sp.loader.exec_module(old)
mathver = old.mathver
sympy = mathver.sp
UNITS = {
    "mm": ("L", sympy.Rational(1, 1000)),
    "cm": ("L", sympy.Rational(1, 100)),
    "dm": ("L", sympy.Rational(1, 10)),
    "m": ("L", sympy.Integer(1)),
    "km": ("L", sympy.Integer(1000)),
    "in": ("L", sympy.Rational(127, 5000)),
    "ft": ("L", sympy.Rational(381, 1250)),
    "yd": ("L", sympy.Rational(1143, 1250)),
    "mg": ("M", sympy.Rational(1, 1000000)),
    "g": ("M", sympy.Rational(1, 1000)),
    "kg": ("M", sympy.Integer(1)),
    "s": ("T", sympy.Integer(1)),
    "min": ("T", sympy.Integer(60)),
    "h": ("T", sympy.Integer(3600)),
    "deg": ("A", sympy.pi / 180),
    "rad": ("A", sympy.Integer(1)),
}
ALIASES = {
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "kilometer": "km",
    "kilometers": "km",
    "inches": "in",
    "inch": "in",
    "feet": "ft",
    "foot": "ft",
    "yards": "yd",
    "yard": "yd",
    "seconds": "s",
    "second": "s",
    "sec": "s",
    "minutes": "min",
    "minute": "min",
    "hours": "h",
    "hour": "h",
    "degrees": "deg",
    "degree": "deg",
    "radians": "rad",
    "radian": "rad",
}
UNIT_PATTERN = re.compile(
    "(?<![A-Za-z\\\\])("
    + "|".join(sorted(UNITS, key=len, reverse=True))
    + ")(?![A-Za-z])(?:\\s*\\^\\s*\\{?\\s*([123])\\s*\\}?)?"
)


def public_options(public):
    direct = public.get("choices") or []
    if direct:
        return [(chr(65 + i), str(v)) for i, v in enumerate(direct)]
    text = public.get("option_text")
    if not text:
        text = public.get("query_cot") or public.get("query") or public.get("question", "")
        headings = list(
            re.finditer("(?i)(?:public\\s+answer\\s+choices|choices|options)\\s*[:：]", text)
        )
        if not headings:
            return []
        text = text[headings[-1].end() :]
    markers = list(re.finditer("(?<![A-Za-z])([A-H])\\s*[.．：:、)]\\s*", text))
    if not markers:
        return []
    labels = [m.group(1) for m in markers]
    if len(labels) < 2 or labels[0] != "A" or labels != sorted(set(labels)):
        return []
    out = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        value = text[m.end() : end].strip().rstrip(";；").strip()
        if not value:
            return []
        out.append((m.group(1), value))
    return out


@lru_cache(maxsize=32768)
def surface(text):
    s = str(text).strip().strip("*").strip()
    s = s.replace("²", "^2").replace("³", "^3").replace("−", "-").replace("–", "-")
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\\\\", "\\")
    for token in ["\\(", "\\)", "\\[", "\\]", "\\left", "\\right", "\\displaystyle"]:
        s = s.replace(token, "")
    s = (
        s.replace("$", "")
        .replace("\\,", " ")
        .replace("\\;", " ")
        .replace("\\!", "")
        .replace("~", " ")
        .replace("\\%", "%")
    )
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub("(?<![\\w.])([+-]?)\\.(\\d+)", "\\g<1>0.\\2", s)
    if s.endswith(".") and (not s.endswith("..")):
        s = s[:-1]
    return s.strip().rstrip("。")


def _unwrap_unit(m):
    content = m.group(1).strip().replace("~", " ")
    normalized = ALIASES.get(content.casefold(), content.casefold())
    return " " + normalized + " " if normalized in UNITS else m.group(0)


@lru_cache(maxsize=65536)
def quantity(text):
    s = surface(text)
    s = re.sub("\\\\(?:mathrm|text|mbox)\\s*\\{([^{}]*)\\}", _unwrap_unit, s)
    for name, unit in sorted(ALIASES.items(), key=lambda x: -len(x[0])):
        s = re.sub("\\b" + re.escape(name) + "\\b", unit, s, flags=re.I)
    degree = bool("°" in s or "\\circ" in s)
    s = re.sub("\\^\\s*(?:\\{\\s*\\\\circ\\s*\\}|\\\\circ)", " ", s)
    s = s.replace("\\circ", " ").replace("°", " ")
    found = []

    def take(m):
        unit = m.group(1)
        power = int(m.group(2) or 1)
        found.append((UNITS[unit][0], power, str(UNITS[unit][1] ** power), unit))
        return " "

    s = UNIT_PATTERN.sub(take, s)
    if degree:
        found.append(("A", 1, str(sympy.pi / 180), "deg"))
    percent = s.strip().endswith("%")
    if len(found) > 1 or (percent and found):
        return dict(
            expression=s.strip(),
            unit=None,
            unsupported_compound_units=found,
            explicit_dimensionless=percent,
        )
    if percent:
        s = "(" + s.strip()[:-1] + ")/100"
    s = s.replace("\\%", "%")
    return dict(
        expression=s.strip(),
        unit=found[0] if found else None,
        unsupported_compound_units=[],
        explicit_dimensionless=percent,
    )


@lru_cache(maxsize=32768)
def requested_option_unit(question):
    s = surface(question)
    s = re.sub("\\\\(?:mathrm|text|mbox)\\s*\\{([^{}]*)\\}", _unwrap_unit, s)
    for name, unit in sorted(ALIASES.items(), key=lambda x: -len(x[0])):
        s = re.sub("\\b" + re.escape(name) + "\\b", unit, s, flags=re.I)
    s = re.sub("\\^\\s*(?:\\{\\s*\\\\circ\\s*\\}|\\\\circ)", " deg ", s)
    s = s.replace("\\circ", " deg ").replace("°", " deg ")
    names = "|".join(sorted(UNITS, key=len, reverse=True))
    pattern = re.compile(
        "\\bin\\s+(?:units?\\s+of\\s+)?(?:(square|cubic)\\s+)?("
        + names
        + ")(?![A-Za-z])(?:\\s*\\^\\s*\\{?\\s*([123])\\s*\\}?)?",
        re.I,
    )
    requested = []
    for match in pattern.finditer(s):
        prefix, unit, power = match.groups()
        unit = unit.casefold()
        power = int(
            power or (2 if prefix and prefix.casefold() == "square" else 3 if prefix else 1)
        )
        requested.append((UNITS[unit][0], power, str(UNITS[unit][1] ** power), unit))
    return requested[0] if requested and len(set(requested)) == 1 else None


def _split_top(text, delimiter=","):
    depth = 0
    start = 0
    out = []
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == delimiter and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


def structure(text, question=""):
    s = surface(text)
    dimensions = bool(
        UNIT_PATTERN.search(re.sub("\\\\(?:mathrm|text)\\s*\\{([^{}]*)\\}", _unwrap_unit, s))
    ) or bool(re.search("dimensions|measurements|length and width", question, re.I))
    parts = re.split("\\\\times|×|\\s+by\\s+", s)
    if len(parts) > 1 and dimensions:
        return ("dimensions", tuple(parts))
    if len(s) > 2 and s[0] in "([" and (s[-1] in ")]"):
        parts = _split_top(s[1:-1])
        if len(parts) > 1:
            brackets = (
                "coordinate"
                if re.search("coordinates?|ordered pair", question, re.I)
                else s[0] + s[-1]
            )
            return ("tuple:" + brackets, tuple(parts))
    return ("scalar", (s,))


def _unit_key(unit):
    return None if unit is None else tuple(unit[:3])


@lru_cache(maxsize=131072)
def math_equal(a, b, scale_a="1", scale_b="1"):
    a, b = (surface(a), surface(b))
    if not a or not b:
        return False
    if a.casefold() == b.casefold() and scale_a == scale_b:
        return True
    prose = re.compile("(?<![A-Za-z\\\\])[A-Za-z]{3,}(?![A-Za-z])")
    allowed = {"sqrt", "sin", "cos", "tan", "log", "ln", "pi", "infty", "frac", "text", "mathrm"}
    if any((m.group(0).casefold() not in allowed for s in [a, b] for m in prose.finditer(s))):
        return False
    try:
        aa = mathver.expression(a)
        bb = mathver.expression(b)
        if aa is None or bb is None:
            return False
        aa = aa * sympy.sympify(scale_a)
        bb = bb * sympy.sympify(scale_b)
        return mathver.expr_equal(aa, bb)
    except Exception:
        return False


def unique_option(value, public):
    options = public_options(public)
    if not options:
        return dict(option=None, reason="no_public_options", matches=[], options=[])
    labels = "".join((label for label, _ in options))
    letter = old.choice_letter(value, letters=labels)
    if letter:
        return dict(
            option=letter, reason="explicit_option_letter", matches=[letter], options=options
        )
    question = public.get("question", "")
    shape, parts = structure(value, question)
    option_shapes = [structure(v, question) for _, v in options]
    profiles = []
    for kind, components in option_shapes:
        profiles.append(tuple((_unit_key(quantity(c)["unit"]) for c in components)))
    homogeneous = len(set(profiles)) == 1
    requested = requested_option_unit(question)
    matches = []
    comparisons = []
    for (label, raw), (kind, components) in zip(options, option_shapes):
        equal = kind == shape and len(parts) == len(components)
        details = []
        if equal:
            for p, o in zip(parts, components):
                left, right = (quantity(p), quantity(o))
                if left["unsupported_compound_units"] or right["unsupported_compound_units"]:
                    ok = surface(p).casefold() == surface(o).casefold()
                    reason = "literal_only_compound_unit"
                else:
                    lu, ru = (left["unit"], right["unit"])
                    reason = "math_and_unit_match"
                    if requested is not None:
                        if lu is None and (not left["explicit_dimensionless"]):
                            lu = requested
                            reason = "prediction_unit_requested_by_public_question"
                        if ru is None and (not right["explicit_dimensionless"]):
                            ru = requested
                            reason = "option_unit_requested_by_public_question"
                    if (
                        left["explicit_dimensionless"]
                        and ru is not None
                        or (right["explicit_dimensionless"] and lu is not None)
                    ):
                        details.append(
                            dict(equal=False, reason="dimensionless_percent_vs_physical_quantity")
                        )
                        equal = False
                        break
                    if lu is None and ru is not None:
                        if homogeneous:
                            lu = ru
                            reason = "predicted_unit_inherited_from_common_options"
                        else:
                            details.append(dict(equal=False, reason="ambiguous_omitted_unit"))
                            equal = False
                            break
                    elif lu is not None and ru is None:
                        details.append(dict(equal=False, reason="unresolved_option_unit"))
                        equal = False
                        break
                    if lu is not None and ru is not None and (lu[:2] != ru[:2]):
                        ok = False
                        reason = "incompatible_physical_dimensions"
                    else:
                        ok = math_equal(
                            left["expression"],
                            right["expression"],
                            lu[2] if lu else "1",
                            ru[2] if ru else "1",
                        )
                details.append(dict(equal=bool(ok), reason=reason, prediction=left, option=right))
                if not ok:
                    equal = False
                    break
        comparisons.append(dict(option=label, equal=bool(equal), details=details))
        if equal:
            matches.append(label)
    return dict(
        option=matches[0] if len(matches) == 1 else None,
        reason=(
            "unique_public_option_value"
            if len(matches) == 1
            else "ambiguous_equivalent_options" if len(matches) > 1 else "no_option_value_match"
        ),
        matches=matches,
        options=options,
        comparisons=comparisons,
        unit_profile_homogeneous=homogeneous,
    )
