from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_vendor/mathruler"))
from mathruler.grader import extract_boxed_content, grade_answer, are_equal_under_sympy, _normalize
from .math_backend import MathRulerEngine

ENGINE = MathRulerEngine(timeout_seconds=3.0)


class ScoringUnresolved(RuntimeError):
    pass


VERSION = "MathRuler0.1.0_reviewed_units_structure_v5"
UNITS = {
    "mm": ("L", Fraction(1, 1000)),
    "cm": ("L", Fraction(1, 100)),
    "m": ("L", Fraction(1)),
    "km": ("L", Fraction(1000)),
    "in": ("L", Fraction(127, 5000)),
    "ft": ("L", Fraction(381, 1250)),
    "yd": ("L", Fraction(1143, 1250)),
    "units": ("U", Fraction(1)),
    "deg": ("A", None),
    "rad": ("A", None),
}
ALIASES = {
    "millimeter": "mm",
    "millimeters": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "meter": "m",
    "meters": "m",
    "kilometer": "km",
    "kilometers": "km",
    "inch": "in",
    "inches": "in",
    "foot": "ft",
    "feet": "ft",
    "yard": "yd",
    "yards": "yd",
    "degree": "deg",
    "degrees": "deg",
    "radian": "rad",
    "radians": "rad",
    "unit": "units",
}
for singular, plural in [
    ("student", "students"),
    ("cube", "cubes"),
    ("point", "points"),
    ("car", "cars"),
    ("stick", "sticks"),
    ("matchstick", "matchsticks"),
    ("item", "items"),
    ("seat", "seats"),
    ("tree", "trees"),
    ("employee", "employees"),
    ("rhombus", "rhombi"),
    ("person", "people"),
    ("book", "books"),
    ("ball", "balls"),
    ("piece", "pieces"),
    ("page", "pages"),
    ("cup", "cups"),
    ("rotation", "rotations"),
    ("turn", "turns"),
    ("sheet", "sheets"),
    ("worker", "workers"),
    ("coin", "coins"),
]:
    UNITS[plural] = ("count:" + plural, Fraction(1))
    ALIASES[singular] = plural
UNITS.update(
    {
        "s": ("T", Fraction(1)),
        "min": ("T", Fraction(60)),
        "h": ("T", Fraction(3600)),
        "kg": ("M", Fraction(1)),
        "g": ("M", Fraction(1, 1000)),
        "mg": ("M", Fraction(1, 1000000)),
        "yuan": ("currency:CNY", Fraction(1)),
        "yuan/kg": ("price:CNY/kg", Fraction(1)),
        "mg/L": ("concentration:mg/L", Fraction(1)),
        "Ω": ("resistance", Fraction(1)),
    }
)
ALIASES.update(
    {
        "second": "s",
        "seconds": "s",
        "minute": "min",
        "minutes": "min",
        "hour": "h",
        "hours": "h",
        "kilogram": "kg",
        "kilograms": "kg",
        "gram": "g",
        "grams": "g",
        "milligram": "mg",
        "milligrams": "mg",
    }
)


def canonical(value, requested_variable=None, *, physical_context=False):
    text = str(value).strip().replace("−", "-").replace("²", "^2").replace("³", "^3")
    angular = (
        text.replace("^\\circ", "°").replace("^{\\circ}", "°").replace("′", "'").replace("″", '"')
    )
    dms = re.fullmatch(
        "\\s*([+-]?\\d+)\\s*°\\s*(\\d+)\\s*'(?:\\s*(\\d+(?:\\.\\d+)?)\\s*\")?\\s*", angular
    )
    if dms and int(dms[2]) < 60 and (dms[3] is None or Decimal(dms[3]) < 60):
        sign = "-" if dms[1].startswith("-") else ""
        text = (
            sign
            + "("
            + str(abs(int(dms[1])))
            + "+"
            + dms[2]
            + "/60+"
            + (dms[3] or "0")
            + "/3600) deg"
        )
    spelled_unit = bool(re.search("(?i)\\b(?:meters?|seconds?|hours?|grams?)\\s*$", text))
    tex_unit = bool(re.search("\\\\(?:text|mathrm|mbox)\\s*\\{\\s*[mshg]\\s*\\}\\s*$", text))
    text = re.split("≈|\\\\approx\\b", text)[-1].strip()
    for i, c in enumerate("①②③④⑤⑥⑦⑧⑨", 1):
        text = text.replace(c, str(i))
    for a, b in [
        ("±", "\\pm"),
        ("≤", "\\leq"),
        ("≥", "\\geq"),
        ("＜", "<"),
        ("＞", ">"),
        ("∪", "\\cup"),
        ("∞", "\\infty"),
        ("≅", "\\cong"),
        ("∠", "\\angle "),
        ("º", "°"),
        ("．", "."),
    ]:
        text = text.replace(a, b)
    text = text.rstrip("。．").strip()
    for a, b in [("\\(", "\\)"), ("\\[", "\\]")]:
        if text.startswith(a) and text.endswith(b):
            text = text[len(a) : -len(b)].strip()
    text = text.replace("π", "\\pi ").replace("×", "\\cdot ").replace("·", "\\cdot ")
    text = re.sub("√\\s*(\\d+(?:\\.\\d+)?|[A-Za-z])", lambda m: "\\sqrt{" + m.group(1) + "}", text)
    text = re.sub("√\\s*\\(([^()]*)\\)", lambda m: "\\sqrt{" + m.group(1) + "}", text)
    text = text.replace("\\left", "").replace("\\right", "").replace("$", "")
    for a, b in [
        ("\\leqslant", "\\leq"),
        ("\\geqslant", "\\geq"),
        ("\\boldsymbol", "\\mathbf"),
        ("∥", "\\parallel"),
        ("//", "\\parallel"),
        ("←", "\\gets"),
    ]:
        text = text.replace(a, b)
    for token in ["\\,", "\\;", "\\!", "\\quad", "\\qquad"]:
        text = text.replace(token, " ")
    text = re.sub("\\\\(?:mathrm|text|mbox)\\s*\\{([^{}]*)\\}", lambda m: m.group(1), text)
    prose = re.sub("\\s+", " ", text).strip().casefold().rstrip(".。")
    if re.fullmatch(
        "(?:not enough|insufficient) (?:information|data)|underdetermined|(?:cannot|can not|can\\x27t) be (?:uniquely )?determined(?: from (?:the )?given (?:information|data))?",
        prose,
    ):
        text = "underdetermined"
    elif prose in (
        "no solution",
        "no solutions",
        "there is no solution",
        "inconsistent conditions",
    ):
        text = "no solution"
    text = re.sub("\\^\\s*\\{?\\s*\\\\circ\\s*\\}?", " deg", text).replace("°", " deg")
    trig = "(?<![A-Za-z\\\\])(\\\\?(?:sin|cos|tan)(?:\\s*\\^\\s*(?:\\{\\s*[+-]?\\d+\\s*\\}|[+-]?\\d+))?)"
    text = re.sub(
        trig + "\\s*\\(\\s*([^()]*)\\s+deg\\s*\\)",
        lambda m: m[1] + "((" + m[2].strip() + ")*\\pi/180)",
        text,
    )
    text = re.sub(
        trig + "\\s*([+-]?\\d+(?:\\.\\d+)?)\\s+deg\\b",
        lambda m: m[1] + "((" + m[2] + ")*\\pi/180)",
        text,
    )
    for name, unit in sorted(ALIASES.items(), key=lambda row: -len(row[0])):
        text = re.sub("(?<![A-Za-z])" + name + "(?![A-Za-z])", unit, text, flags=re.I)
    text = re.sub(
        "\\b(square|cubic)\\s+(" + "|".join(UNITS) + ")\\b",
        lambda m: m.group(2) + ("^2" if m.group(1) == "square" else "^3"),
        text,
        flags=re.I,
    )
    text = re.sub(
        "\\b(?:sq\\.?\\s+)(" + "|".join(UNITS) + ")\\b",
        lambda m: m.group(1) + "^2",
        text,
        flags=re.I,
    )
    text = re.sub(
        "\\b(?:cu\\.?\\s+)(" + "|".join(UNITS) + ")\\b",
        lambda m: m.group(1) + "^3",
        text,
        flags=re.I,
    )
    text = re.sub("(?<![A-Za-z])in\\.(?=\\s|\\^|$)", "in", text)
    match = re.fullmatch("\\s*([A-Za-zα-ωΑ-Ω](?:[A-Z]|_\\{?\\w+\\}?)?)\\s*=\\s*([^=]+)", text)
    if match and requested_variable is not None and (match.group(1) == requested_variable):
        text = match.group(2)
    unit = None
    match = re.search(
        "(?<![A-Za-z\\\\])(" + "|".join(UNITS) + ")\\s*(?:\\^\\s*\\{?([+-]?\\d+)\\}?)?\\s*$", text
    )
    if match and text[: match.start()].strip():
        spaced_scalar = (
            bool(re.fullmatch("[\\d\\s.+*/()^\\\\{}-]+", text[: match.start()]))
            and match.start() > 0
            and text[match.start() - 1].isspace()
        )
        if (
            match.group(1) not in ("m", "s", "h", "g")
            or physical_context
            or spelled_unit
            or tex_unit
            or spaced_scalar
        ):
            unit = (match.group(1), int(match.group(2) or 1))
            text = text[: match.start()]
    return dict(
        expression=re.sub("\\s+", " ", text).strip(),
        unit=unit,
        explicit_percent=bool(re.search("(?:\\\\%|%)\\s*$", text)),
    )


def target_variable(question):
    candidates = re.findall(
        "(?i)\\b(?:find|solve\\s+for|value\\s+of|length\\s+of(?:\\s+segment)?)\\s+(?:the\\s+value\\s+of\\s+)?\\$?\\s*([a-z][A-Z]?)\\s*(?:\\$|[?.]|$)",
        question,
    )
    return candidates[-1] if len(set(candidates)) == 1 else None


def equivalent_math(left, right):
    left, right = (s.strip().replace("\\{", "{").replace("\\}", "}") for s in (left, right))
    if left == right:
        return bool(left) and left != "None"
    from .geometry import is_geometry, equivalent as geometry_equivalent

    if is_geometry(left) or is_geometry(right):
        return geometry_equivalent(left, right) is True

    def split_top(text):
        depth = 0
        start = 0
        items = []
        for i, c in enumerate(text):
            if c in "({[":
                depth += 1
            elif c in ")}]":
                depth -= 1
            elif c == "," and depth == 0:
                items.append(text[start:i])
                start = i + 1
        items.append(text[start:])
        return items

    def pm(text):
        return [text.replace("\\pm", "+"), text.replace("\\pm", "-")] if "\\pm" in text else None

    lp, rp = (pm(left), pm(right))
    if lp or rp:
        lvalues = lp or (
            split_top(left[1:-1]) if left.startswith("{") and left.endswith("}") else [left]
        )
        rvalues = rp or (
            split_top(right[1:-1]) if right.startswith("{") and right.endswith("}") else [right]
        )
        if len(lvalues) != len(rvalues):
            return False
        remaining = list(rvalues)
        for value in lvalues:
            found = next(
                (i for i, other in enumerate(remaining) if equivalent_math(value, other)), None
            )
            if found is None:
                return False
            remaining.pop(found)
        return not remaining
    if (
        left.startswith("{")
        and left.endswith("}")
        and right.startswith("{")
        and right.endswith("}")
    ):
        lvalues, rvalues = (split_top(left[1:-1]), split_top(right[1:-1]))
        if len(lvalues) != len(rvalues):
            return False
        remaining = list(rvalues)
        for value in lvalues:
            found = next(
                (i for i, other in enumerate(remaining) if equivalent_math(value, other)), None
            )
            if found is None:
                return False
            remaining.pop(found)
        return not remaining
    if (
        left[:1] in ("(", "[")
        and left[-1:] in (")", "]")
        and (right[:1] in ("(", "["))
        and (right[-1:] in (")", "]"))
    ):
        lvalues, rvalues = (split_top(left[1:-1]), split_top(right[1:-1]))
        if len(lvalues) > 1 or len(rvalues) > 1:
            return (
                left[0] == right[0]
                and left[-1] == right[-1]
                and (len(lvalues) == len(rvalues))
                and all((equivalent_math(a, b) for a, b in zip(lvalues, rvalues)))
            )
    if left.count("=") == right.count("=") == 1:
        la, lb = left.split("=")
        ra, rb = right.split("=")
        la, lb, ra, rb = (s.strip() for s in (la, lb, ra, rb))
        if equivalent_math(la, ra):
            return equivalent_math(lb, rb)
        if la == rb and lb == ra:
            return True
        return False
    if (left.count("=") == 1) != (right.count("=") == 1):
        return False
    ratio = "^\\s*([^:]+)\\s*:\\s*([^:]+)\\s*$"
    for name, value in [("left", left), ("right", right)]:
        m = re.fullmatch(ratio, value)
        if m:
            value = "(" + m[1] + ")/(" + m[2] + ")"
            if name == "left":
                left = value
            else:
                right = value

    def relation(value):
        return re.fullmatch("\\s*(.*?)\\s*(\\\\leq|\\\\geq|<=|>=|<|>)\\s*(.*?)\\s*", value)

    lm, rm = (relation(left), relation(right))
    if lm or rm:
        if not (lm and rm):
            return False
        op = lambda x: {"\\leq": "<=", "\\geq": ">="}.get(x, x)
        lo, ro = (op(lm[2]), op(rm[2]))
        reverse = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
        if lo == ro:
            return equivalent_math(lm[1], rm[1]) and equivalent_math(lm[3], rm[3])
        if lo == reverse[ro]:
            return equivalent_math(lm[1], rm[3]) and equivalent_math(lm[3], rm[1])
        return False
    from .scalar import equivalent as scalar_equivalent

    scalar = scalar_equivalent(left, right)
    if scalar is not None:
        return scalar
    if grade_answer(left, right):
        return True
    allowed = {
        "frac",
        "dfrac",
        "tfrac",
        "sqrt",
        "pi",
        "sin",
        "cos",
        "tan",
        "log",
        "ln",
        "exp",
        "e",
        "cdot",
        "times",
    }
    for text in [left, right]:
        if any((word not in allowed and len(word) != 1 for word in re.findall("[A-Za-z]+", text))):
            return False
        if re.search("[,=<>\\[\\]]", text):
            return False
    return bool(are_equal_under_sympy(_normalize(right), _normalize(left)))


def rounded_equal(left, right, question):
    names = {"integer": 0, "whole number": 0, "tenth": 1, "hundredth": 2, "thousandth": 3}
    match = re.search(
        "(?i)nearest\\s+(integer|whole number|tenth|hundredth|thousandth)\\b", question
    )
    digits = names[match.group(1).casefold()] if match else None
    places = re.search("(?i)(\\d|one|two|three|four)\\s+decimal\\s+places?", question)
    if places:
        digits = {"one": 1, "two": 2, "three": 3, "four": 4}.get(
            places.group(1).casefold(), int(places.group(1)) if places.group(1).isdigit() else 0
        )
    if digits is None:
        return False
    from .scalar import parse

    numbers = []
    for value in (left, right):
        try:
            parsed = parse(value)
            if parsed is None:
                return False
            if parsed.free_symbols or parsed.is_real is not True or parsed.is_finite is not True:
                return False
            numbers.append(Decimal(str(parsed.evalf(35))))
        except Exception:
            return False
    quantum = Decimal(1).scaleb(-digits)
    return numbers[0].quantize(quantum, rounding=ROUND_HALF_UP) == numbers[1].quantize(
        quantum, rounding=ROUND_HALF_UP
    )


def final_candidate(text):
    boxed = extract_boxed_content(text)
    box_start = text.rfind("\\boxed{") if boxed != "None" else -1
    outside = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    pattern = re.compile(
        "(?im)^\\s*(?:\\*\\*)?(?:(?:the\\s+)?final\\s+answer\\s*(?:is|:|=)|answer\\s*[:=])\\s*(.+?)\\s*$"
    )
    matches = list(pattern.finditer(outside))
    if matches:
        declaration_start = len(text) - len(outside) + matches[-1].start()
        value = matches[-1].group(1).strip().strip("*").strip().rstrip(".。").strip()
        if value and len(value) <= 256 and (declaration_start > box_start):
            return (value, "last_explicit_final_answer_declaration")
    if boxed != "None":
        return (boxed, "last_complete_boxed")
    return (boxed, "no_supported_final_answer")


def answer_query(question):
    text = str(question)
    starts = list(
        re.finditer(
            "(?i)\\b(?:find|calculate|determine|compute|evaluate|solve\\s+for|what\\s+(?:is|are)|how\\s+(?:many|much|long|large))\\b|(?:求|计算|多少)",
            text,
        )
    )
    if not starts:
        blanks = list(re.finditer("_{2,}|\\(\\s*\\)|（\\s*）", text))
        if blanks:
            before = text[: blanks[-1].start()]
            start = max(
                before.rfind(". "),
                before.rfind("?"),
                before.rfind(";"),
                before.rfind("\n"),
                before.rfind(","),
            )
            return text[max(0, start + 1) :]
        return text.rsplit("?", 1)[0].rsplit(".", 1)[-1] if "?" in text else ""
    return text[starts[-1].start() :].split("?", 1)[0].split("\n", 1)[0].split(". ", 1)[0]


def requested_dimension(question, goal_types=None):
    text = answer_query(question).casefold()
    candidates = []
    for pattern, dimension in [
        ("\\b(?:degrees?|radians?|angle)\\b|\\\\angle|∠|角", ("A", 1)),
        ("\\bvolume\\b", ("L", 3)),
        ("\\barea\\b", ("L", 2)),
        (
            "\\b(?:perimeter|circumference|length|distance|radius|diameter|height|width)\\b",
            ("L", 1),
        ),
    ]:
        match = re.search(pattern, text)
        if match:
            candidates.append((match.start(), dimension))
    if candidates:
        return min(candidates, key=lambda x: x[0])[1]
    return None


def requested_unit(question):
    text = answer_query(question).replace("²", "^2").replace("³", "^3")
    for name, unit in sorted(ALIASES.items(), key=lambda row: -len(row[0])):
        text = re.sub("\\b" + name + "\\b", unit, text, flags=re.I)
    names = "|".join(UNITS)
    values = re.findall(
        "\\bin\\s+(?:(square|cubic)\\s+)?(" + names + ")(?![A-Za-z])\\s*(?:\\^\\s*\\{?([23])\\}?)?",
        text,
        re.I,
    )
    values = [
        (
            unit.casefold(),
            int(exponent) if exponent else 2 if power.casefold() == "square" else 3 if power else 1,
        )
        for power, unit, exponent in values
    ]
    return values[0] if values and len(set(values)) == 1 else None


def visible_options(question):
    marker = re.compile("(?<![A-Za-z0-9])([1-9]|[A-D])[.)、]\\s+")
    matches = list(marker.finditer(question))
    if len(matches) < 2:
        return {}
    for start in range(len(matches) - 1):
        group = matches[start:]
        labels = [m[1] for m in group]
        expected = (
            [str(i + 1) for i in range(len(labels))]
            if labels[0] == "1"
            else [chr(ord("A") + i) for i in range(len(labels))] if labels[0] == "A" else []
        )
        if labels != expected or len(set(labels)) != len(labels):
            continue
        return {
            m[1]: question[m.end() : group[i + 1].start() if i + 1 < len(group) else len(question)]
            .strip()
            .rstrip(";。.")
            for i, m in enumerate(group)
        }
    return {}


def compare(candidate, reference, question, *, reference_unit=None, goal_types=None):
    options = visible_options(question)
    if options:
        c = canonical(candidate)["expression"]
        r = canonical(reference)["expression"]
        if c in options:
            candidate = options[c]
        if r in options:
            reference = options[r]
    variable = target_variable(question)
    target_dimension = requested_dimension(question, goal_types)
    physical = bool(
        reference_unit
        or target_dimension
        or requested_unit(question)
        or {"length", "area", "volume"}.intersection((str(g).casefold() for g in goal_types or []))
    )
    left, right = (
        canonical(candidate, variable, physical_context=physical),
        canonical(reference, variable, physical_context=physical),
    )
    if "=" not in str(candidate) and str(reference).count("=") == 1:
        subject = str(reference).split("=", 1)[0].strip().strip("$")
        if re.fullmatch("[A-Za-zα-ωΑ-Ω](?:[A-Z]|_\\{?\\w+\\}?)?", subject):
            right = canonical(reference, subject, physical_context=physical)
    if "=" in str(candidate) and "=" not in str(reference):
        lhs = str(candidate).split("=", 1)[0].strip().strip("$")
        if not re.fullmatch("[A-Za-zα-ωΑ-Ω](?:[A-Z]|_\\{?\\w+\\}?)?", lhs):
            return (False, "compound_assignment_is_not_a_scalar_answer", left, right)
        if variable is not None and lhs != variable:
            return (False, "assignment_to_different_requested_variable", left, right)
        if variable is None:
            left = canonical(str(candidate).split("=", 1)[1], physical_context=physical)
    lu, ru = (left["unit"], right["unit"])
    percent_unit = str(reference_unit or "").strip().casefold() in ["%", "percent", "percentage"]
    official = (
        canonical("1 " + str(reference_unit), physical_context=True)["unit"]
        if reference_unit and (not percent_unit)
        else None
    )
    if reference_unit and (not percent_unit) and (official is None):
        raise ValueError("Unsupported official reference unit: " + str(reference_unit))
    if (
        official
        and UNITS[official[0]][0] == "L"
        and (official[1] == 1)
        and (target_dimension in [("L", 2), ("L", 3)])
    ):
        official = (official[0], target_dimension[1])
    query = answer_query(question)
    if official is None and target_dimension == ("A", 1):
        if re.search("(?i)\\bradians?\\b", query):
            official = ("rad", 1)
        elif re.search("(?i)\\bdegrees?\\b|°|\\\\circ", query):
            official = ("deg", 1)
    requested = official or requested_unit(question)
    if requested is not None:
        lu, ru = (lu or requested, ru or requested)
    if lu is not None and ru is not None:
        ld, ls = UNITS[lu[0]]
        rd, rs = UNITS[ru[0]]
        if (ld, lu[1]) != (rd, ru[1]):
            return (False, "incompatible_explicit_dimensions", left, right)
        if ld == "A" and lu[0] != ru[0]:
            if lu[0] == "rad":
                left["expression"] = "(" + left["expression"] + ")*180/\\pi"
            else:
                left["expression"] = "(" + left["expression"] + ")*\\pi/180"
        elif ls is not None and ls ** lu[1] != rs ** ru[1]:
            ratio = ls ** lu[1] / rs ** ru[1]
            left["expression"] = (
                "("
                + left["expression"]
                + ")*"
                + str(ratio.numerator)
                + "/"
                + str(ratio.denominator)
            )
    elif lu is not None or ru is not None:
        unit = lu or ru
        dimension = (UNITS[unit[0]][0], unit[1])
        if dimension[0] == "U" and target_dimension and (target_dimension[0] == "L"):
            dimension = ("L", dimension[1])
        if target_dimension is not None and dimension != target_dimension:
            return (False, "unit_conflicts_with_requested_quantity_dimension", left, right)
        left["implicit_reference_unit_convention"] = {
            "specific_reference_unit_unspecified": True,
            "physical_scale_conversion_performed": False,
            "dimension_checked": target_dimension is not None,
        }
    percent_context = percent_unit or bool(
        re.search(
            "(?i)(?:what|find|calculate|determine)\\s+(?:is\\s+the\\s+)?(?:percentage|percent)\\b",
            question,
        )
        or re.search("(?i)\\b(?:as|in)\\s+(?:a\\s+)?percentage\\s*[?.]?\\s*$", question)
    )
    if re.search(
        "(?i)\\bnot\\s+(?:as\\s+)?(?:a\\s+)?percent(?:age)?\\b|\\bas\\s+(?:a\\s+)?fraction\\b",
        question,
    ):
        percent_context = percent_unit
    for side in [left, right]:
        if side["explicit_percent"]:
            side["expression"] = (
                "(" + side["expression"].replace("\\%", "").replace("%", "") + ")/100"
            )
        elif percent_context:
            side["expression"] = "(" + side["expression"] + ")/100"
    correct = equivalent_math(left["expression"], right["expression"])
    reason = "MathRuler_canonical_notation"
    if not correct and rounded_equal(left["expression"], right["expression"], question):
        correct = True
        reason = "explicit_question_rounding"
    return (correct, reason, left, right)


def _score_record(record, case):
    candidate, extraction = final_candidate(record["text"])
    reference = str(case.get("answer", case.get("answer_local_only")))
    original_reference = str(case.get("original_answer", reference))
    correct, reason, left, right = compare(
        candidate,
        reference,
        case["question"],
        reference_unit=case.get("official_reference_unit"),
        goal_types=case.get("official_goal_type"),
    )
    matched_reference = reference
    for alternative in case.get("accepted_answers", []):
        if correct:
            break
        accepted, why, l, r = compare(
            candidate,
            alternative,
            case["question"],
            reference_unit=case.get("official_reference_unit"),
            goal_types=case.get("official_goal_type"),
        )
        if accepted:
            correct, reason, left, right = (True, "verified_alternative_answer", l, r)
            matched_reference = alternative
    grading = dict(
        score=float(correct),
        extracted_answer=candidate,
        reference=reference,
        canonical_prediction=left,
        canonical_reference=right,
        reason=reason,
        extraction=extraction,
        reward_version=VERSION,
    )
    grading["matched_reference"] = matched_reference
    grading["original_official_reference"] = original_reference
    grading["reference_erratum_applied"] = original_reference != reference or bool(
        case.get("reference_erratum")
    )
    grading["public_input_ambiguous"] = bool(case.get("input_ambiguous"))
    return dict(record, grading=grading, reward=float(correct))


def score_record(record, case):
    fields = (
        "case_id",
        "question",
        "answer",
        "answer_local_only",
        "official_reference_unit",
        "official_goal_type",
        "accepted_answers",
        "original_answer",
        "reference_erratum",
        "input_ambiguous",
    )
    response = ENGINE.request(
        dict(
            operation="shared_correctness",
            record={"text": record["text"]},
            case={key: case[key] for key in fields if key in case},
        )
    )
    if response.get("status") != "completed":
        raise ScoringUnresolved("Shared correctness unresolved: " + str(response))
    result = response["result"]
    return dict(record, grading=result["grading"], reward=result["reward"])
