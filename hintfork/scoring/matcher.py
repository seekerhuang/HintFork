import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
F = HERE.parent
FROZEN = HERE / "frozen"
sys.path.insert(0, str(FROZEN))
spec = importlib.util.spec_from_file_location(
    "_hybrid_reviewed_extraction_v4_4", FROZEN / "extraction_v4_4.py"
)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
from .math_backend import MathRulerEngine, _private_mathruler

VERSION = "hybrid_final_answer_MathRuler010_v1"
SCHEMA_VERSION = "hybrid_matcher_v1"
HALLUSION_POLICY = "hallusion_boxed_v1"
_HALLUSION_EXTRACT = _private_mathruler().extract_boxed_content
ENGINE = MathRulerEngine()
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
    "second": "s",
    "seconds": "s",
    "sec": "s",
    "minute": "min",
    "minutes": "min",
    "hour": "h",
    "hours": "h",
    "year": "year",
    "years": "year",
    "unit": "units",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
}
UNITS = {
    "mm": ("L", "1/1000"),
    "cm": ("L", "1/100"),
    "dm": ("L", "1/10"),
    "m": ("L", "1"),
    "km": ("L", "1000"),
    "in": ("L", "127/5000"),
    "ft": ("L", "381/1250"),
    "yd": ("L", "1143/1250"),
    "mg": ("M", "1/1000000"),
    "g": ("M", "1/1000"),
    "kg": ("M", "1"),
    "s": ("T", "1"),
    "min": ("T", "60"),
    "h": ("T", "3600"),
    "year": ("calendar_year", "1"),
    "deg": ("A", "pi/180"),
    "rad": ("A", "1"),
    "units": ("unspecified_unit", "1"),
}
UNIT_NAMES = "|".join(sorted(UNITS, key=len, reverse=True))
UNIT_SUFFIX = re.compile(
    "(?<![A-Za-z\\\\])(" + UNIT_NAMES + ")\\s*(?:\\^\\s*\\{?\\s*([+-]?\\d+)\\s*\\}?)?\\s*$", re.I
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def response_text(record):
    if record is None:
        return None
    for name in ("text", "response_text", "response"):
        value = record.get(name)
        if isinstance(value, str):
            return value
    return None


def public_options(public):
    direct = public.get("choices") or public.get("public_options")
    if isinstance(direct, dict):
        return [(str(k).upper(), str(v)) for k, v in direct.items()]
    if isinstance(direct, list) and direct:
        return [(chr(65 + i), str(value)) for i, value in enumerate(direct)]
    for key in ("option_text", "question", "public_prompt", "query_cot", "query"):
        text = public.get(key) or ""
        headings = list(
            re.finditer("(?i)(?:public\\s+answer\\s+choices|choices|options|选项)\\s*[:：]", text)
        )
        if headings:
            text = text[headings[-1].end() :]
        elif key != "option_text":
            continue
        markers = list(
            re.finditer("(?<![A-Za-z0-9\\\\])(?:\\(([A-H])\\)|([A-H])\\s*[.．：:、)])\\s*", text)
        )
        labels = [m.group(1) or m.group(2) for m in markers]
        if len(labels) < 2 or labels != sorted(set(labels)):
            continue
        options = [
            (
                labels[i],
                text[m.end() : markers[i + 1].start() if i + 1 < len(markers) else len(text)]
                .strip()
                .strip(";；")
                .strip(),
            )
            for i, m in enumerate(markers)
        ]
        if all((value for _, value in options)):
            return options
    return frozen.public_options(public)


def context(public):
    task = {key: public.get(key) for key in ("question_type", "answer_type", "unit", "precision")}
    task["image_sha256s"] = [
        image.get("sha256") or image.get("pixel_sha256") for image in public.get("images", [])
    ]
    return dict(
        question=public.get("question") or public.get("public_prompt") or "",
        options=[dict(label=k, text=v) for k, v in public_options(public)],
        public_task=task,
    )


def _public_for_extraction(public):
    adapted = dict(public)
    options = public_options(public)
    adapted["choices"] = []
    if options:
        adapted["option_text"] = "\n".join((f"{letter}: {value}" for letter, value in options))
    is_mcq = bool(options) or str(public.get("question_type", "")).replace("_", "-").lower() in (
        "multi-choice",
        "multiple-choice",
        "mcq",
    )
    is_mcq |= bool(
        re.search("(?i)(?:correct|final)\\s+option\\s+letter", adapted.get("question", ""))
    )
    if is_mcq:
        adapted["question_type"] = "multi-choice"
    return adapted


def _target(question):
    variable = re.search(
        "(?i)\\b(?:find|solve\\s+for|value\\s+of)\\s+(?:the\\s+value\\s+of\\s+)?\\$?([a-z])(?:\\$)?\\b",
        question,
    )
    if variable:
        return ("variable", variable.group(1))
    wanted = re.search(
        "(?i)\\b(?:find|give|calculate|determine|what\\s+is)\\b.{0,45}?\\b(area|volume|perimeter|circumference|length|distance|radius|diameter)\\b",
        question,
    )
    return ("quantity", wanted.group(1).lower()) if wanted else None


def _clean(value):
    value = frozen.surface(value).strip().strip("*").strip()
    for a, b in (("\\(", "\\)"), ("\\[", "\\]")):
        if value.startswith(a) and value.endswith(b):
            value = value[len(a) : -len(b)].strip()
    return value


def _candidate_span(text, value, candidate):
    start, end = (candidate["start"], candidate["end"]) if candidate else (0, len(text))
    position = text.rfind(value, start, end) if value else -1
    return [position, position + len(value)] if position >= 0 else [start, end]


def extract_final(record, public, resolved_extraction=None):
    text = response_text(record)
    public_context = context(public)
    key = digest(
        dict(
            version=VERSION,
            stage="extraction",
            public=public_context,
            response=text,
            judge_model="gpt-6-luna",
            effort="high",
            rubric="gold-blind final answer extraction",
        )
    )
    base = dict(
        cache_key=key,
        extraction_uses_gold=False,
        hidden_options_accessed=False,
        public_options=public_context["options"],
        response_sha256=digest(text),
        answer_text=None,
        normalized_answer=None,
        span=None,
        status="pending_io",
    )
    if text is None:
        return dict(base, reason="missing_durable_response")
    if resolved_extraction is not None:
        resolved = dict(resolved_extraction)
        assert type(resolved["has_final_answer"]) is bool
        if not resolved["has_final_answer"]:
            assert resolved.get("answer_text", "") == ""
            return dict(
                base,
                status="confirmed_no_final_answer",
                reason="Luna_confirmed_no_final_answer",
                resolved_extraction=resolved,
            )
        answer = resolved["answer_text"]
        assert isinstance(answer, str) and answer
        span = resolved.get("span")
        if span is None and "start" in resolved and ("end" in resolved):
            span = [resolved["start"], resolved["end"]]
        if span is None:
            start = text.rfind(answer)
            span = [start, start + len(answer)]
        assert len(span) == 2 and all((type(i) is int for i in span))
        assert 0 <= span[0] < span[1] <= len(text) and text[span[0] : span[1]] == answer
        return dict(
            base,
            answer_text=answer,
            normalized_answer=_clean(answer),
            span=span,
            status="extracted",
            reason="Luna_verbatim_extraction",
            resolved_extraction=resolved,
        )
    adapted = _public_for_extraction(public)
    decision = frozen.extract(
        text, adapted, stopped_with_EOS=record.get("stopped_with_EOS"), tokens=record.get("tokens")
    )
    value, selected = (decision["answer"], decision["selected_candidate"])
    reason = decision["mode"]
    if selected and _option_set(selected["value"]):
        value = selected["value"]
        reason = "whole_explicit_option_set"
    target = _target(public_context["question"])
    selected_is_explicit_final = bool(
        selected
        and any(
            (
                candidate.get("tier", 0) >= 3
                and candidate["start"] <= selected["start"]
                and (candidate["end"] >= selected["end"])
                for candidate in decision["candidates"]
            )
        )
    )
    if (
        target
        and target[0] == "quantity"
        and selected
        and (selected["kind"] == "balanced_boxed")
        and (not selected_is_explicit_final)
    ):
        candidates = []
        for candidate in decision["candidates"]:
            before = text[max(0, candidate["start"] - 90) : candidate["start"]]
            subjects = re.findall(
                "(?i)\\b(area|volume|perimeter|circumference|length|distance|radius|diameter)\\b",
                before,
            )
            if subjects and subjects[-1].lower() == target[1]:
                candidates.append(candidate)
        if candidates:
            selected = max(candidates, key=lambda x: x["start"])
            value, reason = (selected["value"], "public_requested_quantity_binding")
    binary = str(public.get("answer_type", "")).lower() in ("yes_no", "boolean", "bool")
    binary |= bool(
        re.search(
            "(?i)\\byes\\s+or\\s+no\\b|boxed\\{yes\\}.*boxed\\{no\\}", public_context["question"]
        )
    )
    if binary:
        visible = frozen.strict.visible_text(text)
        revisions = list(
            re.finditer(
                "(?i)\\b(?:correction|final\\s+answer|answer|therefore|thus)\\s*(?:is|:|=|,)?\\s*(yes|no|true|false)\\b",
                visible,
            )
        )
        if revisions and (selected is None or revisions[-1].start() > selected["start"]):
            chosen = revisions[-1]
            value, selected, reason = (
                text[chosen.start(1) : chosen.end(1)],
                dict(start=chosen.start(1), end=chosen.end(1)),
                "last_explicit_binary_declaration",
            )
    if value is None:
        return dict(base, status="uncertain", reason=reason, diagnostic=decision)
    value = _clean(value)
    natural = re.fullmatch(
        "(?i)(?:the\\s+)?(?:required\\s+|final\\s+)?(length|area|volume|perimeter|number|value|answer|result)\\s+(?:is|equals)\\s+(.+)",
        value,
    )
    if natural and (
        natural.group(1).lower() in ("value", "answer", "result")
        or natural.group(1).lower() in public_context["question"].lower()
    ):
        value = _clean(natural.group(2))
        reason = "explicit_natural_final_quantity"
    if target and target[0] == "variable":
        original_value = _clean(selected["value"]) if selected and selected.get("value") else value
        assignment = re.match("^" + re.escape(target[1]) + "\\s*=\\s*([^;\\n]+)", original_value)
        if assignment:
            value = re.split(
                "(?<!\\d)\\.\\s+(?=[A-Z])|\\.\\s+(?=Also\\b)", assignment.group(1), maxsplit=1
            )[0].strip()
            reason = "public_requested_variable_binding"
    span = _candidate_span(text, value, selected)
    if not value or len(value) > 1024:
        return dict(base, status="uncertain", reason="empty_or_oversize_final", diagnostic=decision)
    return dict(
        base,
        status="extracted",
        reason=reason,
        answer_text=value,
        normalized_answer=value,
        span=span,
        source_span_text=text[span[0] : span[1]],
        source_candidate=selected,
        diagnostic=decision,
    )


def _unit_words(text):
    text = _clean(text).replace("\\left", "").replace("\\right", "")
    text = re.sub(
        "\\\\(?:text|mathrm|mbox)\\s*\\{([^{}]*)\\}", lambda m: " " + m.group(1) + " ", text
    )
    for name, unit in sorted(ALIASES.items(), key=lambda item: -len(item[0])):
        text = re.sub("(?<![A-Za-z])" + re.escape(name) + "(?![A-Za-z])", unit, text, flags=re.I)
    text = re.sub("\\^\\s*(?:\\{\\s*\\\\circ\\s*\\}|\\\\circ)", " deg ", text).replace("°", " deg ")
    text = re.sub(
        "\\b(square|cubic)\\s+(" + UNIT_NAMES + ")\\b",
        lambda m: m.group(2) + ("^2" if m.group(1).lower() == "square" else "^3"),
        text,
        flags=re.I,
    )
    text = re.sub("\\bin\\.(?=\\s|\\^|$)", "in", text)
    return text.strip()


def quantity(value):
    text = _unit_words(value)
    match = UNIT_SUFFIX.search(text)
    unit = None
    if match and text[: match.start()].strip():
        unit = (match.group(1).lower(), int(match.group(2) or 1))
        text = text[: match.start()].strip()
    percent = bool(re.search("(?:\\\\%|%)\\s*$", text))
    if percent:
        text = re.sub("(?:\\\\%|%)\\s*$", "", text).strip()
    compound = bool(re.search("(?<![A-Za-z\\\\])(?:" + UNIT_NAMES + ")(?![A-Za-z])", text))
    return dict(expression=text, unit=unit, percent=percent, compound=compound)


def _requested_unit(public):
    explicit = public.get("unit")
    if explicit and str(explicit).strip().lower() not in ("none", "%", "percent", "percentage"):
        return quantity("1 " + str(explicit))["unit"]
    text = _unit_words(public.get("question") or public.get("public_prompt") or "")
    found = re.findall(
        "\\bin\\s+(" + UNIT_NAMES + ")(?![A-Za-z])\\s*(?:\\^\\s*\\{?([+-]?\\d+)\\}?)?", text, re.I
    )
    values = {(name.lower(), int(power or 1)) for name, power in found}
    return next(iter(values)) if len(values) == 1 else None


def _precision(public):
    explicit = public.get("precision")
    if explicit is not None:
        try:
            number = float(explicit)
            if number.is_integer() and 0 <= number <= 8:
                return int(number)
        except (TypeError, ValueError):
            pass
    question = public.get("question", "")
    matches = re.findall("(?i)(\\d+|one|two|three|four|zero)\\s+decimal\\s+places?", question)
    if matches:
        names = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4}
        return names.get(matches[-1].lower(), int(matches[-1]) if matches[-1].isdigit() else None)
    for name, digits in [("tenth", 1), ("hundredth", 2), ("thousandth", 3)]:
        if re.search("(?i)nearest\\s+" + name, question):
            return digits
    return None


def _split_top(value):
    depth, start, out = (0, 0, [])
    for i, char in enumerate(value):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char in ",;" and depth == 0:
            out.append(value[start:i].strip())
            start = i + 1
    return out + [value[start:].strip()]


def _shape(value, question):
    value = _clean(value).replace("\\{", "{").replace("\\}", "}")
    if len(value) > 1 and value[0] in "([{" and (value[-1] in ")]}"):
        parts = _split_top(value[1:-1])
        if value[0] == "{" and value[-1] == "}":
            return ("set", parts)
        if len(parts) > 1:
            if re.search("(?i)interval|\\binf\\b|\\\\infty|∞", question + " " + value):
                return ("interval:" + value[0] + value[-1], parts)
            if re.search("(?i)multiplicity|multiset", question):
                return ("multiset", parts)
            return ("ordered", parts)
    dimensions = re.search("(?i)dimensions?|length\\s+and\\s+width", question)
    if dimensions:
        parts = re.split("\\\\times|×|\\s+by\\s+", value)
        if len(parts) > 1:
            return ("dimensions", parts)
    return ("scalar", [value])


def compare_values(prediction, reference, public, *, assumed_unit=None):
    question = public.get("question") or public.get("public_prompt") or ""
    prediction, reference = (_clean(prediction), _clean(reference))
    pshape, pparts = _shape(prediction, question)
    rshape, rparts = _shape(reference, question)
    if pshape != rshape:
        return dict(
            equal=(
                False if pshape.startswith("interval:") and rshape.startswith("interval:") else None
            ),
            unequal_proven=pshape.startswith("interval:") and rshape.startswith("interval:"),
            reason="different_answer_structures",
            prediction_shape=pshape,
            reference_shape=rshape,
        )
    if pshape != "scalar":
        if pshape == "set":
            pparts, rparts = (list(dict.fromkeys(pparts)), list(dict.fromkeys(rparts)))
        if len(pparts) != len(rparts):
            return dict(equal=False, unequal_proven=True, reason="different_component_counts")
        if pshape in ("set", "multiset", "dimensions"):
            remaining = list(rparts)
            checks = []
            for part in pparts:
                matches = [
                    compare_values(part, other, public, assumed_unit=assumed_unit)
                    for other in remaining
                ]
                definite = next(
                    (i for i, item in enumerate(matches) if item["equal"] is True), None
                )
                checks.append(matches)
                if definite is None:
                    uncertain = any((item["equal"] is None for item in matches))
                    return dict(
                        equal=None if uncertain else False,
                        unequal_proven=not uncertain,
                        reason=(
                            "unordered_components_uncertain"
                            if uncertain
                            else "different_unordered_components"
                        ),
                        components=checks,
                    )
                remaining.pop(definite)
            return dict(
                equal=True,
                unequal_proven=False,
                reason="typed_unordered_components",
                components=checks,
            )
        checks = [
            compare_values(a, b, public, assumed_unit=assumed_unit) for a, b in zip(pparts, rparts)
        ]
        different = any((item["unequal_proven"] for item in checks))
        return dict(
            equal=(
                False
                if different
                else True if all((item["equal"] is True for item in checks)) else None
            ),
            unequal_proven=different,
            reason="typed_ordered_components",
            components=checks,
        )
    if prediction == reference:
        if re.search("[A-Za-z]{3,}", prediction) and (not re.search("\\\\|\\d", prediction)):
            return dict(
                equal=True,
                unequal_proven=False,
                reason="literal_text_identity",
                raw_mathruler=dict(status="not_applicable_text"),
            )
    if "=" in prediction or "=" in reference or re.search("[<>≤≥]", prediction + reference):
        return dict(
            equal=None,
            unequal_proven=False,
            reason="equation_or_relation_requires_semantic_comparison",
        )
    left, right = (quantity(prediction), quantity(reference))
    if (
        left["compound"]
        or right["compound"]
        or (not left["expression"])
        or (not right["expression"])
    ):
        return dict(equal=None, unequal_proven=False, reason="compound_or_unsupported_units")
    lu, ru = (left["unit"], right["unit"])
    requested = _requested_unit(public) or assumed_unit
    if requested:
        lu, ru = (lu or requested, ru or requested)
    if (
        (lu is None) != (ru is None)
        and re.search("(?i)\\\\angle|∠|\\bangle\\b", question)
        and (not re.search("(?i)radians?", question))
    ):
        known = lu or ru
        if known == ("deg", 1):
            lu, ru = (lu or known, ru or known)
    if (lu is None) != (ru is None):
        return dict(
            equal=None,
            unequal_proven=False,
            reason="reference_unit_unspecified",
            prediction_quantity=left,
            reference_quantity=right,
        )
    dimension_error = False
    if lu and ru:
        dimension_error = (UNITS[lu[0]][0], lu[1]) != (UNITS[ru[0]][0], ru[1])
    if left["percent"] and ru or (right["percent"] and lu):
        dimension_error = True
    a, b = (left["expression"], right["expression"])
    percent_context = str(public.get("unit") or "").lower() in ("%", "percent", "percentage")
    percent_context |= bool(
        re.search(
            "(?i)(?:what|find|calculate|determine|express)\\b.{0,25}\\bpercent(?:age)?\\b", question
        )
    )
    if re.search("(?i)not\\s+(?:a\\s+)?percent|as\\s+(?:a\\s+)?fraction", question):
        percent_context = str(public.get("unit") or "").lower() in ("%", "percent", "percentage")
    if left["percent"] or percent_context:
        a = "(" + a + ")/100"
    if right["percent"] or percent_context:
        b = "(" + b + ")/100"
    if lu and ru and (not dimension_error) and (lu != ru):
        a = (
            "("
            + a
            + ")*(("
            + UNITS[lu[0]][1]
            + ")^"
            + str(lu[1])
            + ")/(("
            + UNITS[ru[0]][1]
            + ")^"
            + str(ru[1])
            + ")"
        )
    check = ENGINE.compare(
        a,
        b,
        raw_left=prediction,
        raw_right=reference,
        precision=_precision(public),
        exact_required=bool(re.search("(?i)\\bexact\\b|\\bcount\\b|how\\s+many", question)),
    )
    if dimension_error:
        return dict(
            equal=False,
            unequal_proven=True,
            reason="incompatible_dimensions",
            prediction_quantity=left,
            reference_quantity=right,
            mathruler=check,
        )
    if (
        check.get("equal") is not True
        and lu is None
        and (ru is None)
        and (requested is None)
        and re.search("(?i)\\bangle\\b|∠|\\\\angle", question)
        and re.search("\\\\pi|\\bpi\\b", a + b)
    ):
        return dict(
            equal=None, unequal_proven=False, reason="bare_angle_unit_uncertain", mathruler=check
        )
    return dict(
        equal=(
            True if check.get("equal") is True else False if check.get("unequal_proven") else None
        ),
        unequal_proven=bool(check.get("unequal_proven")),
        reason=check["status"],
        prediction_quantity=left,
        reference_quantity=right,
        mathruler=check,
    )


def _representation_task(public):
    return bool(
        re.search(
            "(?i)which\\b.{0,90}\\b(?:representation|decimal|fraction)|written\\s+as|represent.*(?:decimal|fraction)|notation",
            public.get("question", ""),
        )
    )


def _option_set(value):
    value = _clean(value).strip("()[]{} ")
    if re.fullmatch("(?i)[A-H](?:\\s*(?:,|;|\\band\\b|\\n)\\s*[A-H])+", value):
        return sorted(set(re.findall("\\b[A-H]\\b", value.upper())))
    return None


def _letter(value, valid):
    pattern = "(?i)^\\s*(?:(?:option|choice)\\s*)?(?:\\(([A-H])\\)|\\[([A-H])\\]|([A-H]))(?=$|[\\s.。:：])"
    match = re.match(pattern, value)
    if not match:
        return (None, None)
    letter = next((item.upper() for item in match.groups() if item))
    if letter not in valid:
        return (None, None)
    tail = value[match.end() :].strip().strip(".。").strip()
    if re.match("(?i)^(or|and|is\\s+not|is\\s+wrong)\\b", tail):
        return (None, None)
    return (letter, tail)


def _mapping(value, options, public):
    if _representation_task(public):
        return dict(
            option=None, matches=[], reason="representation_itself_requested", comparisons=[]
        )
    profiles = [quantity(option)["unit"] for _, option in options]
    assumed = profiles[0] if profiles and profiles[0] and (len(set(profiles)) == 1) else None
    comparisons = [
        (letter, compare_values(value, option, public, assumed_unit=assumed))
        for letter, option in options
    ]
    matches = [letter for letter, checked in comparisons if checked["equal"] is True]
    return dict(
        option=matches[0] if len(matches) == 1 else None,
        matches=matches,
        all_unequal=bool(comparisons)
        and all((check["unequal_proven"] for _, check in comparisons)),
        reason=(
            "unique_public_option"
            if len(matches) == 1
            else "ambiguous_public_options" if matches else "no_confirmed_public_option"
        ),
        comparisons=[dict(label=letter, comparison=checked) for letter, checked in comparisons],
    )


def _pending(record, public, label, extraction, stage, reason):
    request = context(public)
    if stage == "extraction":
        request["model_response"] = response_text(record)
        response_schema = dict(
            answer_text="string: verbatim response quote",
            has_final_answer="boolean",
            reason="string",
        )
    else:
        request.update(answer_text=extraction["answer_text"], reference_answer=label["answer"])
        response_schema = dict(verdict=["correct", "incorrect", "unresolved"], reason="string")
    key = (
        extraction["cache_key"]
        if stage == "extraction"
        else digest(
            dict(
                version=VERSION,
                stage=stage,
                request=request,
                rubric="Final answer only; permissive formatting; typed units/precision; no intermediate rescue",
                judge_model="gpt-6-luna",
                effort="high",
            )
        )
    )
    return dict(
        schema_version=SCHEMA_VERSION,
        case_id=public["case_id"],
        benchmark=public.get("benchmark"),
        stage=stage,
        cache_key=key,
        reason=reason,
        request=request,
        response_schema=response_schema,
    )


def match(record, public, label, resolved_extraction=None):
    assert public["case_id"] == label["case_id"]
    if record is not None:
        assert record["case_id"] == public["case_id"]
    if public.get("benchmark") == "hallubench":
        text = response_text(record)
        if text is not None:
            answer = _HALLUSION_EXTRACT(text.replace("\\boxed{}", ""))
            answer = answer.strip().lower()
            wrapped = re.fullmatch("\\\\text\\s*\\{\\s*(yes|no)\\s*\\}", answer)
            if wrapped:
                answer = wrapped.group(1)
            equal = answer == label["answer"]
            return dict(
                schema_version=SCHEMA_VERSION,
                matcher_version=HALLUSION_POLICY,
                case_id=public["case_id"],
                benchmark="hallubench",
                score=float(equal),
                verdict="correct" if equal else "incorrect",
                route="Hallusion_final_answer",
                reason="Final boxed answer comparison",
                extraction=dict(
                    answer_text=answer, extraction_uses_gold=False, response_sha256=digest(text)
                ),
                pending_api=None,
                scoring_policy=HALLUSION_POLICY,
            )
    extraction = extract_final(record, public, resolved_extraction)
    result = dict(
        schema_version=SCHEMA_VERSION,
        matcher_version=VERSION,
        case_id=public["case_id"],
        benchmark=public.get("benchmark"),
        verdict="unresolved",
        score=None,
        route="pending_io",
        reason=extraction["reason"],
        extraction=extraction,
        pending_api=None,
    )

    def finish(equal, route, reason, **evidence):
        return dict(
            result,
            score=float(equal),
            verdict="correct" if equal else "incorrect",
            route=route,
            reason=reason,
            **evidence,
        )

    def pending(stage, reason, **evidence):
        if stage == "extraction" and resolved_extraction is not None:
            stage = "equivalence"
            reason = "Luna_frozen_answer_" + reason
        return dict(
            result,
            route="pending_luna_" + stage,
            reason=reason,
            pending_api=_pending(record, public, label, extraction, stage, reason),
            **evidence,
        )

    if extraction["status"] == "pending_io":
        return result
    if extraction["status"] == "confirmed_no_final_answer":
        return finish(False, "Luna_extraction_confirmed", extraction["reason"])
    if extraction["status"] != "extracted":
        return pending("extraction", extraction["reason"])
    value, gold = (extraction["normalized_answer"], label["answer"])
    options = public_options(public)
    by_letter = dict(options)
    binary = {"yes": "yes", "no": "no", "true": "yes", "false": "no"}
    pred_binary, gold_binary = (binary.get(value.lower()), binary.get(str(gold).strip().lower()))
    if pred_binary and gold_binary:
        return finish(pred_binary == gold_binary, "local_binary", "explicit_final_binary")
    members = _option_set(value)
    if members:
        expected = sorted(gold) if isinstance(gold, list) else _option_set(str(gold))
        if expected:
            return finish(members == expected, "local_option_set", "complete_explicit_option_set")
        return pending("extraction", "multiple_choices_for_single_answer")
    is_mcq = bool(options) or frozen.public_mcq(_public_for_extraction(public))
    letter, tail = (
        _letter(value, "".join(by_letter) if options else "ABCDEFGH") if is_mcq else (None, None)
    )
    if letter:
        if tail and (not re.match("(?i)^(because|since|as\\b|which\\b|corresponding\\b)", tail)):
            redundant = tail.strip("()[] :：")
            checked = compare_values(redundant, by_letter[letter], public) if options else None
            if checked is None or checked["equal"] is not True:
                return pending(
                    "extraction",
                    "letter_and_asserted_value_conflict_or_uncertain",
                    redundant_value_check=checked,
                )
        reference_letter, reference_tail = _letter(
            str(gold), "".join(by_letter) if options else "ABCDEFGH"
        )
        if not reference_letter and options:
            mapped_ref = _mapping(str(gold), options, public)
            reference_letter = mapped_ref["option"]
        if reference_letter:
            return finish(
                letter == reference_letter, "local_option", "explicit_unambiguous_final_letter"
            )
        return pending("equivalence", "reference_is_not_a_publicly_identified_option")
    if options:
        mapping = _mapping(value, options, public)
        if mapping["option"]:
            ref_letter, _ = _letter(str(gold), "".join(by_letter))
            if ref_letter:
                return finish(
                    mapping["option"] == ref_letter,
                    "MathRuler_public_option",
                    "unique_public_option_value",
                    option_mapping=mapping,
                )
        if mapping.get("all_unequal"):
            return finish(
                False,
                "MathRuler_public_option",
                "different_from_all_public_options",
                option_mapping=mapping,
            )
        return pending("equivalence", mapping["reason"], option_mapping=mapping)
    if is_mcq and _letter(str(gold), "ABCDEFGH")[0]:
        return pending("equivalence", "hidden_option_values_unavailable")
    comparison = compare_values(value, str(gold), public)
    if comparison["equal"] is not None:
        return finish(
            comparison["equal"], "MathRuler_typed", comparison["reason"], comparison=comparison
        )
    return pending("equivalence", comparison["reason"], comparison=comparison)


def close():
    ENGINE.close()


def apply_equivalence(result, decision, *, cache_key, provenance=None):
    pending = result.get("pending_api")
    assert pending and pending["stage"] == "equivalence" and (pending["cache_key"] == cache_key)
    assert decision["verdict"] in ("correct", "incorrect", "unresolved") and isinstance(
        decision.get("reason"), str
    )
    verdict = decision["verdict"]
    return dict(
        result,
        verdict=verdict,
        score=1.0 if verdict == "correct" else 0.0 if verdict == "incorrect" else None,
        route="Luna_equivalence",
        reason=decision["reason"],
        pending_api=None,
        api_resolution=dict(
            stage="equivalence", cache_key=cache_key, decision=decision, provenance=provenance
        ),
    )
