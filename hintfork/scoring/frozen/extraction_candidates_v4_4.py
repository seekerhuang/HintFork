from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from option_mapping_v4_4 import (
    old,
    public_options,
    surface,
    quantity,
    structure,
    requested_option_unit,
    math_equal,
    unique_option,
    mathver,
)

CUE = re.compile(
    "(?i)\\b(?:(?:the\\s+)?(?:(final|correct)\\s+)?(?P<cue>answer|option|choice))\\s*(?:[:：]|\\bis\\b|\\bshould\\s+be\\b|\\s+(?=[A-H](?:[.。\\s]|$)|\\([A-H]\\)|\\\\boxed))\\s*[:：]?\\s*"
)
REVISION = re.compile(
    "(?i)\\b(?:correction|corrected|retract(?:ed)?|withdraw(?:n)?|discard(?:ed)?|revis(?:e|ed|ion)|re-evaluate|reevaluate|reconsider|actually|instead|rather)\\b|\\b(?:I|we)\\s+(?:was|were)\\s+(?:wrong|mistaken)\\b|\\b(?:that|this|previous\\s+answer)\\s+(?:is|was)\\s+(?:wrong|incorrect)\\b"
)
UNCERTAIN = re.compile(
    "(?i)\\b(?:cannot\\s+determine|can't\\s+determine|unable\\s+to\\s+determine|undetermined|insufficient\\s+information|not\\s+enough\\s+information|no\\s+unique\\s+answer|I\\s+(?:do\\s+not|don't)\\s+know)\\b"
)
PROVISIONAL = re.compile(
    "(?i)\\b(?:initially|at\\s+first|tentatively|hypothetically|for\\s+example|suppose|assume)\\b"
)


def public_mcq(public):
    if public_options(public):
        return True
    if public.get("benchmark") in ["geometry3k_test", "wemath_testmini"]:
        return True
    kind = str(public.get("question_type", "")).replace("_", "-").casefold()
    return kind in ["multi-choice", "multiple-choice", "mcq"]


def _blank(text):
    return "".join(("\n" if c == "\n" else " " for c in text))


def visible_text(text):
    text = str(text)
    text = re.sub("```[\\s\\S]*?(?:```|$)", lambda m: _blank(m.group()), text)
    text = re.sub("(?m)^\\s*>[^\\n]*", lambda m: _blank(m.group()), text)
    quotes = re.compile(
        '"[^"\\n]*"|“[^”\\n]*”|‘[^’\\n]*’|(?<![A-Za-z])\\x27[^\\x27\\n]*\\x27(?![A-Za-z])'
    )
    chars = list(text)
    for match in quotes.finditer(text):
        prefix = text[max(0, match.start() - 100) : match.start()]
        if re.search("(?i)(?:answer\\s*[:：]|answer\\s+(?:is|should\\s+be))\\s*$", prefix):
            continue
        chars[match.start() : match.end()] = list(_blank(match.group()))
    return "".join(chars)


def balanced_brace(text, start):
    assert text[start] == "{"
    depth = 1
    for end in range(start + 1, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        if depth == 0:
            return end
    return None


def _clean_value(value):
    value = value.strip().strip("*").strip()
    if len(value) >= 2 and (value[0], value[-1]) in [
        ('"', '"'),
        ("'", "'"),
        ("“", "”"),
        ("‘", "’"),
    ]:
        value = value[1:-1].strip()
    value = re.sub("^\\\\(?:boxed|fbox)\\s*\\{([\\s\\S]*)\\}$", "\\1", value)
    explicit = re.fullmatch("(?i)(?:option|choice)\\s*\\(([A-H])\\)\\s*[.。]?", value)
    if explicit:
        value = explicit.group(1).upper()
    return value.strip()


def value_is_ambiguous_or_negated(value, public):
    value = _clean_value(value)
    if not public_mcq(public):
        return False
    if any(
        (surface(value).casefold() == surface(raw).casefold() for _, raw in public_options(public))
    ):
        return False
    if re.match("(?i)^(?:not\\b|neither\\b)", value):
        return True
    match = re.match(
        "(?i)^(?:(?:option|choice)\\b\\s*)?(?:\\(([A-H])\\)|\\[([A-H])\\]|([A-H]))(?=$|[\\s.。:：/|,;])",
        value,
    )
    if not match:
        return False
    tail = value[match.end() :]
    tail = re.sub("^\\s*[.。:：]?\\s*", "", tail)
    if re.match("(?i)\\s*(?:or\\b|and\\b|[/|,;]\\s*[\\(\\[]?[A-H]\\b)", tail):
        return True
    return bool(
        re.search("(?i)^\\s*(?:is|was)\\s+(?:not\\s+(?:correct|right)|wrong|incorrect)\\b", tail)
    )


def representable_MC_answer(value, public):
    if not public_mcq(public):
        return True
    options = public_options(public)
    if options and unique_option(value, public)["option"] is not None:
        return True
    if old.choice_letter(value, letters="ABCDEFGH") is not None:
        return True
    if not options:
        return False
    _, parts = structure(value, public.get("question", ""))
    for part in parts:
        q = quantity(part)
        if q["unsupported_compound_units"]:
            return False
        if q["unit"] is not None and requested_option_unit(public.get("question", "")) is None:
            option_parts = [
                p for _, option in options for p in structure(option, public.get("question", ""))[1]
            ]
            if all((quantity(p)["unit"] is None for p in option_parts)):
                return False
        expression = mathver.expression(q["expression"])
        if expression is None or getattr(expression, "is_number", None) is not True:
            return False
    return bool(parts)


def _take_value(text, start, end, public):
    value = text[start:end].strip()
    offset = start + len(text[start:end]) - len(text[start:end].lstrip())
    wrapped_box = re.match("^(?:\\\\\\(|\\\\\\[|\\$\\$?)\\s*(?=\\\\(?:boxed|fbox)\\s*\\{)", value)
    if wrapped_box:
        offset += wrapped_box.end()
        value = value[wrapped_box.end() :]
    box = re.match("\\\\(?:boxed|fbox)\\s*\\{", value)
    if box:
        close = balanced_brace(value, box.end() - 1)
        if close is not None:
            return (value[box.end() : close].strip(), offset + close + 1, False)
        return (value, offset + len(value), True)
    value = value.split("\n", 1)[0].strip()
    if public_mcq(public):
        label = re.match(
            '(?i)^\\s*["\\x27“‘]?\\s*(?:(?:option|choice)\\b\\s*)?(?:\\(([A-H])\\)|\\[([A-H])\\]|([A-H]))(?=$|[\\s.。:：/|,;])',
            value,
        )
        if label:
            tail = value[label.end() :]
            ambiguous = bool(re.match("(?i)\\s*(?:or\\b|and\\b|[/|,;]\\s*[A-H]\\b)", tail))
            if ambiguous:
                literal = unique_option(_clean_value(value), public)
                exact = any(
                    (
                        surface(value).casefold() == surface(raw).casefold()
                        for _, raw in public_options(public)
                    )
                )
                if exact and literal["option"] is not None:
                    return (value, offset + len(value), False)
                return (value, offset + len(value), True)
            letter = next((v for v in label.groups() if v is not None)).upper()
            if re.match(
                "(?i)^\\s+(?:is|was)\\s+(?:a|the)\\s+(?:variable|point|vector|matrix)\\b", tail
            ):
                return (value, offset + len(value), True)
            if value_is_ambiguous_or_negated(value, public):
                return (value, offset + len(value), True)
            wrapped = bool(label.group(1) or label.group(2))
            standalone = not tail.strip() or bool(re.match("^\\s*[.。:：][\\s\\S]*$", tail))
            explained = bool(
                re.match("(?i)^\\s+(?:because|since|as\\b|which\\b|corresponding\\b)", tail)
            )
            if wrapped or standalone or explained:
                return (letter, offset + label.end(), False)
    sentence = re.search("(?<!\\d)[.!?](?:\\s+|$)", value)
    if sentence:
        value = value[: sentence.start() + 1]
    return (_clean_value(value), offset + len(value), False)


def equivalent(a, b, public):
    if surface(a).casefold() == surface(b).casefold():
        return True
    options = public_options(public)
    if options:
        left, right = (unique_option(a, public), unique_option(b, public))
        if left["option"] is not None and right["option"] is not None:
            return left["option"] == right["option"]
    if public_mcq(public) and (old.choice_letter(a) or old.choice_letter(b)):
        return False
    left_shape, left = structure(a, public.get("question", ""))
    right_shape, right = structure(b, public.get("question", ""))
    if left_shape != right_shape or len(left) != len(right):
        return False
    requested = requested_option_unit(public.get("question", ""))
    for x, y in zip(left, right):
        x, y = (quantity(x), quantity(y))
        if x["unsupported_compound_units"] or y["unsupported_compound_units"]:
            return False
        u, v = (x["unit"], y["unit"])
        if requested:
            if u is None and (not x["explicit_dimensionless"]):
                u = requested
            if v is None and (not y["explicit_dimensionless"]):
                v = requested
        if (u is None) != (v is None):
            return False
        if u is not None and u[:2] != v[:2]:
            return False
        if not math_equal(x["expression"], y["expression"], u[2] if u else "1", v[2] if v else "1"):
            return False
    return True


def extract(text, public, *, stopped_with_EOS=None, tokens=None):
    text = str(text)
    visible = visible_text(text)
    candidates = []
    suppressed = []

    def add(start, end, value, kind, tier, ambiguous=False):
        context = visible[max(0, start - 100) : start].split("\n")[-1]
        context = re.split("(?i)[;；]|\\b(?:but|however|correction|actually|instead)\\b", context)[
            -1
        ]
        provisional = bool(PROVISIONAL.search(context))
        candidate = dict(
            start=start,
            end=end,
            value=_clean_value(value),
            kind=kind,
            tier=tier,
            ambiguous_value=ambiguous or value_is_ambiguous_or_negated(value, public),
            retired=False,
        )
        if not candidate["value"] and kind != "explicit_final_answer_tag":
            candidate["suppression"] = "empty_answer_heading_not_an_answer"
            suppressed.append(candidate)
        elif provisional:
            candidate["suppression"] = "provisional_or_hypothetical_context"
            suppressed.append(candidate)
        else:
            candidates.append(candidate)

    for match in re.finditer(
        "(?i)<final(?:\\s+|_)answer>\\s*([\\s\\S]*?)\\s*</final(?:\\s+|_)answer>", visible
    ):
        add(match.start(), match.end(), match.group(1), "explicit_final_answer_tag", 3)
    for match in re.finditer("(?i)<answer>\\s*([\\s\\S]*?)\\s*</answer>", visible):
        add(match.start(), match.end(), match.group(1), "explicit_final_answer_tag", 3)
    for match in re.finditer(
        "(?i)<(?:answer|final(?:\\s+|_)answer)>\\s*(?:([A-H])|\\(([A-H])\\)|\\[([A-H])\\]|\\{([A-H])\\})\\s*\\Z",
        visible,
    ):
        if text[match.start() : match.end()] != visible[match.start() : match.end()]:
            continue
        letter = next((v for v in match.groups() if v is not None)).upper()
        options = public_options(public)
        allowed = (
            {label for label, _ in options}
            if options
            else set("ABCDEFGH") if public_mcq(public) else set()
        )
        if letter in allowed:
            add(match.start(), match.end(), letter, "explicit_final_answer_tag", 3)
    cues = [
        m
        for m in CUE.finditer(visible)
        if m.group("cue").casefold() == "answer"
        or (
            (m.group(1) is not None or re.match("(?i)^the\\s+", m.group()))
            and re.search("(?i)[:：]|\\bis\\b|\\bshould\\s+be\\b", m.group())
        )
    ]
    for index, match in enumerate(cues):
        if any((c["start"] <= match.start() < c["end"] for c in candidates)):
            continue
        end = cues[index + 1].start() if index + 1 < len(cues) else len(visible)
        value, finish, bad = _take_value(visible, match.end(), end, public)
        if re.match("(?i)^(?:not\\b|neither\\b)", value):
            suppressed.append(
                dict(
                    start=match.start(),
                    end=finish,
                    value=value,
                    kind="negated_answer_assertion",
                    suppression="Negating a letter is not a positive answer",
                )
            )
            continue
        if re.match("(?i)^(?:unknown\\b|undetermined\\b|cannot\\b)", value):
            bad = True
        add(
            match.start(),
            finish,
            value,
            (
                "explicit_final_answer"
                if match.group(1) and match.group(1).casefold() == "final"
                else "explicit_answer_assertion"
            ),
            3 if match.group(1) and match.group(1).casefold() == "final" else 2,
            bad,
        )
    for match in re.finditer("\\\\(?:boxed|fbox)\\s*\\{", visible):
        if any((c["start"] <= match.start() < c["end"] for c in candidates)):
            continue
        close = balanced_brace(visible, match.end() - 1)
        if close is not None:
            add(match.start(), close + 1, visible[match.end() : close], "balanced_boxed", 1)
    candidates.sort(key=lambda c: (c["start"], c["end"]))
    for index, new in enumerate(candidates):
        if index == 0:
            continue
        old_candidate = candidates[index - 1]
        bridge = visible[old_candidate["end"] : new["start"]]
        if REVISION.search(bridge):
            for prior in candidates[:index]:
                prior["retired"] = True
                prior["retirement"] = "explicit_revision_before_replacement"
    active = [c for c in candidates if not c["retired"]]
    for index, candidate in enumerate(active):
        if index == len(active) - 1:
            continue
        if (
            candidate["tier"] >= 3
            or candidate["ambiguous_value"]
            or representable_MC_answer(candidate["value"], public)
        ):
            continue
        if any(
            (
                not later["ambiguous_value"] and representable_MC_answer(later["value"], public)
                for later in active[index + 1 :]
            )
        ):
            candidate["retired"] = True
            candidate["retirement"] = "ordinary_unrepresentable_introduction_before_asserted_answer"
    active = [c for c in active if not c["retired"]]
    if active:
        last = active[-1]
        tail = visible[last["end"] :]
        tail_uncertain = UNCERTAIN.search(tail)
        tail_retract = re.search(
            "(?i)\\b(?:retract|withdraw)\\b|\\b(?:that|this|previous\\s+answer)\\s+(?:is|was)\\s+(?:wrong|incorrect|not\\s+(?:correct|right))\\b",
            tail,
        )
        letter = old.choice_letter(last["value"], letters="ABCDEFGH")
        if letter:
            tail_retract = tail_retract or re.search(
                "(?i)\\b"
                + letter
                + "\\s+(?:is|was)\\s+(?:wrong|incorrect|not\\s+(?:correct|right))\\b|\\banswer\\s+is\\s+not\\s+"
                + letter
                + "\\b",
                tail,
            )
        if tail_uncertain or tail_retract:
            reason = "explicit_terminal_abstention_or_retraction"
            answer = None
        else:
            strongest = max((c["tier"] for c in active))
            latest_strong = max((c["start"] for c in active if c["tier"] == strongest))
            selected = [c for c in active if c["tier"] == strongest or c["start"] > latest_strong]
            if any((c["ambiguous_value"] for c in selected)):
                answer = None
                reason = "ambiguous_or_negated_explicit_answer"
            elif any(
                (not equivalent(selected[0]["value"], c["value"], public) for c in selected[1:])
            ):
                answer = None
                reason = "conflicting_unretracted_final_answers"
            else:
                answer = selected[-1]["value"]
                reason = selected[-1]["kind"]
    else:
        nonempty = [line.strip() for line in visible.splitlines() if line.strip()]
        answer = nonempty[-1] if nonempty else None
        reason = "last_unquoted_nonempty_line_local_fallback" if answer else "empty_or_quoted_only"
        if answer and (UNCERTAIN.search(answer) or REVISION.search(answer)):
            option = unique_option(answer, public) if public_options(public) else None
            if option is None or option["option"] is None:
                answer = None
                reason = "terminal_abstention_without_asserted_answer"
        if answer and value_is_ambiguous_or_negated(answer, public):
            answer = None
            reason = "ambiguous_or_negated_terminal_value"
    return dict(
        answer=answer,
        mode=reason,
        candidates=candidates,
        suppressed_candidates=suppressed,
        public_options_available=bool(public_options(public)),
        public_MC_question=public_mcq(public),
        source_stopped_with_EOS=stopped_with_EOS,
        source_tokens=tokens,
        source_at_cap=bool(tokens == 1024 and stopped_with_EOS is False),
        extraction_uses_gold=False,
        hidden_options_accessed=False,
    )
