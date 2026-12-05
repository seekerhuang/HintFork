from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extraction_candidates_v4_4 as strict
from option_mapping_v4_4 import public_options, surface, quantity, math_equal, unique_option

public_mcq = strict.public_mcq


def explicit_option_set(value):
    value = surface(value).strip()
    if len(value) > 1 and value[0] in "([{" and (value[-1] in ")]}"):
        value = value[1:-1].strip()
    if not re.fullmatch("[A-H](?:\\s*(?:,|;|\\band\\b|\\n)\\s*[A-H])+", value, re.I):
        return None
    members = re.findall("\\b[A-H]\\b", value.upper())
    return sorted(members) if len(members) >= 2 and len(set(members)) == len(members) else None


def answer_value(value, public):
    value = strict._clean_value(value)
    cleaned = surface(value)
    equation = re.fullmatch("([A-Za-z])\\s*=\\s*(.+)", cleaned, re.S)
    if equation:
        variable = equation.group(1)
        question = public.get("question", "")
        requested = re.search(
            "(?i)\\b(?:find|solve\\s+for|determine)\\s+(?:the\\s+value\\s+of\\s+)?"
            + re.escape(variable)
            + "(?![A-Za-z])",
            question,
        )
        if requested:
            return equation.group(2).strip()
    return value


def unique_final_option(value, public):
    result = unique_option(value, public)
    if result["option"] is not None:
        return result
    options = public_options(public)
    q = public.get("question", "")
    angle_context = bool(re.search("(?i)\\\\angle|∠|\\bangles?\\b", q))
    if not options or not angle_context or re.search("(?i)\\bradians?\\b", q):
        return result
    parsed = quantity(value)
    unit = parsed["unit"]
    if not unit or tuple(unit[:2]) != ("A", 1) or unit[3] != "deg":
        return result
    if parsed["unsupported_compound_units"]:
        return result
    parsed_options = [quantity(raw) for _, raw in options]
    if any(
        (
            o["unit"] is not None or o["unsupported_compound_units"] or o["explicit_dimensionless"]
            for o in parsed_options
        )
    ):
        return result
    matches = [
        label
        for (label, _), o in zip(options, parsed_options)
        if math_equal(parsed["expression"], o["expression"])
    ]
    if len(matches) != 1:
        return result
    return dict(
        result,
        option=matches[0],
        matches=matches,
        reason="public_angle_question_bare_options_in_degrees",
        public_unit_convention="Degree-valued response to a public angle question; no radian request; all options bare",
    )


def extract(text, public, *, stopped_with_EOS=None, tokens=None):
    previous = strict.extract(text, public, stopped_with_EOS=stopped_with_EOS, tokens=tokens)
    candidates = previous["candidates"]
    suppressed = previous["suppressed_candidates"]
    selected = max(candidates, key=lambda c: (c["start"], c["end"])) if candidates else None
    reason = "last_asserted_final_answer"
    value = None
    if selected:
        if selected["ambiguous_value"] or strict.value_is_ambiguous_or_negated(
            selected["value"], public
        ):
            reason = "ambiguous_or_negated_final_answer"
        elif previous["mode"] == "explicit_terminal_abstention_or_retraction":
            reason = "terminal_negation_abstention_or_retraction"
        else:
            value = answer_value(selected["value"], public)
    else:
        value = answer_value(previous["answer"], public) if previous["answer"] is not None else None
        reason = previous["mode"]
    option_set = (
        explicit_option_set(selected["value"])
        if selected
        and previous["mode"] != "explicit_terminal_abstention_or_retraction"
        and (not re.match("(?i)^\\s*(not|neither)\\b", selected["value"]))
        else None
    )
    return dict(
        answer=value,
        mode=reason,
        selected_candidate=selected,
        asserted_option_set=option_set,
        earlier_candidate_count=max(0, len(candidates) - 1),
        strict_v4_1_mode=previous["mode"],
        strict_v4_1_answer=previous["answer"],
        earlier_conflict_is_diagnostic_only=True,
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
