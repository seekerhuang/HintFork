import importlib.util
import re
from pathlib import Path

MV = Path(__file__).resolve().parent / "mathvista_metric_v1.py"
sp = importlib.util.spec_from_file_location("campaign_local_MathVista_types", MV)
mv = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mv)
MATH = Path(__file__).resolve().parent / "math_equivalence_guard_v4_4.py"
sp = importlib.util.spec_from_file_location("campaign_local_typed_math_verifier_guard_v4_4", MATH)
mathver = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mathver)


def extract(text):
    text = str(text)
    candidates = []
    for m in re.finditer("(?im)^[ \\t]*(?:final[ \\t]+)?answer[ \\t]*[:：][ \\t]*(.*)$", text):
        if m.group(1).strip():
            candidates.append((m.start(), m.group(1).strip(), "explicit_answer_line"))
    for m in re.finditer("\\\\boxed\\s*\\{", text):
        depth = 1
        for end in range(m.end(), len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                candidates.append((m.start(), text[m.end() : end].strip(), "balanced_boxed"))
                break
    if candidates:
        _, value, mode = max(candidates, key=lambda x: x[0])
        return (value, mode)
    lines = [v.strip() for v in text.splitlines() if v.strip()]
    if not lines:
        return ("", "empty")
    return (lines[-1], "last_nonempty_line_local_fallback")


def choice_letter(value, letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    value = value.strip().strip("$").strip("*").strip()
    m = re.match(
        "(?i)^(?:option\\s+)?(?:\\(([a-z])\\)|\\[([a-z])\\]|([a-z]))(?=$|[.。:：]|\\s)", value
    )
    if not m:
        return None
    label = next((x for x in m.groups() if x is not None)).upper()
    rest = value[m.end() :].strip()
    explicit = bool(m.group(1) or m.group(2) or re.match("(?i)^option\\s", value))
    if rest and (not explicit) and (rest[0] not in ".。:：+-0123456789\\({"):
        return None
    return label if label in letters else None


def leading_decimal_safe(value):
    return re.sub("(?<![\\w.])([+-]?)\\.(\\d+)", "\\g<1>0.\\2", str(value))


def grade(record, public, label):
    assert record["case_id"] == public["case_id"] == label["case_id"]
    assert public["benchmark"] == label["benchmark"]
    text = record["text"]
    value, mode = extract(text)
    panel = public["benchmark"]
    gold = str(label["answer"]).strip()
    result = dict(
        case_id=record["case_id"],
        benchmark=panel,
        extracted_answer=value,
        extraction_mode=mode,
        reference_answer=gold,
        score=0.0,
        prediction_parsed=False,
        reference_parsed=True,
        scorer="fixed_local_rule_v1",
        judge_API_calls=0,
        official_GPT_judge_used=False,
    )
    if panel == "hallusionbench_allqa":
        v = value.strip().strip("*$").strip().lower()
        m = re.match("^(yes|no)\\b", v)
        pred = m.group(1) if m else None
        result.update(
            normalized_prediction=pred,
            prediction_parsed=pred is not None,
            refusal_or_unknown=pred is None,
            score=float(pred == gold.lower()) if pred else 0.0,
            scorer="Hallusion_local_explicit_yes_no_no_GPT",
            official_semantic_judge=False,
        )
    elif panel == "mathvista_testmini":
        pred = mv.normalize(value or None, public)
        result.update(
            normalized_prediction=pred,
            prediction_parsed=pred is not None,
            score=float(pred is not None and pred == gold),
            scorer="MathVista_official_type_precision_rules_local_extraction",
        )
    elif (
        panel in ["geometry3k_test", "wemath_testmini"]
        or (panel.startswith("mathverse") and re.fullmatch("[A-Z]", gold))
        or (panel == "mathvision_test" and re.fullmatch("[A-Z]", gold))
    ):
        pred = choice_letter(value)
        if pred is None and public.get("choices"):
            matches = [
                chr(65 + i)
                for i, c in enumerate(public["choices"])
                if str(c).strip() == value.strip()
            ]
            if len(matches) == 1:
                pred = matches[0]
        result.update(
            normalized_prediction=pred,
            prediction_parsed=pred is not None,
            score=float(pred == gold) if pred else 0.0,
            scorer=(
                "WeMath_local_letter_item_accuracy"
                if panel == "wemath_testmini"
                else "local_exact_option_letter"
            ),
            official_group_metric_computed=False,
        )
    elif value.strip().casefold() == gold.casefold():
        result.update(
            normalized_prediction=value,
            prediction_parsed=True,
            score=1.0,
            scorer="local_exact_or_typed_math",
        )
    else:
        check = mathver.grade_raw(
            leading_decimal_safe(value), leading_decimal_safe(gold), public.get("question", "")
        )
        result.update(
            math_check=check,
            prediction_parsed=check["prediction_parsed"],
            reference_parsed=check["gold_parsed"],
            score=float(check["score"]) if check["score"] is not None else 0.0,
            scorer=(
                "local_typed_math_NOT_official_MathVision_round2"
                if panel == "mathvision_test"
                else "local_typed_math_no_LLM"
            ),
        )
    result["unresolved_reference"] = not result["reference_parsed"]
    return result


def summarize(graded):
    output = {}
    for panel in sorted({r["benchmark"] for r in graded}):
        a = [r for r in graded if r["benchmark"] == panel]
        n = len(a)
        parsed = [r for r in a if r["reference_parsed"]]
        output[panel] = dict(
            n=n,
            correct=sum((r["score"] for r in a)),
            accuracy=sum((r["score"] for r in a)) / n,
            prediction_parse_failures=sum((not r["prediction_parsed"] for r in a)),
            reference_parse_failures=n - len(parsed),
            parsed_reference_accuracy=(
                sum((r["score"] for r in parsed)) / len(parsed) if parsed else None
            ),
            score_scope="Fixed local scoring; raw extraction retained; no external judge",
        )
    return dict(
        rows=len(graded),
        correct=sum((r["score"] for r in graded)),
        micro_accuracy=sum((r["score"] for r in graded)) / len(graded) if graded else None,
        by_benchmark=output,
        official_API_evaluation=False,
        paid_API_calls=0,
    )
