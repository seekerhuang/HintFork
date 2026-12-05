import math
import re


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def extract(text):
    lines = re.findall("(?im)^\\s*(?:final\\s+)?answer\\s*:\\s*(.*?)\\s*$", text)
    if lines:
        result = lines[-1].strip()
    elif len(text.strip().splitlines()) == 1:
        result = text.strip()
    else:
        return None
    result = result.strip().strip("$").strip()
    if result.startswith("\\boxed{") and result.endswith("}"):
        result = result[7:-1].strip()
    if not result:
        return None
    return result


def normalize(value, case):
    if value is None:
        return None
    if case["question_type"] == "multi_choice":
        choices = case["choices"]
        assert choices
        bare = value.strip().strip(".\"'").strip()
        literal_option = any((bare.casefold() == str(c).strip().casefold() for c in choices))
        missing = re.fullmatch(
            "(?i)(unknown|n/?a|none|null|nan|no answer|undetermined|indeterminate|cannot be determined)",
            bare,
        )
        if not bare or (missing and (not literal_option)):
            return None
        bracket = re.findall("\\(([a-zA-Z])\\)", value)
        if bracket:
            value = bracket[0].upper()
        letters = [chr(65 + i) for i in range(len(choices))]
        if value in letters:
            return choices[letters.index(value)]
        if (
            len(value) == 1
            and value.isalpha()
            and (value.upper() not in letters)
            and (value not in choices)
        ):
            return None
        return min(choices, key=lambda choice: edit_distance(value, choice))
    kind = case["answer_type"]
    try:
        if kind == "integer":
            return str(int(float(value)))
        if kind == "float":
            number = float(value)
            return str(round(number, int(case["precision"]))) if math.isfinite(number) else None
        if kind in {"list", "text"}:
            return str(value)
    except (ValueError, OverflowError, TypeError):
        return None
    raise ValueError("Undeclared MathVista answer type: " + str(kind))


def reward(text, case):
    value = normalize(extract(text), case)
    return float(value is not None and value == case["answer"])
