import re
from collections import Counter

FINAL = re.compile("(?i)(?:\\bfinal\\s+answer\\b|\\banswer\\s*:|\\\\boxed\\s*\\{)")
NUMERIC = re.compile("[0-9]|\\\\(?:frac|sqrt|pi)|[πθ]")
PROSE = re.compile("(?i)\\b(?:answer|option|therefore|because|we|the)\\b")


def slot_at_end(ids, decode, eos, *, after_character=-1):
    if not ids or ids[-1] in eos:
        return None
    text = decode(ids)
    if FINAL.search(text) or not re.search("(?:=|≈)\\s*$", text):
        return None
    position = max(text.rfind("="), text.rfind("≈"))
    if position <= after_character:
        return None
    left = re.sub("(?:=|≈)\\s*$", "", text.splitlines()[-1]).strip()
    if not left or left.endswith(("=", "<", ">", "!", ":")):
        return None
    if not re.search("[A-Za-z0-9α-ωΑ-Ω]", left):
        return None
    return dict(
        length=len(ids),
        left_surface=left,
        assignment_character=position,
        selected_without_student_RHS=True,
    )


def balanced(body):
    stack = []
    for ch in body:
        if ch in "({[":
            stack.append(ch)
        elif ch in ")}]":
            if not stack or stack.pop() != {")": "(", "}": "{", "]": "["}[ch]:
                return False
    return not stack


def original_block(tokens, decode, eos, max_tokens=32):
    for end in range(1, min(len(tokens), max_tokens) + 1):
        current = tokens[:end]
        if current[-1] in eos:
            return None
        text = decode(current)
        if not NUMERIC.search(text):
            continue
        if not (text.endswith(("\n", "\\]", "\\)", "$")) or re.search("[.;]\\s+$", text)):
            continue
        body = text.rstrip()
        if body.endswith(("\\]", "\\)")):
            body = body[:-2]
        elif body.endswith("$"):
            body = body[:-1]
        else:
            body = body.rstrip(".;")
        body = body.strip()
        if body and balanced(body) and (not PROSE.search(body)):
            return dict(
                block=list(current),
                surface=text,
                expression_surface=body,
                parser="original",
                recovered=False,
            )
    return None


PARSER_VERSION = "compatible_math_proposal_v3"
_BOUNDARY = re.compile(
    "\\\\\\)|\\\\\\]|(?<!\\\\)\\${1,2}|\\\\end\\{(?:equation\\*?|align\\*?|aligned|gather\\*?|gathered|multline\\*?)\\}|\\\\\\\\(?=\\s|$)|\\r?\\n|[.;](?=\\s)|[;。；]"
)
_TRAILING = re.compile("[\\s,.;:!?，。；：！？、”’»\"'\\)\\]\\}]*")
_ALPHABET = re.compile(
    "[A-Za-z0-9\\s\\\\{}\\[\\]()_+\\-*/=^.,:|<>%°α-ωΑ-Ωπθ×·−√²³!÷±∞∠≤≥≈∥'\"’′″]+"
)
_PROSE = re.compile(
    "(?i)\\b(?:answer|option|therefore|because|we|the|then|given|since|which|is|are|can|equals|hence|use|it|has|have|let|so|and|thus|now|need|find|reasoning|correct)\\b"
)


def _atom_end(text, start):
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text):
        return None
    if text[start] in "{[":
        opening = text[start]
        closing = "}" if opening == "{" else "]"
        depth = 1
        for end in range(start + 1, len(text)):
            if text[end] == opening:
                depth += 1
            elif text[end] == closing:
                depth -= 1
            if depth == 0:
                return end + 1 if text[start + 1 : end].strip() else None
        return None
    command = re.match("\\\\[A-Za-z]+", text[start:])
    if command:
        end = start + len(command.group())
        name = command.group()
        if name in ("\\frac", "\\dfrac", "\\tfrac"):
            first = _atom_end(text, end)
            return _atom_end(text, first) if first is not None else None
        if name == "\\sqrt":
            while end < len(text) and text[end].isspace():
                end += 1
            if end < len(text) and text[end] == "[":
                end = _atom_end(text, end)
                if end is None:
                    return None
            return _atom_end(text, end)
        if name in ("\\text", "\\mathrm", "\\operatorname"):
            return _atom_end(text, end)
        return end
    return start + 1 if text[start].isalnum() or text[start] in "πθ∞" else None


def _body_error(body):
    if not body:
        return "empty_expression"
    if not NUMERIC.search(body):
        return "no_numeric_expression"
    if not _ALPHABET.fullmatch(body):
        return "non_math_character"
    if not balanced(body):
        return "unbalanced_expression"
    if _PROSE.search(body):
        return "prose_in_expression"
    body = re.sub(
        "\\\\(?:qquad|quad|enspace|thinspace|medspace|thickspace)(?![A-Za-z])|\\\\[,;:! ]",
        " ",
        body,
    )
    body = re.sub("\\\\(?:left|right)(?![A-Za-z])", "", body).strip()
    if not body:
        return "empty_expression"
    if re.search("\\\\[()\\[\\]]|(?<!\\\\)\\$", body):
        return "unclosed_math_wrapper"
    if re.search("[+*/^_=<>≈≤≥×·÷±−:\\\\\\-]\\s*[)\\]}]", body):
        return "unfinished_group_expression"
    if re.match("[*/^_=<>≈≤≥×·÷]", body):
        return "missing_left_operand"
    if re.search("[+*/^_=<>≈≤≥×·÷−-]\\s*:", body):
        return "malformed_operator_sequence"
    if re.search("[_^]\\s*\\{\\s*\\}", body):
        return "empty_exponent_or_subscript"
    operators = "\\\\(?:frac|dfrac|tfrac|sqrt|cdot|times|div|pm|mp|sin|cos|tan|log|ln|exp|lim|sum|prod|over|text|mathrm|operatorname)"
    if re.search(operators + "\\s*[)\\]}]", body):
        return "unfinished_group_expression"
    for m in re.finditer("\\\\(?:frac|dfrac|tfrac|sqrt)(?![A-Za-z])", body):
        start = m.end()
        if m.group() == "\\sqrt":
            while start < len(body) and body[start].isspace():
                start += 1
            if start < len(body) and body[start] == "[":
                start = _atom_end(body, start)
                if start is None:
                    return "unfinished_root"
            required = 1
        else:
            required = 2
        for _ in range(required):
            while start < len(body) and body[start].isspace():
                start += 1
            if start >= len(body):
                return "unfinished_math_argument"
            end = _atom_end(body, start)
            if end is None:
                return "malformed_math_argument"
            start = end
    body = re.sub("\\\\(?:text|mathrm|operatorname)\\s*\\{\\s*\\}|\\{\\s*\\}", "", body).strip()
    if re.search("[+*/^_=<>≈≤≥×·÷±−:\\\\\\-]\\s*$", body):
        return "unfinished_operator"
    if re.search(operators + "\\s*$", body):
        return "unfinished_command"
    return None


def _unwrap(body, delimiter):
    body = body.strip()
    opening = {"\\)": "\\(", "\\]": "\\[", "$": "$", "$$": "$$"}.get(delimiter)
    if delimiter.startswith("\\end{"):
        opening = delimiter.replace("\\end{", "\\begin{", 1)
    if opening and body.startswith(opening):
        body = body[len(opening) :].strip()
    return re.sub("(?<!\\\\)[.,;，。；]+\\s*$", "", body).rstrip()


def _expected_math_closer(text):
    stack = []
    for match in re.finditer("\\\\[()\\[\\]]|(?<!\\\\)\\${1,2}", text):
        marker = match.group()
        if marker in ("\\(", "\\["):
            stack.append({"\\(": "\\)", "\\[": "\\]"}[marker])
        elif marker in ("$", "$$"):
            if stack and stack[-1] == marker:
                stack.pop()
            else:
                stack.append(marker)
        elif stack and stack[-1] == marker:
            stack.pop()
    return stack[-1] if stack else None


def _annotate(proposal, context_text, delimiter=None):
    body = proposal["expression_surface"]
    diagnostic = _body_error(body)
    partial = diagnostic in (
        "unfinished_operator",
        "unfinished_command",
        "unfinished_math_argument",
    ) and proposal["surface"].endswith(("\n", "\r\n"))
    kind = (
        "partial_math_prefix"
        if partial
        else "unclassified_math_prefix" if diagnostic else "complete_expression"
    )
    expected = _expected_math_closer(context_text)
    mismatch = bool(expected and delimiter in ("\\)", "\\]", "$", "$$") and (expected != delimiter))
    if mismatch and kind == "complete_expression":
        kind = "unclassified_math_prefix"
    return dict(
        proposal,
        proposal_kind=kind,
        structure_diagnostic=diagnostic,
        context_closer_mismatch=mismatch,
        structure_check_affects_admission=False,
        partial_reason=diagnostic if partial else None,
        proposal_is_closed_literal=kind == "complete_expression",
        literal_token_prefix_fixed=True,
        proposal_is_full_semantic_equivalence_set=False,
        token_aligned=True,
        legacy_boundary_changed=False,
    )


def parse_closed_block(
    tokens,
    decode,
    eos,
    mode=PARSER_VERSION,
    max_tokens=32,
    *,
    context_text="",
    partial_policy="preserve_original_admission",
):
    if mode != "original" and mode != PARSER_VERSION:
        raise ValueError(mode)
    assert partial_policy == "preserve_original_admission"
    audit = dict(
        parser=mode,
        tokens_available=len(tokens),
        token_limit=max_tokens,
        inspected_token_ends=0,
        observed_boundary_candidates=0,
        rejections={},
        saw_EOS=False,
    )
    old = original_block(tokens, decode, eos, max_tokens)
    if mode == "original":
        return (old, audit)
    if old is not None:
        tail = old["surface"].rstrip()
        delimiter = next((d for d in ("\\)", "\\]", "$$", "$") if tail.endswith(d)), None)
        proposal = _annotate(
            dict(old, parser=mode, admission_path="original"), context_text, delimiter
        )
        audit.update(
            admission_path="original", structure_diagnostic=proposal["structure_diagnostic"]
        )
        return (proposal, audit)
    reasons = Counter()
    extra = []
    if context_text.count("**") % 2:
        extra.append("\\*\\*")
    if context_text.count("`") % 2:
        extra.append("`")
    boundary = re.compile(_BOUNDARY.pattern + "|" + "|".join(extra)) if extra else _BOUNDARY
    for end in range(1, min(len(tokens), max_tokens) + 1):
        current = tokens[:end]
        if current[-1] in eos:
            audit["saw_EOS"] = True
            break
        audit["inspected_token_ends"] += 1
        text = decode(current)
        for match in boundary.finditer(text):
            audit["observed_boundary_candidates"] += 1
            delimiter = match.group()
            trailing = text[match.end() :]
            if not _TRAILING.fullmatch(trailing):
                reasons["non_punctuation_after_closer"] += 1
                continue
            body = _unwrap(text[: match.start()], match.group())
            error = (
                "empty_expression"
                if not body
                else (
                    "no_numeric_expression"
                    if not NUMERIC.search(body)
                    else (
                        "unbalanced_expression"
                        if not balanced(body)
                        else "original_prose_filter" if PROSE.search(body) else None
                    )
                )
            )
            if error:
                reasons[error] += 1
                continue
            audit["rejections"] = dict(reasons)
            proposal = _annotate(
                dict(
                    block=list(current),
                    surface=text,
                    expression_surface=body,
                    parser=mode,
                    recovered=True,
                    admission_path="format_compatible",
                    observed_delimiter=delimiter,
                    trailing_punctuation=trailing,
                ),
                context_text,
                delimiter,
            )
            audit.update(
                admission_path="format_compatible",
                structure_diagnostic=proposal["structure_diagnostic"],
            )
            return (proposal, audit)
    audit["rejections"] = dict(reasons)
    audit["failure"] = (
        "no_observed_boundary"
        if not audit["observed_boundary_candidates"]
        else "no_valid_closed_expression"
    )
    return (None, audit)


def closed_block(
    tokens,
    decode,
    eos,
    mode=PARSER_VERSION,
    max_tokens=32,
    *,
    context_text="",
    partial_policy="preserve_original_admission",
):
    return parse_closed_block(
        tokens,
        decode,
        eos,
        mode,
        max_tokens,
        context_text=context_text,
        partial_policy=partial_policy,
    )[0]


def premise_hint(facts):
    lines = [
        f"{f['entity']}: {f['attribute']} = {f['value']}"
        + (f" {f['unit']}" if f.get("unit") else "")
        for f in facts
    ]
    return (
        "\nDuring training a teacher observed these premises from the question and image. They are observations, not a certified solution.\n"
        + "\n".join(lines)
        + "\nContinue the current partial reasoning by completing the next mathematical value or expression. End that expression naturally before continuing. Do not output an option letter instead of an intermediate mathematical value. Check that it follows from the premises."
    )
