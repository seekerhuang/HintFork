import re

PATTERN = (
    "\\\\(?:angle|cong|parallel|perp|triangle|sim|overline|overrightarrow|vec|overset)\\b|∠|△|⊥"
)


def is_geometry(value):
    return bool(re.search(PATTERN, str(value))) or bool(
        re.fullmatch("\\s*[A-Z]{2}\\s*=\\s*[A-Z]{2}\\s*", str(value))
    )


def equivalent(left, right):
    if not (is_geometry(left) or is_geometry(right)):
        return None

    def surface(text):
        for a, b in [
            ("∠", "\\angle "),
            ("△", "\\triangle "),
            ("≅", "\\cong"),
            ("∥", "\\parallel"),
            ("⊥", "\\perp"),
            ("\\cong", "="),
        ]:
            text = text.replace(a, b)
        return re.sub("[\\s{}]", "", text)

    a, b = (surface(left), surface(right))
    if a == b:
        return True

    def vector_expression(text):
        text = re.sub("([A-Z])_\\{([0-9]+)\\}", "\\1_\\2", text)
        text = re.sub(
            "\\\\overset\\s*\\{\\s*\\\\(?:rightarrow|rightharpoonup)\\s*\\}\\s*\\{([^{}]+)\\}",
            lambda m: "\\overrightarrow{" + m[1] + "}",
            text,
        )

        def vector(match):
            label = re.sub("\\s+", "", match[1])
            if label == "0":
                return "0"
            points = re.fullmatch("([A-Z](?:_[0-9]+)?)([A-Z](?:_[0-9]+)?)", label)
            if points:
                return "(v_" + points[2].replace("_", "") + "-v_" + points[1].replace("_", "") + ")"
            if re.fullmatch("[a-z]", label):
                return "(w_" + label + ")"
            return match[0]

        text = re.sub("\\\\(?:overrightarrow|vec)\\s*\\{([^{}]+)\\}", vector, text)
        text = re.sub("\\\\(?:overrightarrow|vec)\\s*([A-Z]{2}|[a-z0])\\b", vector, text)
        text = re.sub(
            "\\\\(?:mathbf|boldsymbol)\\s*\\{([a-z])\\}", lambda m: "(w_" + m[1] + ")", text
        )
        return text

    vectors = [vector_expression(text) for text in (left, right)]
    if vectors != [left, right] and (
        not any((re.search("\\\\(?:overrightarrow|vec|overset)\\b", text) for text in vectors))
    ):
        from .scalar import equivalent as scalar_equivalent

        answer = scalar_equivalent(*vectors)
        if answer is not None:
            return answer
    abstract = "\\\\(?:overrightarrow|vec)(?:\\{)?([a-z])(?:\\})?"
    converted = [
        re.sub(abstract, lambda m: "\\mathbf{" + m[1] + "}", text) for text in (left, right)
    ]
    if all(("\\overrightarrow" not in text and "\\vec" not in text for text in converted)):
        if converted != [left, right]:
            from .scalar import equivalent as scalar_equivalent

            answer = scalar_equivalent(*converted)
            if answer is not None:
                return answer
    for relation in ("\\parallel", "\\perp"):
        if relation in a or relation in b:
            if a.count(relation) != 1 or b.count(relation) != 1:
                return None

            def pair(text):
                words = text.split(relation)
                if not all((re.fullmatch("[A-Za-z]{1,2}", w) for w in words)):
                    return None
                return sorted(("".join(sorted(w)) for w in words))

            x, y = (pair(a), pair(b))
            return x == y if x is not None and y is not None else None
    triangle = "\\\\triangle([A-Z]{3})(=|\\\\sim)\\\\triangle([A-Z]{3})"
    ta, tb = (re.fullmatch(triangle, a), re.fullmatch(triangle, b))
    if ta or tb:
        if not (ta and tb):
            return None

        def correspondence(m):
            pairs = tuple(sorted(zip(m[1], m[3])))
            reverse = tuple(sorted(((y, x) for x, y in pairs)))
            return (m[2], min(pairs, reverse))

        return correspondence(ta) == correspondence(tb)
    symbols = {}

    def atom(kind, label):
        if kind == "angle" and len(label) == 3:
            label = min(label, label[::-1])
        if kind == "segment":
            label = "".join(sorted(label))
        key = (kind, label)
        if key not in symbols:
            symbols[key] = "g" + str(len(symbols))
        return symbols[key]

    def algebra(text):
        text = re.sub("\\\\angle([A-Z]{3}|[A-Z]|[0-9]+)", lambda m: atom("angle", m[1]), text)
        text = re.sub("\\\\overline([A-Z]{2})", lambda m: atom("segment", m[1]), text)
        text = re.sub("(?<![A-Za-z])[A-Z]{2}(?![A-Za-z])", lambda m: atom("segment", m[0]), text)
        return text

    a, b = (algebra(a), algebra(b))
    allowed = "(?:g[0-9]+|[0-9.+*/()=^-])+"
    if not (re.fullmatch(allowed, a) and re.fullmatch(allowed, b)):
        return None
    import sympy

    local = {v: sympy.Symbol(v, real=True) for v in symbols.values()}

    def parse(text):
        return sympy.sympify(text.replace("^", "**"), locals=local)

    try:
        if a.count("=") == b.count("=") == 1:
            al, ar = a.split("=")
            bl, br = b.split("=")
            x, y = (parse(al) - parse(ar), parse(bl) - parse(br))
            if sympy.simplify(x - y) == 0 or sympy.simplify(x + y) == 0:
                return True
            if (
                x != 0
                and y != 0
                and (sympy.Poly(x, *local.values()).total_degree() <= 1)
                and (sympy.Poly(y, *local.values()).total_degree() <= 1)
            ):
                ratio = sympy.cancel(x / y)
                if not ratio.free_symbols and ratio.is_zero is False:
                    return True
            return None
        if "=" not in a and "=" not in b:
            return bool(sympy.simplify(parse(a) - parse(b)) == 0)
    except (ValueError, TypeError, sympy.SympifyError, sympy.PolynomialError):
        pass
    return None
