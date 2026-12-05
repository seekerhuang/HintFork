from functools import lru_cache
import re
import string
import sympy as S
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    function_exponentiation,
    rationalize,
)

FUNCTIONS = dict(
    sqrt=S.sqrt,
    sin=S.sin,
    cos=S.cos,
    tan=S.tan,
    asin=S.asin,
    acos=S.acos,
    atan=S.atan,
    arcsin=S.asin,
    arccos=S.acos,
    arctan=S.atan,
    log=S.log,
    ln=S.log,
    exp=S.exp,
    Abs=S.Abs,
    abs=S.Abs,
    real_root=S.real_root,
)
GREEK = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "varepsilon",
    "zeta",
    "eta",
    "theta",
    "vartheta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "varphi",
    "chi",
    "psi",
    "omega",
)


def ascii_math(text):
    index = 0

    def spaces():
        nonlocal index
        while index < len(text) and text[index].isspace():
            index += 1

    def group():
        nonlocal index
        spaces()
        if index >= len(text):
            raise ValueError("Missing TeX argument")
        if text[index] in "{(":
            close = "}" if text[index] == "{" else ")"
            index += 1
            value = expression(close)
            return "(" + value + ")"
        return atom()

    def atom():
        nonlocal index
        spaces()
        if index >= len(text):
            return ""
        c = text[index]
        index += 1
        if c == "\\":
            match = re.match("[A-Za-z]+", text[index:])
            if not match:
                if index < len(text) and text[index] in ",;! ":
                    index += 1
                    return " "
                raise ValueError("Unknown TeX escape")
            name = match[0]
            index += len(name)
            if name in ("frac", "dfrac", "tfrac"):
                numerator, denominator = (group(), group())
                return "(" + numerator + "/" + denominator + ")"
            if name == "sqrt":
                spaces()
                if index < len(text) and text[index] == "[":
                    index += 1
                    degree = expression("]")
                    value = group()
                    return "real_root(" + value + "," + degree + ")"
                return "sqrt(" + group() + ")"
            if name in ("pi", "infty"):
                return "(" + ("pi" if name == "pi" else "oo") + ")"
            if name in ("cdot", "times"):
                return "*"
            if name in ("left", "right", "quad", "qquad"):
                return " "
            if name in ("mathbf", "boldsymbol", "mathrm", "text"):
                return group()
            if name in FUNCTIONS or name in GREEK:
                return " " + name + " "
            raise ValueError("Unsupported TeX command: " + name)
        if c == "^":
            return "**" + group()
        if c in "{(":
            return "(" + expression("}" if c == "{" else ")") + ")"
        if c in "}])":
            raise ValueError("Unbalanced math delimiter")
        return c

    def expression(close=None):
        nonlocal index
        out = []
        while index < len(text):
            if text[index].isspace():
                out.append(" ")
                index += 1
                continue
            if close and text[index] == close:
                index += 1
                return "".join(out)
            out.append(atom())
        if close:
            raise ValueError("Unclosed math group")
        return "".join(out)

    return expression()


@lru_cache(maxsize=32768)
def parse(value):
    if not isinstance(value, str) or not value or len(value) > 512:
        return None
    value = re.sub("\\{([A-Za-z])\\}_\\{([A-Za-z0-9]+)\\}", "\\1_\\2", value)
    value = re.sub("([A-Za-z])_\\{([A-Za-z0-9]+)\\}", "\\1_\\2", value)
    if re.fullmatch("[+-]?\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?", value):
        value = value.replace(",", "")
    mixed = re.fullmatch("([+-]?\\d+)\\s+(\\d+)\\s*/\\s*(\\d+)", value)
    if mixed:
        whole, numerator, denominator = map(int, mixed.groups())
        if denominator == 0:
            return None
        return (
            S.sign(whole) * (abs(whole) + S.Rational(numerator, denominator))
            if whole
            else S.Rational(numerator, denominator)
        )
    if "__" in value or re.search("['\\\"\\x60;:@]|[A-Za-z_]\\.|\\.[A-Za-z_]", value):
        return None
    if not re.fullmatch("[A-Za-z0-9\\s\\\\{}()[\\].+*/^_|-]+", value):
        return None
    try:
        text = ascii_math(value)
        if text.count("|") == 2:
            a, b, c = text.split("|")
            text = a + "Abs(" + b + ")" + c
        if "|" in text:
            return None
        words = re.findall("[A-Za-z]+", text)
        known = set(FUNCTIONS) | set(GREEK) | {"pi", "oo"}
        if any((w not in known and len(w) > 3 for w in words)):
            return None
        if any((w not in known and len(w) > 1 for w in words)) and (
            not re.search("[\\d+*/^-]", text)
        ):
            return None
        namespace = {letter: S.Symbol(letter) for letter in string.ascii_letters}
        namespace.update(FUNCTIONS)
        namespace.update({g: S.Symbol(g) for g in GREEK})
        namespace.update(pi=S.pi, oo=S.oo)
        namespace.update(
            {word: S.Symbol(word) for word in re.findall("\\b[A-Za-z]_[A-Za-z0-9]+\\b", text)}
        )
        global_dict = {
            name: getattr(S, name)
            for name in ("Symbol", "Integer", "Float", "Rational", "Add", "Mul", "Pow", "Function")
        }
        result = parse_expr(
            text,
            local_dict=namespace,
            global_dict=global_dict,
            transformations=standard_transformations
            + (implicit_multiplication_application, function_exponentiation, rationalize),
        )
        if not isinstance(result, S.Expr) or result.has(S.nan, S.zoo):
            return None
        return result
    except TimeoutError:
        raise
    except Exception:
        return None


def equivalent(left, right):
    a, b = (parse(left), parse(right))
    if a is None or b is None:
        return None
    if a == b:
        return True
    difference = a - b
    if difference.is_zero is True:
        return True
    if difference.is_number and difference.is_zero is False:
        return False
    if difference.free_symbols and difference.is_rational_function(*difference.free_symbols):
        return S.cancel(difference) == 0
    return bool(a == b or S.simplify(a - b) == 0)
