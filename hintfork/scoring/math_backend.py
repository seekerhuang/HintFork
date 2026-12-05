import atexit
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import threading

PACKAGE = Path(__file__).resolve().parents[1] / "_vendor/mathruler/mathruler"
FUNCTIONS = {
    "frac",
    "dfrac",
    "tfrac",
    "sqrt",
    "pi",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "log",
    "ln",
    "exp",
    "e",
    "inf",
    "infty",
    "left",
    "right",
    "cdot",
    "times",
    "text",
    "mathrm",
    "mbox",
}
RAW_UNIT_WORDS = {
    "mm",
    "cm",
    "dm",
    "km",
    "ft",
    "in",
    "yd",
    "deg",
    "rad",
    "kg",
    "mg",
    "min",
    "units",
    "degrees",
    "degree",
    "radians",
    "radian",
    "metre",
    "metres",
    "meter",
    "meters",
    "centimeter",
    "centimeters",
    "inch",
    "inches",
    "foot",
    "feet",
    "yards",
    "years",
    "year",
    "seconds",
    "hours",
    "percent",
}


def safe_expression(value, raw=False):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        return False
    if "__" in value or re.search("['\\\"`;:@]|\\.[A-Za-z_]|[A-Za-z_]\\.", value):
        return False
    if not re.fullmatch("[A-Za-z0-9\\s\\\\{}()[\\],.+*/^=<>%|_\\-π√∞×·°]+", value):
        return False
    words = re.findall("[A-Za-z]+", value)
    allowed = FUNCTIONS | (RAW_UNIT_WORDS if raw else set())
    return all(
        (word in allowed or (len(word) <= 2 and word not in {"if", "or", "in"}) for word in words)
    )


def _private_mathruler():
    sys.path.insert(0, str(PACKAGE.parent))
    name = "_hybrid_private_mathruler_010"
    package_spec = importlib.util.spec_from_file_location(
        name, PACKAGE / "__init__.py", submodule_search_locations=[str(PACKAGE)]
    )
    package = importlib.util.module_from_spec(package_spec)
    sys.modules[name] = package
    package_spec.loader.exec_module(package)
    spec = importlib.util.spec_from_file_location(name + ".grader", PACKAGE / "grader.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _evaluate(mr, request):
    if request.get("operation") == "shared_correctness":
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from hintfork.scoring.reward import _score_record

        result = _score_record(request["record"], request["case"])
        return dict(status="completed", result=result)
    import sympy

    left, right = (request["left"], request["right"])
    raw_left, raw_right = (request.get("raw_left", left), request.get("raw_right", right))
    raw = dict(status="unsupported_input", value=None)
    if safe_expression(raw_left, raw=True) and safe_expression(raw_right, raw=True):
        try:
            raw = dict(status="completed", value=bool(mr.grade_answer(raw_left, raw_right)))
        except Exception as error:
            raw = dict(status="parser_error", value=None, error_type=type(error).__name__)
    result = dict(raw_mathruler=raw, status="unsupported", equal=None, unequal_proven=False)
    if not safe_expression(left) or not safe_expression(right):
        return result
    try:
        normalized_left, normalized_right = (mr._normalize(left), mr._normalize(right))
        if not safe_expression(normalized_left) or not safe_expression(normalized_right):
            return result
        a, b = (mr._sympy_parse(normalized_left), mr._sympy_parse(normalized_right))
        if not all((isinstance(x, sympy.Expr) and (not x.is_Matrix) for x in (a, b))):
            return dict(result, status="unsupported_non_scalar")
        result.update(status="parsed", prediction_parsed=True, reference_parsed=True)
        if a == b:
            return dict(result, equal=True, status="MathRuler_scalar_identity")
        digits = request.get("precision")
        if digits is not None and all((x.is_number and x.is_real for x in (a, b))):
            numbers = [float(x.evalf(18)) for x in (a, b)]
            if not all((math.isfinite(x) for x in numbers)):
                return dict(result, status="non_finite")
            if any((abs(abs(x * 10**digits) % 1 - 0.5) < 1e-10 for x in numbers)):
                return dict(result, status="rounding_tie_uncertain")
            equal = round(numbers[0], digits) == round(numbers[1], digits)
            return dict(
                result,
                equal=equal,
                unequal_proven=not equal,
                status="public_precision",
                precision=digits,
                rounded_prediction=round(numbers[0], digits),
                rounded_reference=round(numbers[1], digits),
            )
        equal = bool(mr.grade_answer(left, right))
        if not equal:
            equal = bool(mr.are_equal_under_sympy(normalized_right, normalized_left))
        if equal:
            return dict(result, equal=True, status="MathRuler_equal")
        difference = sympy.simplify(a - b)
        if difference == 0:
            return dict(result, equal=True, status="MathRuler_scalar_backend_equal")
        numeric = all((x.is_number and x.is_real and x.is_finite for x in (a, b)))
        if numeric and difference.is_zero is False:
            decimal_approximation = (
                bool(re.search("\\d\\.\\d", raw_left))
                and bool(re.search("\\\\(?:frac|sqrt|pi)|/|\\^", raw_right))
                or (
                    bool(re.search("\\d\\.\\d", raw_right))
                    and bool(re.search("\\\\(?:frac|sqrt|pi)|/|\\^", raw_left))
                )
            )
            if decimal_approximation and (not request.get("exact_required")):
                return dict(result, equal=False, status="possible_unspecified_approximation")
            return dict(result, equal=False, unequal_proven=True, status="parsed_numeric_unequal")
        return dict(result, equal=False, status="symbolic_equivalence_uncertain")
    except Exception as error:
        return dict(result, status="parser_error", error_type=type(error).__name__)


def _serve_json():
    try:
        mr = _private_mathruler()
    except Exception as error:
        print(json.dumps(dict(ready=False, error_type=type(error).__name__)), flush=True)
        return
    print(
        json.dumps(
            dict(
                ready=True,
                mathruler_source=str(PACKAGE / "grader.py"),
                sympy_version=mr.sympy.__version__,
                sympy_source=mr.sympy.__file__,
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            result = _evaluate(mr, json.loads(line))
        except Exception as error:
            result = dict(
                status="worker_error",
                equal=None,
                unequal_proven=False,
                error_type=type(error).__name__,
            )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


class MathRulerEngine:

    def __init__(self, timeout_seconds=1.5):
        self.timeout_seconds = float(timeout_seconds)
        self.process = None
        self.worker_metadata = None
        self.start_error = None
        self.cache = {}
        self.lock = threading.RLock()
        atexit.register(self.close)

    def close(self):
        with self.lock:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                self.process.stdin.close()
                self.process.stdout.close()
            self.process = None

    def compare(self, left, right, **kwargs):
        return self.request(dict(left=left, right=right, **kwargs))

    def request(self, request):
        key = json.dumps(request, sort_keys=True, ensure_ascii=False)
        with self.lock:
            if key in self.cache:
                return dict(self.cache[key], cached=True)
            if self.start_error:
                return dict(
                    status="worker_start_failed",
                    equal=None,
                    unequal_proven=False,
                    error=self.start_error,
                )
            try:
                if self.process is None:
                    self.process = subprocess.Popen(
                        [sys.executable, "-u", str(Path(__file__).resolve())],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        bufsize=1,
                        env=dict(
                            os.environ,
                            PYTHONPATH=os.pathsep.join(
                                [
                                    str(Path(__file__).resolve().parents[2]),
                                    os.environ.get("PYTHONPATH", ""),
                                ]
                            ),
                        ),
                    )
                    if not select.select([self.process.stdout], [], [], 15)[0]:
                        self.close()
                        return dict(status="worker_start_failed", equal=None, unequal_proven=False)
                    self.worker_metadata = json.loads(self.process.stdout.readline())
                    if not self.worker_metadata.get("ready"):
                        self.start_error = self.worker_metadata
                        self.close()
                        return dict(
                            status="worker_start_failed",
                            equal=None,
                            unequal_proven=False,
                            error=self.start_error,
                        )
                self.process.stdin.write(
                    json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n"
                )
                self.process.stdin.flush()
                if not select.select([self.process.stdout], [], [], self.timeout_seconds)[0]:
                    self.close()
                    return dict(status="timeout", equal=None, unequal_proven=False)
                result = json.loads(self.process.stdout.readline())
            except (EOFError, BrokenPipeError, OSError, ValueError) as error:
                self.close()
                return dict(
                    status="worker_error",
                    equal=None,
                    unequal_proven=False,
                    error_type=type(error).__name__,
                )
            if len(self.cache) >= 32768:
                self.cache.clear()
            self.cache[key] = result
            return result


if __name__ == "__main__":
    _serve_json()
