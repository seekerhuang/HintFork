import json
import math
import os
from pathlib import Path
from hintfork.core.eval_native_engine import parameters
from hintfork.io import utc

VERSION = "checkpoint_panel_rank_single_n_pair_ordered_n_one_attempt_v1"
MAXIMUM_PEAK_BYTES = 64 * 2**30


def _positive(value):
    return (
        isinstance(value, (int, float))
        and (not isinstance(value, bool))
        and math.isfinite(value)
        and (value > 0)
    )


def single_performance_rejection(report):
    if not isinstance(report, dict) or report.get("enabled") is not False or "error_type" in report:
        return False
    detail = report.get("native_report")
    if not isinstance(detail, dict):
        return False
    gates = detail.get("qualifications", [])
    if not (
        report.get("full_answer_dict_equal") is True
        and report.get("core_gates_passed") is True
        and (detail.get("complete") is True)
        and gates
        and all((g.get("passed") is True for g in gates))
        and (detail.get("graph_replays", 0) > 0)
        and (not detail.get("graph_fallback"))
        and isinstance(report.get("peak_allocated_bytes"), int)
        and (0 <= report["peak_allocated_bytes"] < MAXIMUM_PEAK_BYTES)
        and _positive(report.get("original_seconds"))
        and _positive(report.get("seconds"))
    ):
        return False
    speed = report["original_seconds"] / report["seconds"]
    required = report.get("required_future_batches")
    remaining = report.get("remaining_batches")
    return bool(
        speed <= 1.1
        or (type(required) is int and type(remaining) is int and (remaining < required))
    )


def _exclusive_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


class AttemptBudgetMixin:

    def single_performance_path(self, rows):
        return self.shadow_path.with_name(
            self.shadow_path.stem
            + f".ck{self.checkpoint_sha[:16]}.n{rows}.performance_rejected.json"
        )

    def pair_pattern_attempt_path(self, shapes):
        return self.shadow_path.with_name(
            self.shadow_path.stem
            + f".ck{self.checkpoint_sha[:16]}.pair_pattern.n{shapes[0][0]}.n{shapes[1][0]}.attempt.json"
        )

    def _single_rejected(self, rows):
        rejected = self.single_performance_path(rows).exists()
        if rejected:
            for shape, child in self.children.items():
                if shape[0] == rows:
                    child.enabled = False
        return rejected

    @property
    def attempted(self):
        if self._shape is not None and self._single_rejected(self._shape[0]):
            return True
        return super().attempted

    def _select(self, shape):
        if self._single_rejected(shape[0]):
            return self._original
        return super()._select(shape)

    def _individual(self, shape):
        if self._single_rejected(shape[0]):
            return None
        return super()._individual(shape)

    def _claim(self, shapes):
        nA, nB = (shapes[0][0], shapes[1][0])
        patterns = (
            self.shadow_path.stem
            + f".ck{self.checkpoint_sha[:16]}.pair.n{nA}.w*.n{nB}.w*.attempt.json",
            self.shadow_path.stem + f".pair.n{nA}.w*.n{nB}.w*.attempt.json",
        )
        if any(
            (next(self.shadow_path.parent.glob(pattern), None) is not None for pattern in patterns)
        ):
            return False
        path = self.pair_pattern_attempt_path(shapes)
        if not _exclusive_json(
            path,
            dict(
                UTC=utc(),
                version=VERSION,
                checkpoint_sha256=self.checkpoint_sha,
                ordered_row_counts=[nA, nB],
                original_qualified_shapes=[list(s) for s in shapes],
                policy="At most one overlap shadow per checkpoint/panel/rank/ordered row-count pattern; never retry after interruption.",
            ),
        ):
            return False
        return super()._claim(shapes)

    def qualify(self, cases, original, *, original_fsynced=False, remaining_batches=0):
        if not original_fsynced:
            raise ValueError("Fsync the ORIGINAL scientific rows before qualification.")
        if (
            self._parameter_signature is not None
            and parameters(self.actor.model) != self._parameter_signature
        ):
            self._disable("checkpoint_parameters_changed_before_qualification")
            raise RuntimeError(
                "Checkpoint parameters changed after the original draw; qualification is forbidden."
            )
        if self._shape is not None and self._single_rejected(self._shape[0]):
            return None
        report = super().qualify(
            cases, original, original_fsynced=True, remaining_batches=remaining_batches
        )
        if single_performance_rejection(report):
            n = self._shape[0]
            _exclusive_json(
                self.single_performance_path(n),
                dict(
                    UTC=utc(),
                    version=VERSION,
                    checkpoint_sha256=self.checkpoint_sha,
                    rows=n,
                    attempted_shape=list(self._shape),
                    native_shadow_path=str(self._current.shadow_path),
                    reason="Complete native shadow passed all numerical/whole-answer/core gates but failed speed or payback.",
                    original_seconds=report["original_seconds"],
                    shadow_seconds=report["seconds"],
                    speedup=report["original_seconds"] / report["seconds"],
                    remaining_batches=report.get("remaining_batches"),
                    required_future_batches=report.get("required_future_batches"),
                    future_policy="Original HF scientific generation for this n; no further shadows.",
                    extra_outputs_scored=False,
                ),
            )
            self._single_rejected(n)
        return report

    def attempt_budget_receipt(self):
        return dict(
            version=VERSION,
            pair_policy="One persistent O_EXCL opportunity per ordered (nA,nB), after original eligibility checks; older shape claims count.",
            single_policy="Persistent n-level no-retry only for complete numerically accepted speed/payback rejection; original HF thereafter.",
            unchanged="All original parameter, fsync, full answer, logits/KV, finite, memory, scientific return, fallback and scoring gates.",
        )


def bounded_router_class(original_class):
    if issubclass(original_class, AttemptBudgetMixin):
        raise ValueError("The router already has an attempt budget.")

    class BoundedRouter(AttemptBudgetMixin, original_class):
        pass

    BoundedRouter.__name__ = "Budgeted" + original_class.__name__
    return BoundedRouter
