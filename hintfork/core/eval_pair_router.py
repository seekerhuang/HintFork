from collections import deque
import hashlib
import json
import math
import os
import time
import traceback
import torch
from hintfork.io import utc
from .eval_native_router import Router as SingleRouter, parameters
from . import eval_overlap as overlap

VERSION_V3 = "checkpoint_panel_FP32_individually_qualified_pair_overlap_v3"
VERSION = VERSION_V3
MINIMUM_REMAINING_PAIRS = 8
MINIMUM_SERIAL_PAIR_SECONDS = 10.0
MAXIMUM_PEAK_BYTES = 64 * 2**30


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def _positive(value):
    return (
        isinstance(value, (int, float))
        and (not isinstance(value, bool))
        and math.isfinite(value)
        and (value > 0)
    )


class Router(SingleRouter):

    def __init__(self, actor, checkpoint_sha, shadow_path):
        super().__init__(actor, checkpoint_sha, shadow_path)
        self.pair_certificates = {}
        self.pair_attempts = {}
        self.pair_qualification = None
        self.pair_journal_path = self.shadow_path.with_suffix(".pairs.jsonl")
        self._serial_receipts = deque(maxlen=2)
        self._serial_sequence = 0
        self._last_pair_rows = None

    def _same_parameters(self):
        if (
            self._parameter_signature is not None
            and parameters(self.actor.model) != self._parameter_signature
        ):
            self._disable("pair_checkpoint_parameters_changed")
            raise RuntimeError(
                "Checkpoint parameters changed; pair generation/qualification is forbidden."
            )

    def _journal_pair(self, record):
        self.pair_journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.pair_journal_path.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def generate(self, cases, return_fence=None, width=None):
        result = super().generate(cases, return_fence=return_fence, width=width)
        self._serial_sequence += 1
        execution = dict(self.last_execution)
        receipt = dict(
            sequence=self._serial_sequence,
            case_ids=[c["case_id"] for c in cases],
            responses_sha256=digest(result),
            execution_sha256=digest(execution),
            checkpoint_sha256=self.checkpoint_sha,
        )
        token = digest(receipt)
        self._serial_receipts.append((token, receipt))
        self.last_execution = dict(
            execution, pair_serial_receipt=token, pair_router_version=VERSION_V3
        )
        return result

    def _batches(self, cases_batches, widths):
        if (
            len(cases_batches) != 2
            or len(widths) != 2
            or any((not batch for batch in cases_batches))
        ):
            raise ValueError("Exactly two nonempty original physical batches are required.")
        ids = [c["case_id"] for batch in cases_batches for c in batch]
        if len(ids) != len(set(ids)):
            raise ValueError("Physical pair case IDs must be unique.")
        return tuple(
            (self._resolve_shape(batch, width) for batch, width in zip(cases_batches, widths))
        )

    def _individual(self, shape):
        signature = parameters(self.actor.model)
        values = [
            engine
            for engine in self.children.values()
            if engine.enabled
            and engine.calibrated is not None
            and (engine.calibrated["rows"] == shape[0])
            and (engine.calibrated["width"] >= shape[1])
            and (engine.calibrated["parameters"] == signature)
        ]
        return min(values, key=lambda e: e.calibrated["width"]) if values else None

    def _pair_certificate(self, shapes):
        values = [
            (key, certificate)
            for key, certificate in self.pair_certificates.items()
            if certificate["parameters"] == parameters(self.actor.model)
            and all(
                (
                    tested[0] == actual[0] and tested[1] >= actual[1]
                    for tested, actual in zip(key, shapes)
                )
            )
        ]
        return (
            min(values, key=lambda item: (sum((w for _, w in item[0])), item[0]))
            if values
            else None
        )

    def can_pair(self, casesA, widthA, casesB, widthB):
        self._same_parameters()
        if self.closed or self._refresh_disabled():
            return False
        shapes = self._batches([casesA, casesB], [widthA, widthB])
        return bool(
            all((self._individual(shape) is not None for shape in shapes))
            and self._pair_certificate(shapes) is not None
        )

    def pair_attempt_path(self, shapes):
        suffix = ".".join((f"n{n}.w{width}" for n, width in shapes))
        return self.shadow_path.with_name(
            self.shadow_path.stem + f".ck{self.checkpoint_sha[:16]}.pair.{suffix}.attempt.json"
        )

    def _claim(self, shapes):
        path = self.pair_attempt_path(shapes)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        except FileExistsError:
            return False
        with os.fdopen(descriptor, "w") as stream:
            json.dump(
                dict(
                    UTC=utc(),
                    version=VERSION_V3,
                    checkpoint_sha256=self.checkpoint_sha,
                    ordered_physical_shapes=shapes,
                    scientific_originals_already_fsynced=True,
                    policy="One pair qualification attempt per checkpoint/panel/rank/ordered shape; never retry after interruption.",
                ),
                stream,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return True

    def _validate_serial_receipts(
        self, cases_batches, widths, original_batches, original_executions
    ):
        if len(original_batches) != 2 or len(original_executions) != 2:
            raise ValueError(
                "Supply both complete original batches and their scientific execution receipts."
            )
        remembered = dict(self._serial_receipts)
        for cases, width, rows, execution in zip(
            cases_batches, widths, original_batches, original_executions
        ):
            raw = {
                k: v
                for k, v in execution.items()
                if k not in ("pair_serial_receipt", "pair_router_version")
            }
            token = execution.get("pair_serial_receipt")
            receipt = remembered.get(token)
            if (
                receipt is None
                or receipt["case_ids"] != [c["case_id"] for c in cases]
                or receipt["responses_sha256"] != digest(rows)
                or (receipt["execution_sha256"] != digest(raw))
            ):
                raise ValueError(
                    "Pair qualification requires the actual last two unchanged scientific call receipts."
                )
            if (
                not execution.get("optimized")
                or [r["case_id"] for r in rows] != receipt["case_ids"]
                or len(rows) != len(cases)
                or (max((len(r["prompt_ids"]) for r in rows)) != width)
            ):
                raise ValueError(
                    "Both scientific calls must be native-optimized and match their actual physical shapes."
                )
            if not _positive(execution.get("seconds")):
                raise ValueError("Complete measured scientific-call times are required.")

    def _draw_overlap(self, cases_batches, widths, return_fence=None):
        cuda = self.actor.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.actor.device)
            torch.cuda.reset_peak_memory_stats(self.actor.device)
        began = time.monotonic()
        self._last_pair_rows = None
        self.actor._last_eval_overlap_report = None
        try:
            for cases, width in zip(cases_batches, widths):
                prepared = self.actor.prepare(cases, evaluation=True, on_device=False)
                actual = tuple(map(int, prepared["input_ids"].shape))
                del prepared
                if actual != (len(cases), width):
                    raise ValueError("Pair width hint differs from actual physical inputs.")
            rows = overlap.generate(
                self.actor,
                cases_batches,
                return_fence=return_fence,
                concurrent_groups=2,
                options=dict(max_batch_rows=32, max_prefill_tokens=32768),
            )
            self._last_pair_rows = rows
            if cuda:
                torch.cuda.synchronize(self.actor.device)
            return rows
        finally:
            self.last_execution = dict(
                UTC=utc(),
                router_version=VERSION_V3,
                optimized=True,
                pair_optimized=True,
                seconds=time.monotonic() - began,
                ordered_physical_shapes=[
                    list(shape) for shape in zip(map(len, cases_batches), widths)
                ],
                peak_allocated_bytes=(
                    torch.cuda.max_memory_allocated(self.actor.device) if cuda else 0
                ),
                overlap_report=getattr(self.actor, "_last_eval_overlap_report", None),
            )

    def _native_pair_gate(self, detail, shapes):
        if not isinstance(detail, dict) or not detail.get("complete"):
            return False
        physical = detail.get("physical_reports", [])
        if len(physical) != 2 or {r.get("index") for r in physical} != {0, 1}:
            return False
        for row in physical:
            index = row["index"]
            gates = row.get("qualifications", [])
            if (
                (row.get("physical_rows"), row.get("prompt_width")) != shapes[index]
                or not gates
                or (not all((g.get("passed") for g in gates)))
                or row.get("graph_fallback")
            ):
                return False
        return (
            detail.get("maximum_live_groups") == 2
            and detail.get("requested_concurrent_groups") == 2
        )

    def qualify_pair(
        self,
        cases_batches,
        widths,
        original_batches,
        original_executions,
        *,
        original_fsynced=False,
        remaining_pairs=0,
    ):
        if not original_fsynced:
            raise ValueError("Fsync BOTH scientific original batches before pair qualification.")
        self._same_parameters()
        if self.closed or self._refresh_disabled():
            return None
        shapes = self._batches(cases_batches, widths)
        covering = self._pair_certificate(shapes)
        if covering is not None:
            return covering[1]["receipt"]
        if remaining_pairs < MINIMUM_REMAINING_PAIRS:
            return None
        if len(original_executions) != 2 or not all(
            (_positive(e.get("seconds")) for e in original_executions)
        ):
            raise ValueError("Two measured original execution receipts are required.")
        original_seconds = sum((e["seconds"] for e in original_executions))
        if original_seconds < MINIMUM_SERIAL_PAIR_SECONDS:
            return None
        if not all((self._individual(shape) is not None for shape in shapes)):
            return None
        self._validate_serial_receipts(cases_batches, widths, original_batches, original_executions)
        if shapes in self.pair_attempts:
            return self.pair_attempts[shapes]
        if not self._claim(shapes):
            self.pair_attempts[shapes] = None
            return None
        report = dict(
            UTC=utc(),
            version=VERSION_V3,
            checkpoint_sha256=self.checkpoint_sha,
            ordered_physical_shapes=[list(shape) for shape in shapes],
            original_fsynced=True,
            original_seconds=original_seconds,
            remaining_pairs=remaining_pairs,
            enabled=False,
            extra_outputs_scored=False,
            shadow_batches=None,
            extra_generated_answers=0,
        )
        try:
            shadow = self._draw_overlap(cases_batches, widths)
            report.update(
                self.last_execution,
                shadow_batches=shadow,
                extra_generated_answers=sum(map(len, shadow)),
            )
            exact = shadow == original_batches
            gate = self._native_pair_gate(report["overlap_report"], shapes)
            saving = original_seconds - report["seconds"]
            speedup = original_seconds / report["seconds"] if report["seconds"] > 0 else None
            break_even = math.floor(report["seconds"] / saving) + 1 if saving > 0 else None
            enabled = bool(
                exact
                and gate
                and (report["peak_allocated_bytes"] < MAXIMUM_PEAK_BYTES)
                and (speedup is not None)
                and (speedup > 1.1)
                and (break_even is not None)
                and (remaining_pairs >= 2 * break_even)
            )
            report.update(
                enabled=enabled,
                whole_answer_dicts_equal=exact,
                native_pair_gates_passed=gate,
                private_live_KV_assertions_executed=(report["overlap_report"] or {}).get(
                    "maximum_live_groups"
                )
                == 2,
                speedup=speedup,
                equal_pair_break_even=break_even,
                required_future_pairs=None if break_even is None else 2 * break_even,
                extra_calibration_seconds=report["seconds"],
            )
            if not exact or not gate:
                self._disable(
                    "pair_qualification_numerical_or_runtime_failure",
                    detail=dict(whole_answer_dicts_equal=exact, native_pair_gates_passed=gate),
                )
            elif enabled:
                self.pair_certificates[shapes] = dict(
                    parameters=parameters(self.actor.model), receipt=report
                )
        except Exception as error:
            self._disable(
                "pair_qualification_exception",
                detail=dict(error_type=type(error).__name__, error=str(error)),
            )
            report.update(
                error_type=type(error).__name__,
                error=str(error),
                traceback=traceback.format_exc(),
                execution=self.last_execution,
                shadow_batches=self._last_pair_rows,
                extra_generated_answers=(
                    sum(map(len, self._last_pair_rows)) if self._last_pair_rows else 0
                ),
            )
        self.pair_attempts[shapes] = self.pair_qualification = report
        self._journal_pair(report)
        return report

    def generate_pair(self, cases_batches, widths, return_fence=None):
        began = time.monotonic()
        self._same_parameters()
        shapes = self._batches(cases_batches, widths)
        if not self.can_pair(cases_batches[0], widths[0], cases_batches[1], widths[1]):
            raise ValueError(
                "Both individual certificates and a matching qualified pair are required."
            )
        returned = False

        def fence(case_ids):
            nonlocal returned
            returned = True
            if return_fence is not None:
                return_fence(case_ids)

        try:
            answer = self._draw_overlap(cases_batches, widths, fence)
        except Exception as error:
            failed_execution = dict(self.last_execution)
            self._disable(
                "pair_production_exception",
                detail=dict(error_type=type(error).__name__, error=str(error)),
            )
            self._journal_pair(
                dict(
                    UTC=utc(),
                    version=VERSION_V3,
                    event="production_error",
                    checkpoint_sha256=self.checkpoint_sha,
                    returned=returned,
                    error=str(error),
                    execution=self.last_execution,
                    returned_batches=self._last_pair_rows,
                )
            )
            if returned:
                raise
            answer = []
            executions = []
            try:
                for cases, width in zip(cases_batches, widths):
                    answer.append(super().generate(cases, width=width))
                    executions.append(dict(self.last_execution))
            except Exception:
                self._journal_pair(
                    dict(
                        UTC=utc(),
                        version=VERSION_V3,
                        event="sequential_fallback_error",
                        completed_batches=answer,
                        execution=self.last_execution,
                        extra_outputs_scored=False,
                    )
                )
                raise
            self.last_execution = dict(
                router_version=VERSION_V3,
                optimized=False,
                pair_optimized=False,
                pair_fallback=True,
                seconds=time.monotonic() - began,
                peak_allocated_bytes=max(
                    (e.get("peak_allocated_bytes", 0) for e in [failed_execution] + executions)
                ),
                failed_pair_execution=failed_execution,
                scientific_executions=executions,
            )
            fence([c["case_id"] for batch in cases_batches for c in batch])
            self.last_execution["seconds"] = time.monotonic() - began
            return answer
        if not self._native_pair_gate(self.last_execution["overlap_report"], shapes):
            self._disable("pair_production_core_gate_rejected")
        if self.last_execution["peak_allocated_bytes"] >= MAXIMUM_PEAK_BYTES:
            self._disable("pair_production_memory_envelope_exceeded")
        self.last_execution["seconds"] = time.monotonic() - began
        return answer

    def close(self):
        self.pair_certificates.clear()
        super().close()


PairRouter = Router
