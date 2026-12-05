import json
import math
import os
from pathlib import Path
import time
import traceback
import torch
from hintfork.io import utc
from . import eval_native_group as native

VERSION = "checkpoint_panel_FP32_existing_native_decoder_qualified_v1"


def parameters(model):
    return tuple(
        ((id(p), p.data_ptr(), p._version, p.dtype, tuple(p.shape)) for p in model.parameters())
    )


class Engine:

    def __init__(self, actor, checkpoint_sha, shadow_path):
        assert len(checkpoint_sha) == 64 and all((c in "0123456789abcdef" for c in checkpoint_sha))
        self.actor, self.checkpoint_sha, self.shadow_path = (
            actor,
            checkpoint_sha,
            Path(shadow_path),
        )
        self.attempt_path = self.shadow_path.with_suffix(".attempt.json")
        self.attempted = self.attempt_path.exists()
        self.enabled = self.closed = False
        self.calibrated = None
        self.last_execution = self.last_original = self.qualification = None
        self._last_draw_rows = None

    def journal(self, record):
        self.shadow_path.parent.mkdir(parents=True, exist_ok=True)
        with self.shadow_path.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def draw(self, cases, *, optimized, return_fence=None, envelope=None):
        cuda = self.actor.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.actor.device)
            torch.cuda.reset_peak_memory_stats(self.actor.device)
        began = time.monotonic()
        report = None
        self._last_draw_rows = None
        try:
            if optimized and envelope is not None:
                prepared = self.actor.prepare(cases, evaluation=True, on_device=False)
                width = int(prepared["input_ids"].shape[-1])
                del prepared
                optimized = width <= envelope["width"] and len(cases) == envelope["rows"]
            if optimized:
                answer = native.generate(
                    self.actor,
                    cases,
                    return_fence=return_fence,
                    options=dict(max_batch_rows=32, max_prefill_tokens=32768),
                )
                report = self.actor._last_eval_native_group_report
            else:
                body = self.actor.model.get_base_model().model
                if hasattr(body, "rope_deltas"):
                    body.rope_deltas = None
                answer = self.actor.generate(cases, evaluation=True, return_fence=return_fence)
            self._last_draw_rows = answer
            if cuda:
                torch.cuda.synchronize(self.actor.device)
            return answer
        finally:
            self.last_execution = dict(
                UTC=utc(),
                optimized=optimized,
                seconds=time.monotonic() - began,
                peak_allocated_bytes=(
                    torch.cuda.max_memory_allocated(self.actor.device) if cuda else 0
                ),
                native_report=report,
            )

    def generate(self, cases, return_fence=None):
        if self.closed:
            raise RuntimeError("Evaluation engine is closed.")
        optimized = bool(
            self.enabled
            and len(cases) == self.calibrated["rows"]
            and (parameters(self.actor.model) == self.calibrated["parameters"])
        )
        returned = False

        def fence(case_ids):
            nonlocal returned
            returned = True
            if return_fence is not None:
                return_fence(case_ids)

        try:
            answer = self.draw(
                cases,
                optimized=optimized,
                return_fence=fence,
                envelope=self.calibrated if optimized else None,
            )
        except Exception as error:
            if not optimized:
                raise
            self.enabled = False
            self.journal(
                dict(
                    event="production_error",
                    version=VERSION,
                    checkpoint_sha256=self.checkpoint_sha,
                    case_ids=[c["case_id"] for c in cases],
                    returned=returned,
                    error_type=type(error).__name__,
                    error=str(error),
                    returned_rows=self._last_draw_rows,
                    execution=self.last_execution,
                )
            )
            if returned:
                raise
            answer = self.draw(cases, optimized=False, return_fence=fence)
        report = self.last_execution["native_report"]
        if self.last_execution["optimized"] and (
            report.get("graph_fallback")
            or self.last_execution["peak_allocated_bytes"] >= 64 * 2**30
        ):
            self.enabled = False
        if not self.last_execution["optimized"]:
            self.last_original = dict(
                case_ids=[c["case_id"] for c in cases],
                rows=answer,
                seconds=self.last_execution["seconds"],
            )
        return answer

    def qualify(self, cases, original, *, original_fsynced=False, remaining_batches=0):
        if not original_fsynced:
            raise ValueError("Fsync the ORIGINAL scientific rows before qualification.")
        if self.attempted or self.closed:
            return self.qualification
        assert self.last_original is not None and original == self.last_original["rows"]
        assert [r["case_id"] for r in original] == [c["case_id"] for c in cases]
        if remaining_batches < 2:
            return None
        self.attempted = True
        self.attempt_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.attempt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        except FileExistsError:
            return None
        with os.fdopen(descriptor, "w") as stream:
            json.dump(
                dict(
                    UTC=utc(),
                    version=VERSION,
                    checkpoint_sha256=self.checkpoint_sha,
                    case_ids=[c["case_id"] for c in cases],
                    original_fsynced=True,
                    policy="One attempt; an interrupted process resumes original decoding, never repeats calibration.",
                ),
                stream,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        report = dict(
            version=VERSION,
            checkpoint_sha256=self.checkpoint_sha,
            original_seconds=self.last_original["seconds"],
            original_fsynced=True,
            extra_outputs_scored=False,
            shadow_rows=None,
            enabled=False,
        )
        try:
            shadow = self.draw(cases, optimized=True)
            report.update(shadow_rows=shadow, **self.last_execution)
            detail = report["native_report"]
            gates = detail.get("qualifications", [])
            exact = shadow == original
            gates_passed = bool(gates) and all((g["passed"] for g in gates))
            speedup = report["original_seconds"] / report["seconds"]
            saving = report["original_seconds"] - report["seconds"]
            break_even = math.floor(report["seconds"] / saving) + 1 if saving > 0 else None
            self.enabled = bool(
                exact
                and gates_passed
                and detail.get("complete")
                and (detail.get("graph_replays", 0) > 0)
                and (not detail.get("graph_fallback"))
                and (report["peak_allocated_bytes"] < 64 * 2**30)
                and (speedup > 1.1)
                and (break_even is not None)
                and (remaining_batches >= 2 * break_even)
            )
            if self.enabled:
                self.calibrated = dict(
                    rows=detail["physical_rows"],
                    width=detail["prompt_width"],
                    parameters=parameters(self.actor.model),
                )
            report.update(
                enabled=self.enabled,
                full_answer_dict_equal=exact,
                core_gates_passed=gates_passed,
                speedup=speedup,
                extra_calibration_seconds=report["seconds"],
                equal_batch_break_even=break_even,
                required_future_batches=None if break_even is None else 2 * break_even,
                remaining_batches=remaining_batches,
            )
        except Exception as error:
            self.enabled = False
            report.update(
                error_type=type(error).__name__,
                error=str(error),
                traceback=traceback.format_exc(),
                shadow_rows=self._last_draw_rows,
                execution=self.last_execution,
            )
        self.qualification = report
        self.journal(report)
        return report

    def close(self):
        self.enabled = False
        self.closed = True
