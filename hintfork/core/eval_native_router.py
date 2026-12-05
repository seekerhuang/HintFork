import json
import os
from pathlib import Path
from hintfork.io import utc
from .eval_native_engine import Engine as BaseEngine, parameters

VERSION_V2 = "checkpoint_panel_FP32_shape_envelopes_qualified_native_v2"
VERSION = VERSION_V2


class Router:

    def __init__(self, actor, checkpoint_sha, shadow_path):
        self.actor, self.checkpoint_sha, self.shadow_path = (
            actor,
            checkpoint_sha,
            Path(shadow_path),
        )
        self.disabled_path = self.shadow_path.with_suffix(".disabled.json")
        self.children = {}
        self._original = BaseEngine(
            actor,
            checkpoint_sha,
            self.shadow_path.with_name(self.shadow_path.stem + ".original_only.jsonl"),
        )
        self._current = None
        self._shape = None
        self._parameter_signature = None
        self.disabled = self.closed = False
        self.last_execution = self.last_original = self.qualification = None
        self._refresh_disabled()

    @property
    def attempted(self):
        return bool(
            self.closed
            or self.disabled
            or (self._current is not None and (self._current.enabled or self._current.attempted))
        )

    @property
    def enabled(self):
        return (
            not self.disabled
            and (not self.closed)
            and any((e.enabled for e in self.children.values()))
        )

    def _refresh_disabled(self):
        if self.disabled_path.exists():
            self.disabled = True
            for child in self.children.values():
                child.enabled = False
        return self.disabled

    def _disable(self, reason, *, child=None, detail=None):
        self.disabled = True
        for engine in self.children.values():
            engine.enabled = False
        record = dict(
            UTC=utc(),
            version=VERSION_V2,
            checkpoint_sha256=self.checkpoint_sha,
            reason=reason,
            shape=list(self._shape) if self._shape is not None else None,
            child_shadow_path=str(child.shadow_path) if child is not None else None,
            detail=detail,
            future_decoding="original HF only",
            extra_outputs_scored=False,
        )
        self.disabled_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.disabled_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        except FileExistsError:
            return
        with os.fdopen(descriptor, "w") as stream:
            json.dump(record, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _child(self, shape):
        if shape not in self.children:
            n, width = shape
            path = self.shadow_path.with_name(self.shadow_path.stem + f".n{n}.w{width}.jsonl")
            self.children[shape] = BaseEngine(self.actor, self.checkpoint_sha, path)
        return self.children[shape]

    def _select(self, shape):
        signature = parameters(self.actor.model)
        candidates = [
            (engine.calibrated["width"], key, engine)
            for key, engine in self.children.items()
            if engine.enabled
            and engine.calibrated["rows"] == shape[0]
            and (engine.calibrated["width"] >= shape[1])
            and (engine.calibrated["parameters"] == signature)
        ]
        if candidates:
            return min(candidates, key=lambda item: (item[0], item[1]))[2]
        return self._child(shape)

    def _resolve_shape(self, cases, width):
        if not cases:
            raise ValueError("Evaluation batches must contain cases.")
        if width is None:
            prepared = self.actor.prepare(cases, evaluation=True, on_device=False)
            rows, width = map(int, prepared["input_ids"].shape)
            del prepared
            if rows != len(cases):
                raise ValueError("Evaluation router requires n=1 for every case.")
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width must be the positive integer physical input width.")
        return (len(cases), width)

    def _execution(self, child, shape):
        result = dict(child.last_execution or {})
        result.update(
            router_version=VERSION_V2,
            actual_shape=list(shape),
            child_shadow_path=str(child.shadow_path),
            router_disabled=self.disabled,
            certificate_shape=(
                [child.calibrated["rows"], child.calibrated["width"]]
                if child.calibrated is not None
                else None
            ),
        )
        return result

    def generate(self, cases, return_fence=None, width=None):
        if self.closed:
            raise RuntimeError("Evaluation router is closed.")
        shape = self._resolve_shape(cases, width)
        self._shape = shape
        signature = parameters(self.actor.model)
        if self._parameter_signature is None:
            self._parameter_signature = signature
        elif signature != self._parameter_signature:
            self._disable("checkpoint_parameters_changed")
            raise RuntimeError(
                "Checkpoint parameters changed during this evaluation panel; generation is forbidden."
            )
        child = self._original if self._refresh_disabled() else self._select(shape)
        was_enabled = child.enabled
        try:
            answer = child.generate(cases, return_fence=return_fence)
        except Exception as error:
            self._current = child
            self.last_execution = self._execution(child, shape)
            self._disable(
                "generation_exception",
                child=child,
                detail=dict(error_type=type(error).__name__, error=str(error)),
            )
            raise
        actual_shape = (len(answer), max((len(row["prompt_ids"]) for row in answer)))
        if actual_shape[0] != len(cases):
            self._disable("returned_row_count_mismatch", child=child)
            raise RuntimeError("Evaluation decoder changed the physical batch row count.")
        if was_enabled and (not child.enabled):
            self._disable("qualified_child_disabled_during_generation", child=child)
        if not self.disabled and (not child.last_execution["optimized"]):
            selected = self._select(actual_shape)
            if selected is not child:
                selected.last_original = child.last_original
                selected.last_execution = child.last_execution
                child = selected
        self._shape, self._current = (actual_shape, child)
        self.last_execution = self._execution(child, actual_shape)
        self.last_original = child.last_original
        return answer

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
        if self.closed or self._refresh_disabled():
            return self.qualification
        child = self._current
        if child is None:
            raise ValueError("Generate the original physical batch before qualification.")
        if child.enabled or child.attempted:
            return child.qualification
        try:
            report = child.qualify(
                cases, original, original_fsynced=True, remaining_batches=remaining_batches
            )
        except Exception as error:
            self._disable(
                "qualification_exception",
                child=child,
                detail=dict(error_type=type(error).__name__, error=str(error)),
            )
            raise
        self.qualification = report
        self.last_execution = self._execution(child, self._shape)
        if report is not None:
            detail = report.get("native_report") or {}
            if (
                "error_type" in report
                or report.get("full_answer_dict_equal") is False
                or report.get("core_gates_passed") is False
                or detail.get("graph_fallback")
                or (detail.get("complete") is False)
            ):
                self._disable(
                    "qualification_rejected_for_numerical_or_runtime_failure",
                    child=child,
                    detail={
                        key: report.get(key)
                        for key in (
                            "error_type",
                            "error",
                            "full_answer_dict_equal",
                            "core_gates_passed",
                        )
                    },
                )
                self.last_execution["router_disabled"] = True
        return report

    def close(self):
        self.closed = True
        self._original.close()
        for child in self.children.values():
            child.close()


Engine = Router
