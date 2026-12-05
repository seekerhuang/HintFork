from contextvars import ContextVar
from types import MethodType
import torch
from hintfork.core import decode_backend as decode
from hintfork.core.exact_lora_epilogue import fused_add_, supported_outputs
from hintfork.lora import OwnedLinear

VERSION = "original_FP32_LoRA_base_adapter_graph_fork_join_v1"
PRIMARY_SOURCE = "https://github.com/vllm-project/vllm/blob/main/vllm/lora/layers/base_linear.py"
_ACTIVE = ContextVar("candidate_lora_dual_stream_actor", default=None)


class Installation:

    def __init__(self, actor, minimum_rows=32):
        if type(minimum_rows) is not int or minimum_rows < 1:
            raise ValueError("minimum_rows must be a positive integer.")
        if getattr(actor, "_lora_dual_stream_candidate", False):
            raise RuntimeError("The dual-stream LoRA candidate is already installed.")
        self.actor, self.minimum_rows = (actor, minimum_rows)
        self.contexts, self.patches = ({}, [])
        self.host_candidate_calls = self.host_delegated_calls = 0
        self.original_body = decode.DecodeState.body_logits
        original_body = self.original_body

        def body(state):
            enabled = (
                state.actor is actor
                and state.folded
                and (state.rows >= minimum_rows)
                and (not torch.is_grad_enabled())
            )
            token = _ACTIVE.set(self if enabled else None)
            try:
                return original_body(state)
            finally:
                _ACTIVE.reset(token)

        self.installed_body = body
        targets = [module for module in actor.model.modules() if isinstance(module, OwnedLinear)]
        if not targets:
            raise ValueError("No original OwnedLinear modules were found.")
        for module in targets:
            original = module.forward
            had_local, prior_local = ("forward" in module.__dict__, module.__dict__.get("forward"))

            def forward(current, x, *args, _original=original, **kwargs):
                if (
                    _ACTIVE.get() is not self
                    or torch.is_grad_enabled()
                    or current.disable_adapters
                    or (x.device.type != "cuda")
                    or (x.dtype != torch.bfloat16)
                    or (not x.is_contiguous())
                    or (current.scaling.get("default") != 2.0)
                    or (type(current.base_layer) is not torch.nn.Linear)
                ):
                    self.host_delegated_calls += 1
                    return _original(x, *args, **kwargs)
                assert not current.merged and current.active_adapters == ["default"]
                assert not current.use_dora.get("default", False)
                self.host_candidate_calls += 1
                main = torch.cuda.current_stream(x.device)
                key = (x.device.index, main.cuda_stream)
                if key not in self.contexts:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "Warm the private auxiliary stream before graph capture."
                        )
                    self.contexts[key] = (torch.cuda.Stream(device=x.device), {})
                auxiliary, events = self.contexts[key]
                if id(current) not in events:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Warm per-layer fork/join events before graph capture.")
                    events[id(current)] = (torch.cuda.Event(), torch.cuda.Event())
                ready, done = events[id(current)]
                ready.record(main)
                y = current.base_layer(x, *args, **kwargs)
                try:
                    with torch.cuda.stream(auxiliary):
                        try:
                            auxiliary.wait_event(ready)
                            x.record_stream(auxiliary)
                            with torch.autocast(device_type=x.device.type, enabled=False):
                                raw_delta = current.lora_B["default"](
                                    current.lora_A["default"](x.float())
                                )
                        finally:
                            done.record(auxiliary)
                finally:
                    main.wait_event(done)
                raw_delta.record_stream(main)
                if not supported_outputs(y, raw_delta):
                    raise RuntimeError(
                        "The dual-stream projection output layout was not qualified."
                    )
                return fused_add_(y, raw_delta)

            installed = MethodType(forward, module)
            module.forward = installed
            self.patches.append((module, had_local, prior_local, installed))
        actor._lora_dual_stream_candidate = True
        decode.DecodeState.body_logits = body
        self.removed = False

    def receipt(self):
        return dict(
            version=VERSION,
            minimum_rows=self.minimum_rows,
            host_candidate_calls_including_capture=self.host_candidate_calls,
            host_delegated_calls=self.host_delegated_calls,
            private_main_stream_contexts=len(self.contexts),
            modules=len(self.patches),
            primary_source=PRIMARY_SOURCE,
            unchanged="Base and A/B modules, dimensions, FP32 adapter GEMMs, scale 2, both BF16 roundings; prefill, teacher, full native baseline, all grad-enabled paths, parameters, sampler and RNG",
            scope="This actor folded one-token DecodeState only; auxiliary stream and per-layer events are private to each main stream",
            memory_lifetime="Producer/consumer record_stream plus explicit input fork and output join; synchronize before removal",
        )

    def remove(self):
        if self.removed:
            return
        if decode.DecodeState.body_logits is not self.installed_body:
            raise RuntimeError("Remove later body wrappers before the dual-stream candidate.")
        for module, _, _, installed in self.patches:
            if module.forward is not installed:
                raise RuntimeError(
                    "Remove later projection wrappers before the dual-stream candidate."
                )
        try:
            for device in {device for device, _ in self.contexts}:
                torch.cuda.synchronize(device)
        finally:
            decode.DecodeState.body_logits = self.original_body
            for module, had_local, prior_local, _ in reversed(self.patches):
                if had_local:
                    module.forward = prior_local
                else:
                    del module.forward
            del self.actor._lora_dual_stream_candidate
            self.removed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.remove()


def install(actor, minimum_rows=32):
    return Installation(actor, minimum_rows)
