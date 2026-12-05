from contextvars import ContextVar
import weakref
import torch
from hintfork.core import decode_backend as decode
from hintfork.core import decode_attention as attention

VERSION = "fixed_GEMM_rows_packed_CUTLASS_absorbed_EOS_attention_v1"
_ACTIVE = ContextVar("candidate_packed_EOS_attention_context", default=None)
_FLAG = "_candidate_eos_attention_force_full"


def packed_views(query, key, value, bias_storage):
    batch, heads, length_q, dim = query.shape
    kv_heads, width = key.shape[1:3]
    if length_q != 1 or heads % kv_heads or key.shape != value.shape:
        raise ValueError("Expected one-token GQA with equal key/value dimensions.")
    groups, folded_rows = (heads // kv_heads, batch * kv_heads)
    if key.stride(-1) != 1 or key.stride(-2) != dim or key.stride(1) % dim:
        raise ValueError("The key cache must retain its original contiguous physical rows.")
    capacity = key.stride(1) // dim
    if (
        capacity < width
        or key.stride(0) != kv_heads * capacity * dim
        or value.stride() != key.stride()
        or (value.storage_offset() != 0)
        or (key.storage_offset() != 0)
    ):
        raise ValueError("Unsupported physical cache layout; do not repack or copy K/V.")
    pitch = (capacity + 7) // 8 * 8
    if bias_storage.shape != (folded_rows, pitch) or not bias_storage.is_contiguous():
        raise ValueError("The bias storage must contain one original physical cache row per group.")
    required_bytes = folded_rows * capacity * dim * key.element_size()
    if any((t.untyped_storage().nbytes() < required_bytes for t in (key, value))):
        raise ValueError("The full physical KV descriptor would exceed its underlying storage.")
    q = query.reshape(1, folded_rows, groups, dim)
    k = key.as_strided(
        (1, folded_rows * capacity, groups, dim), (folded_rows * capacity * dim, dim, 0, 1)
    )
    v = value.as_strided(k.shape, k.stride())
    bias = bias_storage.as_strided(
        (1, groups, folded_rows, folded_rows * capacity), (pitch, 0, 0, 1)
    )
    return (q, k, v, bias, capacity)


def live_step_gate(
    initial,
    baseline,
    observed,
    baseline_logits,
    candidate_logits,
    baseline_slots,
    candidate_slots,
    *,
    hidden=None,
    candidate_hidden=None,
):
    alive = initial[0][2]
    step = initial[0][0]
    names = ("step", "token", "alive", "valid", "output")
    pairs = [(name, a, b) for name, a, b in zip(names, baseline[0][:5], observed[0][:5])]
    pairs.append(("live.full_logits", baseline_logits[alive], candidate_logits[alive]))
    if hidden is not None and candidate_hidden is not None:
        pairs.append(("live.hidden", hidden[alive], candidate_hidden[alive]))
    for label, a, b in zip(("logprobs", "entropies"), baseline[0][5:], observed[0][5:]):
        include = alive[:, None] | (torch.arange(a.shape[1], device=a.device)[None, :] != step)
        pairs.append((label + ".science_and_unmodified", a[include], b[include]))
    pairs += [(f"cache_length.{i}", a, b) for i, (a, b) in enumerate(zip(baseline[1], observed[1]))]
    if len(baseline) == 3:
        pairs += [(f"RNG.{i}", a, b) for i, (a, b) in enumerate(zip(baseline[2], observed[2]))]
    for index, (expected, actual) in enumerate(zip(baseline_slots, candidate_slots)):
        for label, a, b in zip(("keys", "values"), expected, actual):
            pairs.append((f"live.KV.{index}.{label}", a[alive], b[alive]))
    checks = {name: torch.equal(a, b) for name, a, b in pairs}
    finite_flags = [
        torch.isfinite(t).all() for _, a, b in pairs for t in (a, b) if t.is_floating_point()
    ]
    finite_flags.append(torch.isfinite(candidate_logits).all())
    finite_flags += [torch.isfinite(t).all() for pair in candidate_slots for t in pair]
    finite = bool(torch.stack(finite_flags).all())
    count = int(alive.sum())
    return dict(
        version="original_all_row_gate_plus_explicit_absorbed_padding_gate_v1",
        passed=all(checks.values()) and finite,
        checks=checks,
        initially_live_rows=count,
        absorbed_padding_rows=alive.numel() - count,
        all_compared_finite=finite,
        excluded="Only already-absorbed padding: this step dead-row logits/hidden/KV/LP/entropy. Original fixed-row GEMMs and all-row full-attention gate retained.",
        original_all_row_gate_retained=True,
    )


class Installation:

    def __init__(self, actor, minimum_rows=32):
        if type(minimum_rows) is not int or minimum_rows < 1:
            raise ValueError("minimum_rows must be positive.")
        if getattr(actor, "_eos_attention_candidate", False):
            raise RuntimeError("EOS attention candidate already installed.")
        self.actor, self.minimum_rows = (actor, minimum_rows)
        self.original_body = decode.DecodeState.body_logits
        self.original_attention = attention.folded_decode
        self.original_capture = decode.PhysicalGroup.capture_if_needed
        self.original_qualify = decode.CapturedStep.qualify_and_commit
        self.states = weakref.WeakSet()
        self.devices = set()
        self.host_attention_calls = 0
        self.additional_gates = []

        def eligible(state):
            return (
                state.actor is actor
                and state.rows >= minimum_rows
                and (state.backend == "batched_icdf_v1")
                and (not state.all_forced)
                and (not state.all_greedy)
                and (not state.stoppers)
                and all(
                    (
                        not item.request.get("frozen")
                        and (not item.request.get("greedy"))
                        and (item.request.get("forced") is None)
                        and (not item.request.get("capture"))
                        and (not item.request.get("stop_at_assignment"))
                        for item in state.prepared
                    )
                )
                and (state.token.device.type == "cuda")
                and (not torch.is_grad_enabled())
            )

        self.eligible = eligible

        def body(state):
            enabled = eligible(state) and state.folded and hasattr(state, _FLAG)
            token = _ACTIVE.set(dict(state=state, shared=None, owner=self) if enabled else None)
            try:
                return self.original_body(state)
            finally:
                _ACTIVE.reset(token)

        def folded(query, key, value, mask, *, scale=None):
            context = _ACTIVE.get()
            if (
                context is None
                or context["owner"] is not self
                or (not attention.eligible(query, key, value, mask, dropout=0.0, is_causal=False))
            ):
                return self.original_attention(query, key, value, mask, scale=scale)
            state = context["state"]
            batch, heads, _, dim = query.shape
            kv_heads, width = key.shape[1:3]
            folded_rows = batch * kv_heads
            if context["shared"] is None:
                capacity = key.stride(1) // dim
                flag = getattr(state, _FLAG)
                use_original = state.alive | flag
                lengths = (
                    torch.where(use_original, width, 1).to(torch.int32).repeat_interleave(kv_heads)
                )
                pitch = (capacity + 7) // 8 * 8
                bias_storage = torch.full(
                    (folded_rows, pitch), float("-inf"), device=query.device, dtype=query.dtype
                )
                source = mask.expand(batch, kv_heads, 1, width).reshape(folded_rows, width)
                if source.dtype == torch.bool:
                    source = torch.where(source, 0.0, float("-inf")).to(query.dtype)
                elif source.dtype != query.dtype:
                    raise ValueError("Keep the original native attention bias precision.")
                bias_storage[:, :width].copy_(source)
                original_first = bias_storage[:, 0].clone()
                bias_storage[:, 0].copy_(
                    torch.where(use_original.repeat_interleave(kv_heads), original_first, 0.0)
                )
                cu_q = torch.arange(folded_rows + 1, device=query.device, dtype=torch.int32)
                cu_k = cu_q * capacity
                context["shared"] = (bias_storage, lengths, cu_q, cu_k)
            bias_storage, lengths, cu_q, cu_k = context["shared"]
            q, k, v, bias, capacity = packed_views(query, key, value, bias_storage)
            self.host_attention_calls += 1
            result = torch.ops.aten._efficient_attention_forward.default(
                q, k, v, bias, cu_q, cu_k, 1, width, 0.0, 0, False, scale=scale, seqlen_k=lengths
            )[0]
            return result.reshape(batch, heads, 1, dim)

        def capture(group):
            state = group.state
            enabled = eligible(state)
            if enabled:
                if not hasattr(state, _FLAG):
                    setattr(
                        state, _FLAG, torch.ones((), device=state.token.device, dtype=torch.bool)
                    )
                    self.states.add(state)
                    self.devices.add(state.token.device.index)
                getattr(state, _FLAG).fill_(True)
            try:
                return self.original_capture(group)
            finally:
                if enabled:
                    getattr(state, _FLAG).fill_(False)

        def qualify(entry, state, baseline, baseline_logits, baseline_slots, initial, **kwargs):
            gate = self.original_qualify(
                entry, state, baseline, baseline_logits, baseline_slots, initial, **kwargs
            )
            if not eligible(state) or not state.folded or (not gate["passed"]):
                return gate
            flag = getattr(state, _FLAG)
            try:
                state.restore(initial)
                flag.fill_(False)
                entry.stream.wait_stream(torch.cuda.current_stream(state.token.device))
                with torch.cuda.stream(entry.stream):
                    entry.graph.replay()
                torch.cuda.current_stream(state.token.device).wait_stream(entry.stream)
                torch.cuda.synchronize(state.token.device)
                observed = state.save()
                additional = live_step_gate(
                    initial,
                    baseline,
                    observed,
                    baseline_logits,
                    entry.logits,
                    baseline_slots,
                    state.written_slots(initial[1]),
                    hidden=kwargs.get("baseline_hidden"),
                    candidate_hidden=entry.hidden,
                )
                self.additional_gates.append(additional)
                gate = dict(gate, EOS_padding_attention_gate=additional)
                gate["passed"] = gate["passed"] and additional["passed"]
                gate["full_logits_bytes_equal_scope"] = (
                    "Original all-row full-attention mode; actual skipping mode is separately checked on all initially live rows."
                )
                gate["all_compared_finite"] = additional["all_compared_finite"]
                return gate
            finally:
                flag.fill_(True)
                state.restore(baseline)
                state.restore_slots(initial[1], baseline_slots)
                state.last_logits = baseline_logits
                if kwargs.get("baseline_hidden") is not None:
                    state.last_hidden = kwargs["baseline_hidden"]

        self.installed_body, self.installed_attention = (body, folded)
        self.installed_capture, self.installed_qualify = (capture, qualify)
        actor._eos_attention_candidate = True
        decode.DecodeState.body_logits = body
        attention.folded_decode = folded
        decode.PhysicalGroup.capture_if_needed = capture
        decode.CapturedStep.qualify_and_commit = qualify
        self.removed = False

    def receipt(self):
        return dict(
            version=VERSION,
            minimum_rows=self.minimum_rows,
            host_attention_calls_including_capture=self.host_attention_calls,
            additional_gates=len(self.additional_gates),
            mixed_alive_gates=sum((g["absorbed_padding_rows"] > 0 for g in self.additional_gates)),
            all_additional_gates_passed=all((g["passed"] for g in self.additional_gates)),
            original_all_row_native_gates_retained=True,
            scope="Only nonforced nongreedy student ICDF tails, no prefix stop; all original physical GEMM rows preserved",
            primary_source="https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h",
        )

    def remove(self):
        if self.removed:
            return
        expected = [
            (decode.DecodeState, "body_logits", self.installed_body),
            (attention, "folded_decode", self.installed_attention),
            (decode.PhysicalGroup, "capture_if_needed", self.installed_capture),
            (decode.CapturedStep, "qualify_and_commit", self.installed_qualify),
        ]
        if any((getattr(owner, name) is not method for owner, name, method in expected)):
            raise RuntimeError("Remove later wrappers before the EOS candidate.")
        try:
            for device in self.devices:
                torch.cuda.synchronize(device)
        finally:
            for state in self.states:
                if hasattr(state, _FLAG):
                    delattr(state, _FLAG)
            decode.DecodeState.body_logits = self.original_body
            attention.folded_decode = self.original_attention
            decode.PhysicalGroup.capture_if_needed = self.original_capture
            decode.CapturedStep.qualify_and_commit = self.original_qualify
            del self.actor._eos_attention_candidate
            self.removed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.remove()


def install(actor, minimum_rows=32):
    return Installation(actor, minimum_rows)
