import torch
from hintfork.core import decode_backend as decode

VERSION = "graphable_forced_C_raw_logits_v1"


def eligible(state):
    return (
        state.backend == "batched_icdf_v1"
        and state.all_forced
        and (not state.native_sampler_graph)
        and bool(state.prepared)
        and (state.maximum <= 32)
        and all(
            (
                item.n == 1
                and item.request.get("capture", False)
                and (item.request.get("forced") is not None)
                and (len(item.request["forced"]) == item.request["limit"])
                and (item.request.get("hint") is None)
                and (not item.request.get("stop_at_assignment", False))
                for item in state.prepared
            )
        )
    )


def prepare_state(state):
    vocabulary = state.hf.lm_head.weight.shape[0]
    device = state.token.device
    table = torch.full((state.rows, state.maximum), state.pad, device=device, dtype=torch.long)
    store = torch.empty((state.rows, state.maximum, vocabulary), device=device, dtype=torch.float32)
    for lo, hi, item in state.groups:
        table[lo, : item.request["limit"]] = torch.tensor(
            item.request["forced"], device=device, dtype=torch.long
        )
        state.raw[item.index] = [store[lo, position] for position in range(item.request["limit"])]
    state._forced_C_tokens, state._forced_C_raw = (table, store)


def select(state, logits, *, physical_step=None):
    scores = logits.to(copy=True, dtype=torch.float32)
    state.last_logits = scores
    z = scores.double()
    lp = z.log_softmax(-1)
    entropy = -(lp.exp() * lp).sum(-1) if state.record_entropy else None
    required = torch.cat([state.alive[lo:hi].any().expand(hi - lo) for lo, hi, _ in state.groups])
    state.valid.logical_and_((~required | torch.isfinite(scores).all(-1)).all())
    chosen = state._forced_C_tokens.gather(1, state.step.expand(state.rows, 1))[:, 0]
    state._forced_C_raw.index_copy_(1, state.step.reshape(1), scores[:, None, :])
    selected = lp.gather(1, chosen[:, None])[:, 0]
    state.token.copy_(torch.where(state.alive, chosen, state.pad))
    state.output.index_copy_(1, state.step.reshape(1), state.token[:, None])
    state.logprobs.index_copy_(1, state.step.reshape(1), selected[:, None])
    if state.record_entropy:
        state.entropies.index_copy_(1, state.step.reshape(1), entropy[:, None])
    ended = (chosen[:, None] == state.eos[None, :]).any(-1)
    state.alive.logical_and_(~ended & (state.step + 1 < state.remaining))
    state.step.add_(1)


class Installation:

    def __init__(self, actor):
        if getattr(actor, "_forced_plan_graph_candidate", False):
            raise RuntimeError("Forced-C graph candidate already installed.")
        self.actor = actor
        self.original_init = decode.DecodeState.__init__
        self.original_select = decode.DecodeState.select
        self.original_group_init = decode.PhysicalGroup.__init__
        self.original_capture = decode.PhysicalGroup.capture_if_needed
        original_init, original_select = (self.original_init, self.original_select)
        original_group_init, original_capture = (self.original_group_init, self.original_capture)
        self.forced_groups = self.graph_groups = self.raw_repairs = 0

        def initialize(state, actual_actor, *args, **kwargs):
            original_init(state, actual_actor, *args, **kwargs)
            if actual_actor is actor and eligible(state):
                prepare_state(state)
                self.forced_groups += 1

        def selection(state, logits, *, physical_step=None):
            if state.actor is actor and hasattr(state, "_forced_C_raw"):
                return select(state, logits, physical_step=physical_step)
            return original_select(state, logits, physical_step=physical_step)

        def group_init(group, *args, **kwargs):
            original_group_init(group, *args, **kwargs)
            if group.actor is actor and hasattr(group.state, "_forced_C_raw"):
                group.graph_enabled = bool(
                    group.stream is not None
                    and group.options["cuda_graphs"]
                    and (group.state.maximum >= 8)
                )
                group.full_step = True
                self.graph_groups += int(group.graph_enabled)

        def capture(group):
            before = group.steps
            result = original_capture(group)
            if (
                group.actor is actor
                and hasattr(group.state, "_forced_C_raw")
                and (group.steps > before)
            ):
                group.state._forced_C_raw[:, before, :].copy_(group.state.last_logits)
                self.raw_repairs += 1
            return result

        self.installed = (initialize, selection, group_init, capture)
        decode.DecodeState.__init__ = initialize
        decode.DecodeState.select = selection
        decode.PhysicalGroup.__init__ = group_init
        decode.PhysicalGroup.capture_if_needed = capture
        actor._forced_plan_graph_candidate = True
        self.removed = False

    def receipt(self):
        return dict(
            version=VERSION,
            forced_groups=self.forced_groups,
            graph_groups=self.graph_groups,
            native_raw_logit_repairs=self.raw_repairs,
            maximum_C_tokens=32,
            minimum_graph_C_tokens=8,
            scope="n1 forced+capture no-hint probes; ordinary student/teacher/tail paths delegate",
            unchanged="Body/head/FP32 logits, FP64 logsoftmax/entropy, forced C IDs, complete raw logits, event masses and departures",
            qualification="Original full-logit/KV/state gates plus committed raw slot restoration after every gate",
        )

    def remove(self):
        if self.removed:
            return
        current = (
            decode.DecodeState.__init__,
            decode.DecodeState.select,
            decode.PhysicalGroup.__init__,
            decode.PhysicalGroup.capture_if_needed,
        )
        if current != self.installed:
            raise RuntimeError("Remove later decoder candidates before this installation.")
        decode.DecodeState.__init__ = self.original_init
        decode.DecodeState.select = self.original_select
        decode.PhysicalGroup.__init__ = self.original_group_init
        decode.PhysicalGroup.capture_if_needed = self.original_capture
        del self.actor._forced_plan_graph_candidate
        self.removed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.remove()


def install(actor):
    return Installation(actor)
