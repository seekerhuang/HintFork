import torch
from hintfork.core import decode_backend as decode

VERSION = "private_ICDF_prefix_first_stop_lookahead_v1"


def prefix_only(state):
    return (
        state.backend == "batched_icdf_v1"
        and state.incremental_prefix_stop
        and (not state.native_sampler_graph)
        and bool(state.prepared)
        and all(
            (
                item.n == 1
                and item.request.get("stop_at_assignment", False)
                and (not item.request.get("frozen", False))
                and (item.request.get("hint") is None)
                and (not item.request.get("greedy", False))
                and (item.request.get("forced") is None)
                and (not item.request.get("capture", False))
                for item in state.prepared
            )
        )
    )


def check_prefixes(state, physical_step, lookahead):
    if not state.prefix_checks_active:
        return
    start = state.host_prefix_step
    count = physical_step - start
    if not 1 <= count <= lookahead:
        raise RuntimeError("Prefix lookahead observed an invalid physical step interval.")
    state.prefix_host_reads += 1
    observed = (
        torch.cat(
            (
                state.output[:, start:physical_step].reshape(-1),
                state.alive.long(),
                state.valid.long().reshape(1),
            )
        )
        .detach()
        .cpu()
        .tolist()
    )
    token_count = state.rows * count
    alive = list(map(bool, observed[token_count : token_count + state.rows]))
    for lo, hi, item in state.groups:
        stopper = state.stoppers.get(item.index)
        if stopper is None or stopper.reason is not None or start >= item.request["limit"]:
            continue
        suffix = state.prefix_suffixes[item.index]
        for offset in range(min(count, item.request["limit"] - start)):
            suffix.append(observed[lo * count + offset])
            if stopper.observe_ids(suffix):
                state.alive[lo:hi] = False
                state.token[lo:hi] = state.pad
                alive[lo:hi] = [False] * (hi - lo)
                break
    state.host_prefix_step = physical_step
    state.host_prefix_valid = bool(observed[-1])
    state.host_prefix_done = not any(alive)
    state.host_prefix_alive = alive
    state.prefix_checks_active = any(
        (
            item.index in state.stoppers
            and state.stoppers[item.index].reason is None
            and (physical_step < item.request["limit"])
            for _, _, item in state.groups
        )
    )


class Installation:

    def __init__(self, actor, lookahead=8):
        if type(lookahead) is not int or not 1 <= lookahead <= 16:
            raise ValueError("Prefix lookahead must be an integer from1 through16.")
        if getattr(actor, "_prefix_lookahead_candidate", False):
            raise RuntimeError("Prefix lookahead candidate already installed.")
        self.actor, self.lookahead = (actor, lookahead)
        self.original_launch, self.original_check = (
            decode.PhysicalGroup.launch,
            decode.DecodeState.check_prefixes,
        )
        original_launch, original_check = (self.original_launch, self.original_check)
        self.lookahead_launches = self.prefix_graph_steps = self.host_observations = 0

        def check(state, physical_step):
            if state.actor is actor and prefix_only(state):
                active = state.prefix_checks_active
                result = check_prefixes(state, physical_step, lookahead)
                self.host_observations += int(active)
                return result
            return original_check(state, physical_step)

        def launch(group):
            group.observe_graph_disable()
            state = group.state
            if (
                group.actor is not actor
                or not prefix_only(state)
                or (not group.graph_enabled)
                or (not group.full_step)
                or (group.entry is None)
                or (not group.needs_prefix_check())
            ):
                return original_launch(group)
            count = min(
                lookahead, state.maximum - group.steps, group.bucket - state.width - group.steps + 1
            )
            if count <= 0:
                return
            group.stream.wait_stream(torch.cuda.current_stream(state.token.device))
            with torch.cuda.stream(group.stream):
                for _ in range(count):
                    group.entry.graph.replay()
                    group.steps += 1
            group.replays += count
            torch.cuda.current_stream(state.token.device).wait_stream(group.stream)
            state.check_prefixes(group.steps)
            self.lookahead_launches += 1
            self.prefix_graph_steps += count

        self.installed_launch, self.installed_check = (launch, check)
        decode.PhysicalGroup.launch = launch
        decode.DecodeState.check_prefixes = check
        actor._prefix_lookahead_candidate = True
        self.removed = False

    def receipt(self):
        return dict(
            version=VERSION,
            lookahead=self.lookahead,
            lookahead_launches=self.lookahead_launches,
            prefix_graph_steps=self.prefix_graph_steps,
            host_observations=self.host_observations,
            law="Original chronological PrefixStop; discard every token after first stop; private preallocated ICDF uniforms.",
            scope="Native n1 prefix-only full-step graph groups; all other calls delegate.",
            unchanged="Physical row layout, arithmetic, chosen prefix/LP/entropy/stop rule, teacher, E/F, tail sampling, loss and optimizer.",
            finite_scope="Unused speculative logits retain strict native finite checks; no silent fallback or nonfinite masking.",
        )

    def remove(self):
        if self.removed:
            return
        if (
            decode.PhysicalGroup.launch is not self.installed_launch
            or decode.DecodeState.check_prefixes is not self.installed_check
        ):
            raise RuntimeError("Remove later prefix/launch candidates before this installation.")
        decode.PhysicalGroup.launch = self.original_launch
        decode.DecodeState.check_prefixes = self.original_check
        del self.actor._prefix_lookahead_candidate
        self.removed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.remove()


def install(actor, lookahead=8):
    return Installation(actor, lookahead)
