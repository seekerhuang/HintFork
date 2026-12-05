from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import copy
import hashlib
import json
import time
import warnings
from types import MethodType
import torch

BACKENDS = ("legacy", "batched_multinomial_v1", "batched_icdf_v1")
DEFAULT_OPTIONS = dict(
    max_batch_rows=16,
    max_prefill_tokens=24576,
    concurrent_groups=2,
    cuda_graphs=True,
    graph_min_tokens=64,
    attention_window=512,
    decode_chunk=8,
    record_entropy=True,
    prefix_graphs=True,
    native_sampler_graph=False,
    greedy_graphs=True,
    short_graph_min_tokens=8,
    incremental_prefix_stop=True,
    defer_full_responses=True,
    mix_prefix_tail_batches=True,
    input_cache_bytes=512 * 1024**2,
    vision_cache_bytes=512 * 1024**2,
)


def row_seed(seed, sample_index):
    if sample_index == 0:
        return int(seed)
    text = f"B-private-row-icdf-v1|{int(seed)}|{int(sample_index)}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def inverse_cdf(scores, uniforms):
    probability = scores.double().softmax(-1)
    torch.cumsum(probability, -1, out=probability)
    total = probability[:, -1]
    query = torch.minimum(uniforms * total, torch.nextafter(total, torch.zeros_like(total)))
    chosen = torch.searchsorted(probability, query[:, None].contiguous(), right=True)[
        :, 0
    ].clamp_max(scores.shape[-1] - 1)
    return chosen


@dataclass
class PreparedRequest:
    index: int
    request: dict
    inputs: dict
    prompt: list
    visual: int
    visual_key: object

    @property
    def n(self):
        return self.request["n"]

    @property
    def width(self):
        return self.inputs["input_ids"].shape[-1]


def prepare_requests(actor, requests):
    prepared = []
    for index, original in enumerate(requests):
        request = dict(
            case=original["case"],
            prefix=list(original["prefix"]),
            seed=original["seed"],
            limit=original["limit"],
            n=1,
            hint=None,
            frozen=False,
            greedy=False,
            forced=None,
            capture=False,
            stop_at_assignment=False,
            after_character=-1,
            return_fence=None,
        )
        request.update(original)
        prefix = request["prefix"]
        assert prefix == list(prefix) and request["n"] >= 1
        assert not set(prefix).intersection(actor._eos()) and len(prefix) < 2048
        request["limit"] = min(request["limit"], 2048 - len(prefix))
        assert request["limit"] > 0 and (not request["stop_at_assignment"] or request["n"] == 1)
        if request["forced"] is not None:
            assert len(request["forced"]) == request["limit"]
            assert not set(request["forced"]).intersection(actor._eos())
        context = dict(request["case"])
        assert not context.get("assistant_prefix_ids")
        if request["hint"] is not None:
            assert request["frozen"], "Private observations belong only to the frozen teacher."
            context["public_prompt"] = (
                context.get("public_prompt", context["question"]) + "\n" + request["hint"]
            )
        context["assistant_prefix_ids"] = list(prefix)
        inputs = actor.prepare([context], on_device=False)
        grid = inputs.get("image_grid_thw")
        visual = int(grid.prod(-1).sum().item() // 4) if grid is not None else 0
        if grid is not None:
            assert all((int(g.prod().item() // 4) <= actor.config["visual_budget"] for g in grid))
        ids = inputs["input_ids"][0].tolist()
        prompt = ids[: -len(prefix)] if prefix else ids
        binding = getattr(actor, "_prepared_visual_keys", {}).get(id(inputs["input_ids"]))
        visual_key = binding[1] if isinstance(binding, tuple) else binding
        prepared.append(PreparedRequest(index, request, inputs, prompt, visual, visual_key))
    return prepared


def partition(prepared, options):
    groups, current = ([], [])
    mix = options["mix_prefix_tail_batches"]
    stop_class = lambda p: p.request["stop_at_assignment"] and (not mix)
    ordered = sorted(
        prepared,
        key=lambda p: (
            p.request["frozen"],
            stop_class(p),
            p.request["limit"] > options["graph_min_tokens"],
            p.width,
            p.index,
        ),
    )
    for item in ordered:
        rows = sum((p.n for p in current)) + item.n
        width = max([p.width for p in current] + [item.width])
        signature = (
            item.request["frozen"],
            stop_class(item),
            item.request["limit"] > options["graph_min_tokens"],
        )
        previous = (
            None
            if not current
            else (
                current[0].request["frozen"],
                stop_class(current[0]),
                current[0].request["limit"] > options["graph_min_tokens"],
            )
        )
        if current and (
            signature != previous
            or rows > options["max_batch_rows"]
            or rows * width > options["max_prefill_tokens"]
        ):
            groups.append(current)
            current = []
        current.append(item)
    if current:
        groups.append(current)
    return groups


def merge_inputs(actor, prepared):
    width = max((p.width for p in prepared))
    keys = set().union(*(p.inputs for p in prepared))
    supported = {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "pixel_values",
        "image_grid_thw",
    }
    if keys - supported:
        raise ValueError("Unsupported batched Qwen input fields: " + str(sorted(keys - supported)))
    merged = {}
    for key in keys:
        pieces = []
        for item in prepared:
            tensor = item.inputs.get(key)
            if tensor is None:
                if key == "mm_token_type_ids":
                    tensor = torch.zeros_like(item.inputs["input_ids"])
                elif key in ("pixel_values", "image_grid_thw"):
                    continue
                else:
                    raise ValueError("Missing input field: " + key)
            if key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                value = actor.processor.tokenizer.pad_token_id if key == "input_ids" else 0
                tensor = torch.nn.functional.pad(tensor, (width - item.width, 0), value=value)
            pieces.append(tensor.repeat(item.n, *[1] * (tensor.ndim - 1)))
        merged[key] = torch.cat(pieces, 0).to(actor.device)
    if hasattr(actor, "_vision_cache"):
        actor._vision_cache.bind(
            merged,
            [p.visual_key for p in prepared for _ in range(p.n) if "pixel_values" in p.inputs],
        )
    return merged


class DecodeState:

    def __init__(self, actor, hf, prepared, inputs, kwargs, backend):
        self.actor, self.hf, self.prepared, self.backend = (actor, hf, prepared, backend)
        self.record_entropy = actor._generation_options["record_entropy"]
        self.native_sampler_graph = (
            backend == "batched_multinomial_v1"
            and actor._generation_options["native_sampler_graph"]
        )
        self.language = hf.model.language_model
        self.cache = kwargs["past_key_values"]
        if type(self.cache).__name__ != "StaticCache" or self.language.has_sliding_layers:
            raise ValueError("Fixed-batch decoding requires Qwen full-attention StaticCache.")
        self.rows, self.width = inputs["input_ids"].shape
        self.maximum = max((p.request["limit"] for p in prepared))
        self.capacity = self.cache.layers[0].keys.shape[-2]
        if not all(
            (
                type(layer).__name__ == "StaticLayer"
                and layer.is_initialized
                and (layer.keys.shape[-2] == self.capacity)
                for layer in self.cache.layers
            )
        ):
            raise ValueError("Unsupported static KV layer layout.")
        self.window = self.capacity
        self.folded = False
        self.supports_folded = self.language.config._attn_implementation == "sdpa"
        device = inputs["input_ids"].device
        self.remaining = torch.tensor(
            [p.request["limit"] for p in prepared for _ in range(p.n)],
            device=device,
            dtype=torch.long,
        )
        self.eos = torch.tensor(actor._eos(), device=device, dtype=torch.long)
        self.pad = int(actor.processor.tokenizer.pad_token_id)
        self.last_prompt_positions = kwargs["position_ids"][..., -1:].clone()
        if self.last_prompt_positions.shape != (4, self.rows, 1):
            raise ValueError(
                "The installed Qwen generation must provide four mRoPE position planes."
            )
        self.columns = torch.arange(self.capacity, device=device)
        self.prompt_valid = torch.nn.functional.pad(
            kwargs["attention_mask"].bool(), (0, self.capacity - self.width)
        )
        self.step = torch.zeros((), dtype=torch.long, device=device)
        self.token = torch.full((self.rows,), self.pad, dtype=torch.long, device=device)
        self.alive = torch.ones(self.rows, dtype=torch.bool, device=device)
        self.valid = torch.ones((), dtype=torch.bool, device=device)
        self.output = torch.full(
            (self.rows, self.maximum), self.pad, dtype=torch.long, device=device
        )
        self.logprobs = torch.zeros((self.rows, self.maximum), dtype=torch.float64, device=device)
        self.entropies = torch.zeros_like(self.logprobs)
        self.last_logits = None
        self.last_hidden = None
        self.groups, self.generators, self.raw, self.stoppers = ([], [], {}, {})
        self.incremental_prefix_stop = actor._generation_options["incremental_prefix_stop"]
        self.prefix_suffixes = {}
        self.host_prefix_step = 0
        self.host_prefix_valid = self.host_prefix_done = None
        self.host_prefix_alive = None
        self.prefix_checks_active = False
        self.prefix_host_reads = 0
        self.all_greedy = all((p.request["greedy"] for p in prepared))
        self.all_forced = all((p.request["forced"] is not None for p in prepared))
        offset = 0
        from .runtime import PrefixStop

        for item in prepared:
            low, high = (offset, offset + item.n)
            self.groups.append((low, high, item))
            self.generators.append(
                torch.Generator(device=device).manual_seed(int(item.request["seed"]))
            )
            if item.request["capture"]:
                self.raw[item.index] = []
            if item.request["stop_at_assignment"]:
                self.stoppers[item.index] = PrefixStop(
                    0,
                    list(item.request["prefix"]),
                    actor._prefix_decode(),
                    item.request["after_character"],
                )
                self.prefix_suffixes[item.index] = []
                self.prefix_checks_active = True
            offset = high
        if backend == "batched_icdf_v1":
            self.uniforms = torch.stack(
                [
                    torch.rand(
                        self.maximum,
                        dtype=torch.float64,
                        generator=torch.Generator(device="cpu").manual_seed(
                            row_seed(p.request["seed"], i)
                        ),
                    )
                    for p in prepared
                    for i in range(p.n)
                ]
            ).to(device)
        self._original_updates = []
        for layer in self.cache.layers:
            original = layer.update
            self._original_updates.append(
                (layer, "update" in layer.__dict__, layer.__dict__.get("update"))
            )
            owner = self

            def update(module, keys, values, *args, _original=original, **kw):
                key, value = _original(keys, values, *args, **kw)
                return (key[..., : owner.window, :], value[..., : owner.window, :])

            layer.update = MethodType(update, layer)

    def close(self):
        for layer, had_local, previous in self._original_updates:
            if had_local:
                layer.update = previous
            elif "update" in layer.__dict__:
                del layer.update
        self._original_updates.clear()

    def body_logits(self):
        from transformers.masking_utils import create_causal_mask

        embeddings = self.hf.get_input_embeddings()(self.token[:, None])
        positions = self.last_prompt_positions + self.step
        generated = (self.columns >= self.width) & (self.columns < self.width + self.step)
        mask = self.prompt_valid | generated[None, :]
        causal = create_causal_mask(
            config=self.language.config,
            inputs_embeds=embeddings,
            attention_mask=mask,
            past_key_values=self.cache,
            position_ids=positions[0],
        )
        if causal is not None:
            causal = causal[..., : self.window]
        from .decode_attention import folded_attention

        with folded_attention(self.language, self.folded):
            hidden = self.language(
                input_ids=None,
                inputs_embeds=embeddings,
                position_ids=positions,
                attention_mask={"full_attention": causal},
                past_key_values=self.cache,
                use_cache=True,
                return_dict=True,
            ).last_hidden_state
        self.last_hidden = hidden[:, -1, :]
        self.last_logits = self.hf.lm_head(hidden[:, -1:, :])[:, -1, :]
        return self.last_logits

    def select(self, logits, *, physical_step=None):
        scores = logits.to(copy=True, dtype=torch.float32)
        self.last_logits = scores
        z = scores.double()
        lp = z.log_softmax(-1)
        entropy = -(lp.exp() * lp).sum(-1) if self.record_entropy else None
        required = torch.cat([self.alive[lo:hi].any().expand(hi - lo) for lo, hi, _ in self.groups])
        self.valid.logical_and_((~required | torch.isfinite(scores).all(-1)).all())
        if self.all_forced:
            if physical_step is None:
                raise ValueError("Forced stages must execute eagerly.")
            chosen = torch.full_like(self.token, self.pad)
        elif self.all_greedy:
            chosen = z.argmax(-1)
        elif self.backend == "batched_icdf_v1":
            uniform = self.uniforms.gather(1, self.step.expand(self.rows, 1))[:, 0]
            chosen = inverse_cdf(scores, uniform)
        else:
            probability = z.softmax(-1)
            chosen = torch.cat(
                [
                    torch.multinomial(probability[lo:hi], 1, generator=g)[:, 0]
                    for (lo, hi, item), g in zip(self.groups, self.generators)
                ]
            )
        for lo, hi, item in self.groups:
            request = item.request
            if request["greedy"] and (not self.all_greedy) and (not self.all_forced):
                chosen[lo:hi] = z[lo:hi].argmax(-1)
            if request["forced"] is not None:
                if physical_step is None:
                    raise ValueError("Forced stages must execute eagerly.")
                if physical_step < request["limit"]:
                    chosen[lo:hi] = request["forced"][physical_step]
            if request["capture"] and physical_step < request["limit"]:
                self.raw[item.index].append(scores[lo].detach().clone())
        selected = lp.gather(1, chosen[:, None])[:, 0]
        self.token.copy_(torch.where(self.alive, chosen, self.pad))
        self.output.index_copy_(1, self.step.reshape(1), self.token[:, None])
        self.logprobs.index_copy_(1, self.step.reshape(1), selected[:, None])
        if self.record_entropy:
            self.entropies.index_copy_(1, self.step.reshape(1), entropy[:, None])
        ended = (chosen[:, None] == self.eos[None, :]).any(-1)
        self.alive.logical_and_(~ended & (self.step + 1 < self.remaining))
        self.step.add_(1)

    def body_and_select(self):
        self.select(self.body_logits())

    def check_prefixes(self, physical_step):
        if not self.prefix_checks_active:
            return
        self.prefix_host_reads += 1
        if self.incremental_prefix_stop:
            if physical_step != self.host_prefix_step + 1:
                raise RuntimeError("Causal prefix checks require exactly one newly observed token.")
            observed = torch.cat((self.token, self.alive.long(), self.valid.long().reshape(1)))
            observed = observed.detach().cpu().tolist()
            alive = list(map(bool, observed[self.rows : 2 * self.rows]))
            for lo, hi, item in self.groups:
                stopper = self.stoppers.get(item.index)
                if (
                    stopper is None
                    or stopper.reason is not None
                    or physical_step > item.request["limit"]
                ):
                    continue
                suffix = self.prefix_suffixes[item.index]
                suffix.append(observed[lo])
                if stopper.observe_ids(suffix):
                    self.alive[lo:hi] = False
                    alive[lo:hi] = [False] * (hi - lo)
            self.host_prefix_step = physical_step
            self.host_prefix_valid = bool(observed[-1])
            self.host_prefix_done = not any(alive)
            self.host_prefix_alive = alive
            self.prefix_checks_active = any(
                (
                    item.index in self.stoppers
                    and self.stoppers[item.index].reason is None
                    and (physical_step < item.request["limit"])
                    for _, _, item in self.groups
                )
            )
            return
        suffix = self.output[:, :physical_step].detach().cpu().tolist()
        for lo, hi, item in self.groups:
            stopper = self.stoppers.get(item.index)
            if (
                stopper is None
                or stopper.reason is not None
                or physical_step > item.request["limit"]
            ):
                continue
            if bool(stopper(torch.tensor([suffix[lo]], device=self.token.device), None)[0]):
                self.alive[lo:hi] = False
        self.prefix_checks_active = any(
            (
                item.index in self.stoppers
                and self.stoppers[item.index].reason is None
                and (physical_step < item.request["limit"])
                for _, _, item in self.groups
            )
        )

    def save(self):
        result = (
            [
                v.clone()
                for v in (
                    self.step,
                    self.token,
                    self.alive,
                    self.valid,
                    self.output,
                    self.logprobs,
                    self.entropies,
                )
            ],
            [layer.cumulative_length.clone() for layer in self.cache.layers],
        )
        return (
            result + ([g.get_state().clone() for g in self.generators],)
            if self.native_sampler_graph
            else result
        )

    def restore(self, saved):
        for destination, source in zip(
            (
                self.step,
                self.token,
                self.alive,
                self.valid,
                self.output,
                self.logprobs,
                self.entropies,
            ),
            saved[0],
        ):
            destination.copy_(source)
        for layer, count in zip(self.cache.layers, saved[1]):
            layer.cumulative_length.copy_(count)
        if len(saved) == 3:
            for generator, value in zip(self.generators, saved[2]):
                generator.set_state(value)

    def written_slots(self, locations):
        return [
            (
                layer.keys.index_select(2, position.long()).clone(),
                layer.values.index_select(2, position.long()).clone(),
            )
            for layer, position in zip(self.cache.layers, locations)
        ]

    def restore_slots(self, locations, slots):
        for layer, position, (key, value) in zip(self.cache.layers, locations, slots):
            layer.keys.index_copy_(2, position.long(), key)
            layer.values.index_copy_(2, position.long(), value)


def compare_step(
    baseline,
    observed,
    logits,
    candidate_logits,
    slots,
    candidate_slots,
    *,
    hidden=None,
    candidate_hidden=None,
):
    pairs = [("logits", logits, candidate_logits)]
    names = ("step", "token", "alive", "valid", "output", "logprobs", "entropies")
    pairs += [("state." + name, a, b) for name, a, b in zip(names, baseline[0], observed[0])]
    pairs += [(f"cache_length.{i}", a, b) for i, (a, b) in enumerate(zip(baseline[1], observed[1]))]
    if len(baseline) == 3:
        pairs += [(f"RNG.{i}", a, b) for i, (a, b) in enumerate(zip(baseline[2], observed[2]))]
    for i, (expected, actual) in enumerate(zip(slots, candidate_slots)):
        pairs += [
            (f"KV.{i}.{name}", a, b) for name, a, b in zip(("keys", "values"), expected, actual)
        ]
    checks = {name: torch.equal(a, b) for name, a, b in pairs}
    result = dict(
        passed=all(checks.values()),
        full_logits_bytes_equal=checks["logits"],
        state_and_KV_checks=len(checks),
        generator_states_equal=all(
            (value for name, value in checks.items() if name.startswith("RNG."))
        ),
    )
    if result["passed"]:
        return result
    flags = {}
    for _, a, b in pairs:
        for tensor in (a, b):
            if tensor.is_floating_point():
                flags.setdefault(tensor.device, []).append(torch.isfinite(tensor).all())
    all_finite = all((bool(torch.stack(values).all()) for values in flags.values()))
    if hidden is not None and candidate_hidden is not None:
        result["last_hidden_equal"] = torch.equal(hidden, candidate_hidden)
        pairs.append(("last_hidden", hidden, candidate_hidden))
    finite, differences = ({}, {})
    for name, a, b in pairs:
        equal = checks.get(name, result.get("last_hidden_equal", True))
        if equal and all_finite:
            continue
        finite[name] = dict(
            baseline=bool(torch.isfinite(a).all()), candidate=bool(torch.isfinite(b).all())
        )
        if equal:
            continue
        detail = dict(
            baseline_shape=list(a.shape),
            candidate_shape=list(b.shape),
            baseline_dtype=str(a.dtype),
            candidate_dtype=str(b.dtype),
        )
        if a.shape == b.shape:
            detail["different_values"] = int((a != b).sum())
            delta = (a.double() - b.double()).abs()
            good = torch.isfinite(delta)
            maximum = delta[good].max() if bool(good.any()) else None
            detail["max_finite_absolute_delta"] = float(maximum) if maximum is not None else None
            detail["nonfinite_deltas"] = int((~good).sum())
        differences[name] = detail
    failed = [name for name, value in checks.items() if not value]
    layers = [int(name.split(".")[1]) for name in failed if name.startswith("KV.")]
    result.update(
        checks=checks,
        failed_checks=failed,
        finite=finite,
        differences=differences,
        all_compared_finite=all_finite,
        first_mismatching_KV_layer=min(layers) if layers else None,
    )
    return result


class CapturedStep:

    def __init__(self, state, stream, *, full_step):
        self.full_step = full_step
        self.stream = stream
        self.operation = state.body_and_select if full_step else state.body_logits
        saved = state.save()
        stream.wait_stream(torch.cuda.current_stream(state.token.device))
        try:
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    state.restore(saved)
                    self.operation()
            torch.cuda.current_stream(state.token.device).wait_stream(stream)
            torch.cuda.synchronize(state.token.device)
            state.restore(saved)
            self.graph = torch.cuda.CUDAGraph()
            if full_step and state.native_sampler_graph:
                for generator in state.generators:
                    self.graph.register_generator_state(generator)
            with torch.cuda.graph(self.graph, stream=stream), torch.no_grad():
                self.operation()
            self.logits = state.last_logits
            self.hidden = state.last_hidden
        finally:
            torch.cuda.current_stream(state.token.device).wait_stream(stream)
            state.restore(saved)
        torch.cuda.synchronize(state.token.device)

    def qualify_and_commit(
        self, state, baseline, baseline_logits, baseline_slots, initial, *, baseline_hidden=None
    ):
        locations = initial[1]
        try:
            state.restore(initial)
            stream = getattr(self, "stream", None)
            if stream is None:
                self.graph.replay()
            else:
                stream.wait_stream(torch.cuda.current_stream(state.token.device))
                with torch.cuda.stream(stream):
                    self.graph.replay()
                torch.cuda.current_stream(state.token.device).wait_stream(stream)
            torch.cuda.synchronize(state.token.device)
            observed = state.save()
            gate = compare_step(
                baseline,
                observed,
                baseline_logits,
                self.logits,
                baseline_slots,
                state.written_slots(locations),
                hidden=baseline_hidden,
                candidate_hidden=getattr(self, "hidden", state.last_hidden),
            )
        finally:
            state.restore(baseline)
            state.restore_slots(locations, baseline_slots)
            state.last_logits = baseline_logits
            if baseline_hidden is not None:
                state.last_hidden = baseline_hidden
        return gate


class PhysicalGroup:

    def __init__(self, actor, prepared, backend, options):
        from transformers.generation.utils import GenerateDecoderOnlyOutput

        self.actor, self.prepared, self.backend, self.options = (actor, prepared, backend, options)
        self.inputs = merge_inputs(actor, prepared)
        self.started = time.monotonic()
        self.fenced = set()
        self.delivered = set()
        self.done_cache_step, self.done_cache_value = (None, None)
        self.done_cache_alive = None
        self.steps, self.bucket, self.entry, self.gates, self.replays = (1, None, None, [], 0)
        self.graph_requested = options["cuda_graphs"]
        self.graph_fallback = False
        self.graph_failure = None
        self.graph_events = []
        self.window_rejected = False
        self.folded_rejected = False
        self.host_stopping = any((p.request["stop_at_assignment"] for p in prepared))
        self.stream = (
            torch.cuda.Stream(device=actor.device) if actor.device.type == "cuda" else None
        )
        all_greedy = all((p.request["greedy"] for p in prepared))
        minimum = (
            options["short_graph_min_tokens"]
            if all_greedy and options["greedy_graphs"]
            else options["graph_min_tokens"]
        )
        self.graph_enabled = (
            self.stream is not None
            and options["cuda_graphs"]
            and (max((p.request["limit"] for p in prepared)) >= minimum)
            and (not any((p.request["capture"] for p in prepared)))
            and (not any((p.request["greedy"] for p in prepared)) or options["greedy_graphs"])
            and (not self.host_stopping or options["prefix_graphs"])
            and (not any((p.request["forced"] is not None for p in prepared)))
        )
        self.full_step = (
            backend == "batched_icdf_v1"
            or options["native_sampler_graph"]
            or (all_greedy and options["greedy_graphs"])
        )
        config = copy.deepcopy(actor.model.generation_config)
        config.max_new_tokens = max((p.request["limit"] for p in prepared))
        config.do_sample = False
        config.num_beams = 1
        config.use_cache = True
        config.cache_implementation = "static"
        config.eos_token_id = actor._eos()
        config.pad_token_id = actor.processor.tokenizer.pad_token_id
        config.repetition_penalty = 1.0
        config.temperature = config.top_k = config.top_p = config.typical_p = None
        config.return_dict_in_generate = True
        config.output_scores = config.output_logits = config.output_hidden_states = (
            config.output_attentions
        ) = False
        self.config = config

        def prefill(
            hf,
            input_ids,
            logits_processor,
            stopping_criteria,
            generation_config,
            synced_gpus=False,
            streamer=None,
            **kwargs,
        ):
            if synced_gpus or streamer is not None or hf.config.is_encoder_decoder:
                raise ValueError("Only independent decoder-only TP1 generation is supported.")
            if logits_processor:
                from transformers.generation.logits_process import MinLengthLogitsProcessor

                active = [
                    p
                    for p in logits_processor
                    if not (
                        isinstance(p, MinLengthLogitsProcessor)
                        and p.min_length <= input_ids.shape[-1]
                    )
                ]
                if active:
                    raise ValueError("Unexpected generation processors: " + repr(active))
            output = hf._prefill(input_ids, generation_config, kwargs, is_first_iteration=True)
            kwargs["past_key_values"] = output.past_key_values
            self.state = DecodeState(actor, hf, prepared, self.inputs, kwargs, backend)
            self.state.select(output.logits[:, -1, :], physical_step=0)
            self.state.check_prefixes(1)
            return GenerateDecoderOnlyOutput(sequences=input_ids, past_key_values=self.state.cache)

        body = actor.model.get_base_model().model
        if hasattr(body, "rope_deltas"):
            body.rope_deltas = None
        try:
            actor.model.generate(**self.inputs, generation_config=config, custom_generate=prefill)
            if hasattr(actor.model, "_cache"):
                del actor.model._cache
        except BaseException:
            if hasattr(self, "state"):
                try:
                    self.fence()
                finally:
                    self.close()
            raise

    def done(self):
        if self.done_cache_step == self.steps:
            return self.done_cache_value
        state = self.state
        if (
            self.host_stopping
            and state.incremental_prefix_stop
            and (state.host_prefix_step == self.steps)
        ):
            valid, ended = (state.host_prefix_valid, state.host_prefix_done)
            alive = state.host_prefix_alive
        else:
            observed = (
                torch.cat((state.alive.long(), state.valid.long().reshape(1)))
                .detach()
                .cpu()
                .tolist()
            )
            alive, valid = (list(map(bool, observed[:-1])), bool(observed[-1]))
            ended = not any(alive)
        if not valid:
            raise FloatingPointError("Nonfinite native logits; generation aborted.")
        self.done_cache_step = self.steps
        self.done_cache_value = self.steps >= state.maximum or ended
        self.done_cache_alive = alive
        return self.done_cache_value

    def completed_requests(self):
        self.done()
        return [
            item.index
            for lo, hi, item in self.state.groups
            if item.index not in self.delivered and (not any(self.done_cache_alive[lo:hi]))
        ]

    def graph_event(self, event, **fields):
        report = dict(
            event=event,
            backend=self.backend,
            committed_steps=self.steps,
            physical_rows=self.state.rows,
            prompt_width=self.state.width,
            cache_capacity=self.state.capacity,
            request_indices=[p.index for p in self.prepared],
            requests=[
                dict(
                    index=p.index,
                    case_id=p.request["case"]["case_id"],
                    seed=p.request["seed"],
                    n=p.n,
                    prefix_tokens=len(p.request["prefix"]),
                    limit=p.request["limit"],
                    stop_at_assignment=p.request["stop_at_assignment"],
                    frozen=p.request["frozen"],
                    greedy=p.request["greedy"],
                )
                for p in self.prepared
            ],
            attention_implementation=self.state.language.config._attn_implementation,
            **fields,
        )
        self.graph_events.append(report)
        sink = getattr(self.actor, "_graph_diagnostic_sink", None)
        if sink is not None:
            sink(report)
        return report

    def observe_graph_disable(self):
        if self.graph_enabled and (not self.actor._generation_options["cuda_graphs"]):
            self.graph_enabled = False
            self.graph_fallback = True
            self.graph_failure = getattr(self.actor, "_cuda_graph_failure", None)
            self.entry = None
            self.state.window, self.state.folded = (self.state.capacity, False)

    def needs_prefix_check(self):
        return self.host_stopping and self.state.prefix_checks_active

    def capture_if_needed(self):
        self.observe_graph_disable()
        if not self.graph_enabled:
            return
        state = self.state
        window = self.options["attention_window"]
        bucket = (
            state.capacity
            if self.window_rejected or not window
            else min(state.capacity, (state.width + self.steps + window - 1) // window * window)
        )
        if bucket == self.bucket:
            return
        self.entry = None
        initial = state.save()
        state.window = state.capacity
        state.folded = False
        operation = state.body_and_select if self.full_step else state.body_logits
        operation()
        if not bool(torch.isfinite(state.last_logits).all()) or not bool(state.valid):
            raise FloatingPointError(
                "Nonfinite native logits during graph qualification; no fallback."
            )
        baseline, logits = (state.save(), state.last_logits.clone())
        hidden = state.last_hidden.clone()
        slots = state.written_slots(initial[1])
        requested_bucket = bucket
        candidates = [(bucket, state.supports_folded and (not self.folded_rejected))]
        if bucket < state.capacity:
            candidates += [
                (bucket, False),
                (state.capacity, state.supports_folded and (not self.folded_rejected)),
            ]
        candidates += [(state.capacity, False)]
        seen, rejected = (set(), [])
        entry, native_stable, last_eager_gate = (None, False, None)
        try:
            for candidate_bucket, folded in candidates:
                if (candidate_bucket, folded) in seen:
                    continue
                seen.add((candidate_bucket, folded))
                state.restore(initial)
                state.window, state.folded = (candidate_bucket, folded)
                operation()
                candidate = state.save()
                candidate_slots = state.written_slots(initial[1])
                eager = compare_step(
                    baseline,
                    candidate,
                    logits,
                    state.last_logits,
                    slots,
                    candidate_slots,
                    hidden=hidden,
                    candidate_hidden=state.last_hidden,
                )
                view = dict(
                    bucket=candidate_bucket,
                    folded_attention=folded,
                    window_exact=candidate_bucket == requested_bucket,
                    full_step=self.full_step,
                )
                if (candidate_bucket, folded) == (state.capacity, False):
                    native_stable = eager["passed"]
                if not eager["passed"]:
                    last_eager_gate = dict(eager, **view)
                    rejected.append(dict(stage="eager_view", **last_eager_gate))
                    self.graph_event("eager_view_rejected", gate=last_eager_gate)
                    if not eager["all_compared_finite"]:
                        raise FloatingPointError(
                            "Nonfinite eager qualification values; no fallback. "
                            + json.dumps(last_eager_gate, allow_nan=False)
                        )
                    continue
                state.restore(initial)
                candidate_entry = CapturedStep(state, self.stream, full_step=self.full_step)
                gate = candidate_entry.qualify_and_commit(
                    state, baseline, logits, slots, initial, baseline_hidden=hidden
                )
                gate.update(view)
                if not gate["passed"]:
                    gate["reason"] = "graph_replay"
                self.gates.append(gate)
                if gate["passed"]:
                    entry, bucket = (candidate_entry, candidate_bucket)
                    break
                rejected.append(dict(stage="graph", **gate))
                self.graph_event("candidate_rejected", gate=gate)
                if not gate["all_compared_finite"]:
                    raise FloatingPointError(
                        "Nonfinite CUDA graph qualification values; no fallback. "
                        + json.dumps(gate, allow_nan=False)
                    )
                candidate_entry = None
        finally:
            state.restore(baseline)
            state.restore_slots(initial[1], slots)
            state.last_logits, state.last_hidden = (logits, hidden)
        if entry is None:
            if not native_stable:
                self.gates.append(dict(last_eager_gate, reason="full_eager_repeat"))
            self.graph_enabled = False
            self.graph_fallback = True
            self.options["cuda_graphs"] = False
            self.actor._generation_options["cuda_graphs"] = False
            state.window, state.folded = (state.capacity, False)
            self.graph_failure = self.graph_event(
                "eager_fallback", attempts=rejected, native_eager_stable=native_stable
            )
            self.actor._cuda_graph_failure = self.graph_failure
            warnings.warn(
                "CUDA graph qualification rejected; continuing the retained native step eagerly and disabling graphs for this actor. See graph diagnostics.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.bucket = state.capacity
        else:
            self.entry, self.bucket = (entry, bucket)
            state.window, state.folded = (bucket, folded)
            self.window_rejected |= bucket != requested_bucket
            self.folded_rejected |= state.supports_folded and (not folded)
            if rejected:
                self.graph_event(
                    "graph_recovered",
                    selected=dict(bucket=bucket, folded_attention=folded, full_step=self.full_step),
                    rejected_candidates=len(rejected),
                )
        if not self.full_step:
            state.select(logits, physical_step=self.steps)
        self.steps += 1
        if self.needs_prefix_check():
            state.check_prefixes(self.steps)

    def launch(self):
        self.observe_graph_disable()
        state = self.state
        if not self.graph_enabled:
            state.window = state.capacity
            state.folded = False
            state.select(state.body_logits(), physical_step=self.steps)
            self.steps += 1
            state.check_prefixes(self.steps)
            return
        count = min(
            1 if self.needs_prefix_check() else self.options["decode_chunk"],
            state.maximum - self.steps,
            self.bucket - state.width - self.steps + 1,
        )
        if count <= 0:
            return
        self.stream.wait_stream(torch.cuda.current_stream(state.token.device))
        with torch.cuda.stream(self.stream):
            for _ in range(count):
                self.entry.graph.replay()
                if not self.full_step:
                    state.select(self.entry.logits, physical_step=self.steps)
                self.steps += 1
        self.replays += count
        if self.needs_prefix_check():
            torch.cuda.current_stream(state.token.device).wait_stream(self.stream)
            state.check_prefixes(self.steps)

    def fence(self, indices=None):
        for item in self.prepared:
            if indices is not None and item.index not in indices:
                continue
            if item.index in self.fenced:
                continue
            callback = item.request["return_fence"]
            if callback is not None:
                callback()
            self.fenced.add(item.index)

    def close(self):
        if getattr(self, "state", None) is not None:
            self.state.close()
            self.state = None
        self.entry = None
        self.inputs = {}
        self.stream = None

    def records(self, indices=None):
        state, actor = (self.state, self.actor)
        selected = [
            (lo, hi, item)
            for lo, hi, item in state.groups
            if indices is None or item.index in indices
        ]
        if not selected:
            return
        row_indices = [row for lo, hi, _ in selected for row in range(lo, hi)]
        row_lookup = {original: index for index, original in enumerate(row_indices)}
        steps = max(
            (
                (
                    min(
                        self.steps,
                        item.request["limit"],
                        state.stoppers[item.index].generated_tokens or self.steps,
                    )
                    if item.index in state.stoppers
                    else min(self.steps, item.request["limit"])
                )
                for _, _, item in selected
            )
        )
        gather = (
            None
            if len(row_indices) == state.rows
            else torch.tensor(row_indices, device=state.output.device, dtype=torch.long)
        )

        def observed(tensor):
            view = tensor[:, :steps]
            if gather is not None:
                view = view.index_select(0, gather)
            return view.detach().cpu().tolist()

        tokens, lp = (observed(state.output), observed(state.logprobs))
        entropy = observed(state.entropies) if state.record_entropy else None
        for lo, hi, item in selected:
            request, rows = (item.request, [])
            prefix = request["prefix"]
            stopper = state.stoppers.get(item.index)
            for row_index in range(lo, hi):
                local_row = row_lookup[row_index]
                suffix = tokens[local_row][: request["limit"]]
                if stopper is not None and stopper.generated_tokens is not None:
                    suffix = suffix[: stopper.generated_tokens]
                end = next((j for j, token in enumerate(suffix) if token in actor._eos()), None)
                if end is not None:
                    suffix = suffix[: end + 1]
                ids = list(prefix) + suffix
                if (
                    stopper is not None
                    and stopper.generated_tokens is not None
                    and (len(suffix) != stopper.generated_tokens)
                ):
                    raise RuntimeError(
                        "Causal stop return length differs from the observed token boundary."
                    )
                if stopper is not None and stopper.slot is not None:
                    if end is not None or len(ids) != stopper.slot["length"]:
                        raise RuntimeError(
                            "Causal assignment return includes unobserved padding or a mismatched token boundary."
                        )
                rows.append(
                    dict(
                        case_id=request["case"]["case_id"],
                        text=actor.decode(ids),
                        response_ids=ids,
                        prompt_ids=item.prompt,
                        tokens=len(ids),
                        new_tokens=len(suffix),
                        conditioning_prefix_ids=list(prefix),
                        seed=request["seed"],
                        sample_index=row_index - lo,
                        stopped_with_EOS=end is not None,
                        reached_cap=end is None and len(ids) >= 2048,
                        response_end_reason=(
                            "EOS"
                            if end is not None
                            else (stopper.reason if stopper else None)
                            or ("native_cap" if len(ids) >= 2048 else "fresh_limit")
                        ),
                        token_logprobs=lp[local_row][: len(suffix)],
                        token_entropies=(
                            entropy[local_row][: len(suffix)] if state.record_entropy else []
                        ),
                        frozen=request["frozen"],
                        private_premises=request["hint"] is not None,
                        forced=request["forced"] is not None,
                        visual_tokens=item.visual,
                        input_tokens=len(item.prompt),
                        training_min_pixels=actor.training_min_pixels,
                        training_max_pixels=actor.training_max_pixels,
                    )
                )
            original_steps = max((row["new_tokens"] for row in rows))
            raw = (
                torch.stack(state.raw[item.index][:original_steps]).float().cpu()
                if request["capture"]
                else None
            )
            yield (item.index, (rows, raw, stopper.slot if stopper else None))


@torch.no_grad()
def draw_many(actor, requests):
    if not requests:
        return []
    h20 = actor.device.type == "cuda" and torch.cuda.get_device_name(actor.device) == "NVIDIA H20"
    prior_mode = torch.get_deterministic_debug_mode()
    if h20:
        torch.set_deterministic_debug_mode("error")
    try:
        actor._generation_determinism = dict(
            backend=actor._generation_backend,
            policy="H20_generation_only_v1",
            h20_override=h20,
            active_debug_mode=torch.get_deterministic_debug_mode(),
            caller_debug_mode=prior_mode,
        )
        return _draw_many(actor, requests)
    finally:
        if h20:
            torch.set_deterministic_debug_mode(prior_mode)


def _draw_many(actor, requests):
    options = actor._generation_options
    backend = actor._generation_backend
    prepared = prepare_requests(actor, requests)
    groups = partition(prepared, options)
    results, reports = ({}, [])
    actor._last_generation_report = reports

    def retain_completed(group):
        indices = group.completed_requests()
        if not indices:
            return
        group.fence(indices)
        for index, result in group.records(indices):
            sink = requests[index].get("return_sink")
            if sink is not None:
                sink(result)
            results[index] = result
            group.delivered.add(index)

    if hasattr(actor.model, "gradient_checkpointing_disable"):
        actor.model.gradient_checkpointing_disable()
    actor.model.eval()
    actor.model.config.use_cache = True
    parameter_versions = tuple((p._version for p in actor.model.parameters()))
    for frozen in (False, True):
        pending = deque((group for group in groups if group[0].request["frozen"] == frozen))
        if not pending:
            continue
        live = []
        concurrency = options["concurrent_groups"] if actor.device.type == "cuda" else 1
        with actor.model.disable_adapter() if frozen else nullcontext():
            try:
                while pending or live:
                    if actor.device.type == "cuda":
                        torch.cuda.synchronize(actor.device)
                    for group in list(live):
                        retain_completed(group)
                        if group.done():
                            reports.append(
                                dict(
                                    backend=backend,
                                    physical_rows=group.state.rows,
                                    physical_steps=group.steps,
                                    graph_replays=group.replays,
                                    request_indices=[p.index for p in group.prepared],
                                    stop_at_assignment=group.host_stopping,
                                    frozen=frozen,
                                    prefix_host_reads=group.state.prefix_host_reads,
                                    native_sampler_graph=group.state.native_sampler_graph,
                                    graph_requested=group.graph_requested,
                                    graph_enabled=group.graph_enabled,
                                    graph_fallback=group.graph_fallback,
                                    graph_events=group.graph_events,
                                    qualifications=group.gates,
                                    window_rejected=group.window_rejected,
                                    folded_rejected=group.folded_rejected,
                                    record_entropy=group.state.record_entropy,
                                    elapsed_seconds=time.monotonic() - group.started,
                                )
                            )
                            group.close()
                            live.remove(group)
                    while pending and len(live) < concurrency:
                        items = pending.popleft()
                        group = PhysicalGroup(actor, items, backend, options)
                        live.append(group)
                        retain_completed(group)
                    for group in live:
                        if group.graph_enabled and (not group.done()):
                            group.capture_if_needed()
                            retain_completed(group)
                    for group in live:
                        if not group.done():
                            group.launch()
                            if group.state.host_prefix_step == group.steps:
                                retain_completed(group)
            except BaseException:
                for group in live:
                    try:
                        group.fence()
                    finally:
                        group.close()
                raise
    if tuple((p._version for p in actor.model.parameters())) != parameter_versions:
        raise RuntimeError("Parameters changed during fixed-batch generation.")
    actor._last_generation_report = reports
    return [results[i] for i in range(len(requests))]
