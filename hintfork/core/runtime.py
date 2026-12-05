from contextlib import nullcontext
import numpy as np
import torch
from ..model import Actor, EOS
from .decision import FINAL, slot_at_end
from .objective import event_log_masses


class TraceLogits:

    def __init__(self, width, forced=None, capture=False):
        self.width, self.forced, self.capture = (width, forced, capture)
        self.previous = None
        self.logprobs, self.entropies, self.raw = ([], [], [])
        self.steps = 0

    def observe_previous(self, ids):
        if self.previous is not None:
            self.logprobs.append(self.previous.gather(1, ids[:, -1:])[:, 0])

    def __call__(self, input_ids, scores):
        self.observe_previous(input_ids)
        z = scores.double()
        if not torch.isfinite(z).all():
            raise FloatingPointError("HintFork requires finite full-vocabulary native logits.")
        lp = z.log_softmax(-1)
        self.entropies.append(-(lp.exp() * lp).sum(-1))
        self.previous = lp
        if self.capture:
            self.raw.append(scores.detach().float().cpu())
        if self.forced is not None:
            index = input_ids.shape[-1] - self.width
            z = torch.full_like(z, -torch.inf)
            z[:, self.forced[index]] = 0.0
        self.steps += 1
        return z

    def finish(self, sequences):
        self.observe_previous(sequences)


class PrefixStop:

    def __init__(self, width, prefix, decode, after_character):
        self.width, self.prefix, self.decode = (width, prefix, decode)
        self.after_character = after_character
        self.reason = None
        self.slot = None
        self.generated_tokens = None

    def __call__(self, input_ids, scores, **kwargs):
        assert len(input_ids) == 1
        stopped = self.observe_ids(input_ids[0, self.width :].tolist())
        return torch.tensor([stopped], device=input_ids.device, dtype=torch.bool)

    def observe_ids(self, suffix):
        ids = self.prefix + list(suffix)
        text = self.decode(ids)
        self.slot = slot_at_end(ids, lambda _: text, EOS, after_character=self.after_character)
        self.reason = (
            "EOS"
            if ids[-1] in EOS
            else "final_marker" if FINAL.search(text) else "assignment" if self.slot else None
        )
        if self.reason is not None:
            self.generated_tokens = len(suffix)
        return self.reason is not None


def sample_departures(raw, H, C, logf, departure_logs, seeds):
    result = []
    weights = np.exp(np.asarray(departure_logs, dtype=np.float64) - logf)
    weights /= weights.sum()
    for position_seed, token_seed in seeds:
        position = int(np.random.default_rng(position_seed).choice(len(C), p=weights))
        z = raw[position].double().clone()
        z[C[position]] = -torch.inf
        lp = z.log_softmax(-1)
        uniform = torch.rand(
            (), dtype=torch.float64, generator=torch.Generator(device="cpu").manual_seed(token_seed)
        )
        cumulative = lp.exp().cumsum(-1)
        token = int(torch.searchsorted(cumulative, uniform, right=True).clamp_max(len(z) - 1))
        if token == C[position] or not torch.isfinite(lp[token]):
            raise FloatingPointError("Complement draw selected an excluded/zero-mass token.")
        result.append(
            dict(
                position=position,
                token=token,
                blocked_token=C[position],
                position_seed=position_seed,
                token_seed=token_seed,
                uniform=float(uniform),
                conditional_token_logprob=float(lp[token]),
                prefix=list(H) + list(C[:position]) + [token],
            )
        )
    return result


class HintForkActor(Actor):

    def __init__(self, config, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.training_min_pixels = config["min_pixels"]
        self.training_max_pixels = config["max_pixels"]
        self.set_generation_backend("legacy")
        import os

        if os.environ.get("HINTFORK_EXACT_LORA_EPILOGUE") == "1":
            from .exact_lora_epilogue import install

            self._exact_lora_epilogue = install(self.model)
            assert self._exact_lora_epilogue.modules == 198
        if os.environ.get("HINTFORK_STREAM_FENCES") == "1":
            from .stream_fences import install

            self._stream_fences_installation = install(self)
        if os.environ.get("HINTFORK_LORA_DUAL_STREAM") == "1":
            from .dual_stream_lora import install

            self._lora_dual_stream_installation = install(self, minimum_rows=32)

    def set_generation_backend(self, name, **options):
        from .decode_backend import BACKENDS, DEFAULT_OPTIONS
        from .input_cache import FrozenVisionCache

        if name not in BACKENDS:
            raise ValueError("Unknown HintFork generation backend: " + str(name))
        unknown = set(options) - set(DEFAULT_OPTIONS)
        if unknown:
            raise ValueError("Unknown generation options: " + str(sorted(unknown)))
        effective = dict(getattr(self, "_generation_options", DEFAULT_OPTIONS), **options)
        counts = (
            "max_batch_rows",
            "max_prefill_tokens",
            "concurrent_groups",
            "graph_min_tokens",
            "decode_chunk",
            "short_graph_min_tokens",
        )
        if any((type(effective[k]) is not int or effective[k] < 1 for k in counts)):
            raise ValueError("Generation batch, interval and concurrency bounds must be positive.")
        if effective["concurrent_groups"] > 2:
            raise ValueError("At most two independent physical groups are supported.")
        if type(effective["attention_window"]) is not int or effective["attention_window"] not in (
            0,
            512,
        ):
            raise ValueError(
                "Attention window must be full (0) or the qualified 512-column policy."
            )
        if any(
            (
                type(effective[k]) is not int or effective[k] < 0
                for k in ("input_cache_bytes", "vision_cache_bytes")
            )
        ):
            raise ValueError("Cache memory bounds must be nonnegative.")
        if any(
            (
                type(effective[k]) is not bool
                for k in (
                    "cuda_graphs",
                    "record_entropy",
                    "prefix_graphs",
                    "native_sampler_graph",
                    "greedy_graphs",
                    "incremental_prefix_stop",
                    "defer_full_responses",
                    "mix_prefix_tail_batches",
                )
            )
        ):
            raise ValueError("Generation switches must be booleans.")
        self._generation_backend, self._generation_options = (name, effective)
        if not hasattr(self, "_vision_cache"):
            self._vision_cache = FrozenVisionCache(self.model, effective["vision_cache_bytes"])
        else:
            self._vision_cache.cache.max_bytes = effective["vision_cache_bytes"]
            if self._vision_cache.cache.bytes > effective["vision_cache_bytes"]:
                self._vision_cache.cache.clear()
        if hasattr(self, "_input_cache"):
            self._input_cache.max_bytes = effective["input_cache_bytes"]
            if self._input_cache.bytes > effective["input_cache_bytes"]:
                self._input_cache.clear()
        return self.generation_execution_contract()

    def generation_execution_contract(self):
        backend = getattr(self, "_generation_backend", "legacy")
        determinism = getattr(self, "_generation_determinism", None)
        if determinism is not None and determinism["backend"] != backend:
            determinism = None
        return dict(
            version="hintfork_generation_execution_v1",
            backend=backend,
            sampler=(
                "private_row_fp64_icdf_v1"
                if backend == "batched_icdf_v1"
                else "request_group_torch_multinomial_v1"
            ),
            legacy_sampler_coupling=backend != "batched_icdf_v1",
            batching_may_change_model_floating_point_results=backend != "legacy",
            generation_determinism=dict(determinism) if determinism is not None else None,
            options=dict(getattr(self, "_generation_options", {})),
            execution_accelerators={
                name: getattr(self, attribute).receipt()
                for name, attribute in (
                    ("exact_lora_epilogue", "_exact_lora_epilogue"),
                    ("group_stream_fences", "_stream_fences_installation"),
                    ("decode_unroll", "_decode_unroll_installation"),
                    ("lora_dual_stream", "_lora_dual_stream_installation"),
                )
                if hasattr(self, attribute)
            },
        )

    def prepare(self, cases, *, evaluation=False, on_device=True):
        from .input_cache import cached_prepare

        return cached_prepare(self, cases, evaluation=evaluation, on_device=on_device)

    def _eos(self):
        return EOS

    def _prefix_decode(self):
        if not hasattr(self, "_byte_decoder"):
            from .prefix_cpu import ByteLevelDecoder

            try:
                self._byte_decoder = ByteLevelDecoder(self.processor.tokenizer)
            except (AttributeError, ValueError, KeyError, TypeError):
                self._byte_decoder = None
        return self._byte_decoder.stream() if self._byte_decoder is not None else self.decode

    def decode(self, ids):
        return self.processor.tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    @torch.no_grad()
    def draw(
        self,
        case,
        prefix,
        *,
        seed,
        limit,
        n=1,
        hint=None,
        frozen=False,
        greedy=False,
        forced=None,
        capture=False,
        stop_at_assignment=False,
        after_character=-1,
        return_fence=None,
    ):
        if getattr(self, "_generation_backend", "legacy") != "legacy":
            return self.draw_many(
                [
                    dict(
                        case=case,
                        prefix=prefix,
                        seed=seed,
                        limit=limit,
                        n=n,
                        hint=hint,
                        frozen=frozen,
                        greedy=greedy,
                        forced=forced,
                        capture=capture,
                        stop_at_assignment=stop_at_assignment,
                        after_character=after_character,
                        return_fence=return_fence,
                    )
                ]
            )[0]
        return self._draw_legacy(
            case,
            prefix,
            seed=seed,
            limit=limit,
            n=n,
            hint=hint,
            frozen=frozen,
            greedy=greedy,
            forced=forced,
            capture=capture,
            stop_at_assignment=stop_at_assignment,
            after_character=after_character,
            return_fence=return_fence,
        )

    @torch.no_grad()
    def draw_many(self, requests):
        self._last_generation_report = []
        if getattr(self, "_generation_backend", "legacy") == "legacy":
            results = []
            for original in requests:
                request = dict(original)
                sink = request.pop("return_sink", None)
                result = self._draw_legacy(**request)
                if sink is not None:
                    sink(result)
                results.append(result)
            return results
        from .decode_backend import draw_many

        return draw_many(self, requests)

    @torch.no_grad()
    def _draw_legacy(
        self,
        case,
        prefix,
        *,
        seed,
        limit,
        n=1,
        hint=None,
        frozen=False,
        greedy=False,
        forced=None,
        capture=False,
        stop_at_assignment=False,
        after_character=-1,
        return_fence=None,
    ):
        from transformers import StoppingCriteriaList, LogitsProcessorList

        assert prefix == list(prefix) and n >= 1
        assert not set(prefix).intersection(EOS) and len(prefix) < 2048
        limit = min(limit, 2048 - len(prefix))
        assert limit > 0 and (not stop_at_assignment or n == 1)
        if forced is not None:
            assert len(forced) == limit and (not set(forced).intersection(EOS))
        context = dict(case)
        assert not context.get("assistant_prefix_ids")
        if hint is not None:
            assert frozen, "Private observations belong only to the frozen teacher."
            context["public_prompt"] = case.get("public_prompt", case["question"]) + "\n" + hint
        context["assistant_prefix_ids"] = list(prefix)
        inputs = self.prepare([context])
        visual = (
            int(inputs["image_grid_thw"].prod(-1).sum().item() // 4)
            if "image_grid_thw" in inputs
            else 0
        )
        if "image_grid_thw" in inputs:
            assert all(
                (
                    int(g.prod().item() // 4) <= self.config["visual_budget"]
                    for g in inputs["image_grid_thw"]
                )
            )
        prompt_with_prefix = inputs["input_ids"][0].tolist()
        prompt = prompt_with_prefix[: -len(prefix)] if prefix else prompt_with_prefix
        if n > 1:
            inputs = {k: v.repeat(n, *[1] * (v.ndim - 1)) for k, v in inputs.items()}
            if hasattr(self, "_vision_cache"):
                from .input_cache import input_identity

                _, visual_key = input_identity(self, context)
                self._vision_cache.bind(inputs, [visual_key] * n)
        width = inputs["input_ids"].shape[-1]
        tracer = TraceLogits(width, forced, capture)
        stopper = PrefixStop(width, list(prefix), self._prefix_decode(), after_character)
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        self.model.eval()
        self.model.config.use_cache = True
        body = self.model.get_base_model().model
        if hasattr(body, "rope_deltas"):
            body.rope_deltas = None
        kwargs = dict(
            max_new_tokens=limit,
            do_sample=not greedy,
            num_beams=1,
            use_cache=True,
            eos_token_id=EOS,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            repetition_penalty=1.0,
            logits_processor=LogitsProcessorList([tracer]),
        )
        if not greedy:
            kwargs.update(temperature=1.0, top_k=0, top_p=1.0)
        if stop_at_assignment:
            kwargs["stopping_criteria"] = StoppingCriteriaList([stopper])
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with (
            torch.random.fork_rng(devices=devices),
            self.model.disable_adapter() if frozen else nullcontext(),
        ):
            torch.random.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            sequences = self.model.generate(**inputs, **kwargs)
            if return_fence:
                return_fence()
            tracer.finish(sequences)
        lps = torch.stack(tracer.logprobs, 1).cpu().tolist()
        entropies = torch.stack(tracer.entropies, 1).cpu().tolist()
        rows = []
        for i in range(n):
            suffix = sequences[i, width:].tolist()
            end = next((j for j, t in enumerate(suffix) if t in EOS), None)
            if end is not None:
                suffix = suffix[: end + 1]
            ids = list(prefix) + suffix
            rows.append(
                dict(
                    case_id=case["case_id"],
                    text=self.decode(ids),
                    response_ids=ids,
                    prompt_ids=prompt,
                    tokens=len(ids),
                    new_tokens=len(suffix),
                    conditioning_prefix_ids=list(prefix),
                    seed=seed,
                    sample_index=i,
                    stopped_with_EOS=end is not None,
                    reached_cap=end is None and len(ids) >= 2048,
                    response_end_reason=(
                        "EOS"
                        if end is not None
                        else stopper.reason or ("native_cap" if len(ids) >= 2048 else "fresh_limit")
                    ),
                    token_logprobs=lps[i][: len(suffix)],
                    token_entropies=entropies[i][: len(suffix)],
                    frozen=frozen,
                    private_premises=hint is not None,
                    forced=forced is not None,
                    visual_tokens=visual,
                    input_tokens=len(prompt),
                    training_min_pixels=self.training_min_pixels,
                    training_max_pixels=self.training_max_pixels,
                )
            )
        raw = torch.stack(tracer.raw)[:, 0] if capture else None
        return (rows, raw, stopper.slot)

    @torch.no_grad()
    def plan(self, case, H, C, *, seed, departure_seeds=None, reference=False, return_fence=None):
        rows, raw, _ = self.draw(
            case,
            H,
            seed=seed,
            limit=len(C),
            greedy=True,
            frozen=reference,
            forced=C,
            capture=True,
            return_fence=return_fence,
        )
        return self._finish_plan(rows, raw, H, C, departure_seeds)

    @torch.no_grad()
    def plan_many(self, requests):
        draws = []
        for original in requests:
            request = dict(original)
            H, C = (list(request["H"]), list(request["C"]))
            departure_seeds = request.get("departure_seeds")
            sink = request.get("return_sink")
            converted = {}

            def consume(result, H=H, C=C, seeds=departure_seeds, sink=sink, converted=converted):
                plan = self._finish_plan(result[0], result[1], H, C, seeds)
                converted["plan"] = plan
                if sink is not None:
                    sink(plan)

            draws.append(
                dict(
                    case=request["case"],
                    prefix=H,
                    seed=request["seed"],
                    limit=len(C),
                    greedy=True,
                    frozen=request.get("reference", False),
                    forced=C,
                    capture=True,
                    return_fence=request.get("return_fence"),
                    return_sink=consume,
                    _converted_plan=converted,
                )
            )
        converted = [draw.pop("_converted_plan") for draw in draws]
        self.draw_many(draws)
        return [value["plan"] for value in converted]

    def _finish_plan(self, rows, raw, H, C, departure_seeds):
        assert rows[0]["response_ids"] == H + C
        lw, lf, lp, departures = event_log_masses(raw, C)
        if not torch.isfinite(lf) or abs(float(torch.logaddexp(lw, lf))) > 1e-10:
            raise FloatingPointError("Invalid event partition mass.")
        plan = dict(
            trunk=list(H),
            block=list(C),
            logw=float(lw),
            logf=float(lf),
            logodds=float(lw - lf),
            token_logprobs=lp.tolist(),
            departure_logs=departures.tolist(),
        )
        draws = (
            sample_departures(raw, H, C, float(lf), departures.tolist(), departure_seeds)
            if departure_seeds
            else []
        )
        return dict(plan=plan, departures=draws, forced_record=rows[0])
