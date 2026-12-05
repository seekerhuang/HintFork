from collections import deque
import torch
from hintfork.model import FloatHead
from hintfork.core import decode_backend as decode

VERSION = "independent_existing_physical_eval_groups_stream_overlap_v1"
MAX_NEW_TOKENS = 2048


@torch.no_grad()
def generate(actor, batches, return_fence=None, *, concurrent_groups=2, options=None):
    batches = [list(batch) for batch in batches]
    if not batches or any((not batch for batch in batches)):
        raise ValueError("Nonempty physical batches required.")
    if concurrent_groups not in (1, 2):
        raise ValueError("At most two existing groups may overlap.")
    ids = [case["case_id"] for batch in batches for case in batch]
    if len(ids) != len(set(ids)):
        raise ValueError("Every evaluation case belongs to exactly one physical batch.")
    model = actor.model
    if not isinstance(model.get_base_model().lm_head, FloatHead):
        raise ValueError("Keep the current FP32 evaluation head.")
    actor._last_generation_returned = False
    original_prepare = actor.prepare
    had_local_prepare = "prepare" in actor.__dict__
    local_prepare = actor.__dict__.get("prepare")
    original_config, original_options = (actor.config, actor._generation_options)
    missing = object()
    vision = actor.__dict__.get("_vision_cache", missing)
    body = model.get_base_model().model
    had_rope, rope = (hasattr(body, "rope_deltas"), getattr(body, "rope_deltas", None))
    modes = [(module, module.training) for module in model.modules()]
    checkpointing = [
        (module, module.gradient_checkpointing)
        for module in model.modules()
        if hasattr(module, "gradient_checkpointing")
    ]
    had_cache = hasattr(model.config, "use_cache")
    cache = getattr(model.config, "use_cache", None)
    configuration = model.generation_config
    compile_flag = configuration.disable_compile
    pending = deque(enumerate(batches))
    live = []
    answers = {}
    reports = []
    report = dict(
        version=VERSION,
        complete=False,
        requested_concurrent_groups=concurrent_groups,
        original_physical_case_ids=[[case["case_id"] for case in batch] for batch in batches],
        physical_reports=reports,
        maximum_live_groups=0,
    )
    try:
        actor.__dict__.pop("_vision_cache", None)

        def prepare(cases, *, evaluation=False, on_device=True):
            return original_prepare(cases, evaluation=True, on_device=on_device)

        actor.prepare = prepare
        actor.config = dict(original_config, visual_budget=8192)
        actor._generation_options = dict(original_options, record_entropy=False)
        if options is not None:
            actor._generation_options.update(options)
        configuration.disable_compile = True
        model.eval()
        model.config.use_cache = True
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()

        def done(group):
            if group.stream is not None:
                torch.cuda.current_stream(actor.device).wait_stream(group.stream)
            return group.done()

        def finish(index, group):
            returned = dict(group.records())
            rows = []
            for item, case in enumerate(batches[index]):
                native = returned[item][0][0]
                response = native["response_ids"]
                eos = native["stopped_with_EOS"]
                rows.append(
                    dict(
                        case_id=case["case_id"],
                        benchmark=case.get("benchmark"),
                        text=actor.processor.tokenizer.decode(response, skip_special_tokens=True),
                        response_ids=response,
                        prompt_ids=native["prompt_ids"],
                        tokens=len(response),
                        stopped_with_EOS=eos,
                        reached_cap=not eos and len(response) == MAX_NEW_TOKENS,
                    )
                )
            answers[index] = rows
            reports.append(
                dict(
                    index=index,
                    physical_rows=len(rows),
                    prompt_width=group.state.width,
                    physical_steps=group.steps,
                    graph_replays=group.replays,
                    qualifications=list(group.gates),
                    graph_fallback=group.graph_fallback,
                    window_rejected=group.window_rejected,
                    folded_rejected=group.folded_rejected,
                )
            )
            group.close()

        while pending or live:
            for index, group in list(live):
                if done(group):
                    finish(index, group)
                    live.remove((index, group))
            while pending and len(live) < concurrent_groups:
                index, cases = pending.popleft()
                requests = [
                    dict(case=case, prefix=[], seed=i, limit=MAX_NEW_TOKENS, n=1, greedy=True)
                    for i, case in enumerate(cases)
                ]
                prepared = decode.prepare_requests(actor, requests)
                group = decode.PhysicalGroup(
                    actor, prepared, "batched_icdf_v1", actor._generation_options
                )
                try:
                    storage = {
                        tensor.data_ptr()
                        for layer in group.state.cache.layers
                        for tensor in (layer.keys, layer.values)
                    }
                    for _, other in live:
                        assert group.state.cache is not other.state.cache
                        assert not storage.intersection(
                            (
                                tensor.data_ptr()
                                for layer in other.state.cache.layers
                                for tensor in (layer.keys, layer.values)
                            )
                        ), "Live physical groups must never alias KV storage."
                except BaseException:
                    group.close()
                    raise
                live.append((index, group))
                report["maximum_live_groups"] = max(report["maximum_live_groups"], len(live))
            for _, group in live:
                if not done(group):
                    group.capture_if_needed()
            for _, group in live:
                if not done(group):
                    group.launch()
        actor._last_generation_returned = True
        if return_fence is not None:
            return_fence(ids)
        report["complete"] = True
        return [answers[index] for index in range(len(batches))]
    finally:
        try:
            for _, group in live:
                if group.stream is not None:
                    torch.cuda.current_stream(actor.device).wait_stream(group.stream)
                group.close()
        finally:
            if hasattr(model, "_cache"):
                del model._cache
            if had_local_prepare:
                actor.prepare = local_prepare
            elif "prepare" in actor.__dict__:
                del actor.prepare
            actor.config, actor._generation_options = (original_config, original_options)
            if vision is not missing:
                actor._vision_cache = vision
            if had_rope:
                body.rope_deltas = rope
            configuration.disable_compile = compile_flag
            if had_cache:
                model.config.use_cache = cache
            elif hasattr(model.config, "use_cache"):
                del model.config.use_cache
            for module, mode in modes:
                module.training = mode
            for module, value in checkpointing:
                module.gradient_checkpointing = value
            actor._last_eval_overlap_report = report
