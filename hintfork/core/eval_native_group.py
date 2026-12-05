import torch
from hintfork.model import FloatHead
from hintfork.core import decode_backend as decode

VERSION = "evaluation_inputs_original_order_existing_qualified_PhysicalGroup_v1"
MAX_NEW_TOKENS = 2048


@torch.no_grad()
def generate(actor, cases, return_fence=None, *, options=None):
    if not cases:
        raise ValueError("A physical evaluation batch must contain cases.")
    model = actor.model
    if not isinstance(model.get_base_model().lm_head, FloatHead):
        raise ValueError("Call inside the original FP32 actor.evaluation_head() context.")
    actor._last_generation_returned = False
    original_prepare = actor.prepare
    local_prepare = actor.__dict__.get("prepare")
    had_local_prepare = "prepare" in actor.__dict__
    original_config = actor.config
    original_options = actor._generation_options
    body = model.get_base_model().model
    had_rope, old_rope = (hasattr(body, "rope_deltas"), getattr(body, "rope_deltas", None))
    missing = object()
    vision_cache = actor.__dict__.get("_vision_cache", missing)
    group = None
    modes = [(module, module.training) for module in model.modules()]
    checkpointing = [
        (module, module.gradient_checkpointing)
        for module in model.modules()
        if hasattr(module, "gradient_checkpointing")
    ]
    use_cache = getattr(model.config, "use_cache", missing)
    configuration = model.generation_config
    previous_compile = configuration.disable_compile
    report = dict(
        version=VERSION,
        complete=False,
        physical_rows=len(cases),
        original_request_order=[c["case_id"] for c in cases],
    )
    try:
        actor.__dict__.pop("_vision_cache", None)

        def evaluation_prepare(part, *, evaluation=False, on_device=True):
            return original_prepare(part, evaluation=True, on_device=on_device)

        actor.prepare = evaluation_prepare
        actor.config = dict(original_config, visual_budget=8192)
        actor._generation_options = dict(original_options, record_entropy=False)
        if options is not None:
            actor._generation_options.update(options)
        configuration.disable_compile = True
        if had_rope:
            body.rope_deltas = None
        model.eval()
        model.config.use_cache = True
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        requests = [
            dict(case=case, prefix=[], seed=index, limit=MAX_NEW_TOKENS, n=1, greedy=True)
            for index, case in enumerate(cases)
        ]
        prepared = decode.prepare_requests(actor, requests)
        group = decode.PhysicalGroup(actor, prepared, "batched_icdf_v1", actor._generation_options)

        def done():
            if group.stream is not None:
                torch.cuda.current_stream(actor.device).wait_stream(group.stream)
            return group.done()

        while not done():
            group.capture_if_needed()
            if not done():
                group.launch()
        report.update(
            physical_steps=group.steps,
            graph_replays=group.replays,
            prompt_width=group.state.width,
            qualifications=list(group.gates),
            graph_events=list(group.graph_events),
            graph_fallback=group.graph_fallback,
            window_rejected=group.window_rejected,
            folded_rejected=group.folded_rejected,
            record_entropy=group.state.record_entropy,
        )
        actor._last_generation_returned = True
        if return_fence is not None:
            return_fence([c["case_id"] for c in cases])
        returned = dict(group.records())
        result = []
        for index, case in enumerate(cases):
            row = returned[index][0][0]
            ids = row["response_ids"]
            eos = row["stopped_with_EOS"]
            result.append(
                dict(
                    case_id=case["case_id"],
                    benchmark=case.get("benchmark"),
                    text=actor.processor.tokenizer.decode(ids, skip_special_tokens=True),
                    response_ids=ids,
                    prompt_ids=row["prompt_ids"],
                    tokens=len(ids),
                    stopped_with_EOS=eos,
                    reached_cap=not eos and len(ids) == MAX_NEW_TOKENS,
                )
            )
        report["complete"] = True
        return result
    finally:
        try:
            if group is not None:
                group.close()
        finally:
            if hasattr(model, "_cache"):
                del model._cache
            if had_local_prepare:
                actor.prepare = local_prepare
            elif "prepare" in actor.__dict__:
                del actor.prepare
            actor.config, actor._generation_options = (original_config, original_options)
            if vision_cache is not missing:
                actor._vision_cache = vision_cache
            if had_rope:
                body.rope_deltas = old_rope
            configuration.disable_compile = previous_compile
            if use_cache is missing:
                if hasattr(model.config, "use_cache"):
                    del model.config.use_cache
            else:
                model.config.use_cache = use_cache
            for module, mode in modes:
                module.training = mode
            for module, value in checkpointing:
                module.gradient_checkpointing = value
            actor._last_eval_native_group_report = report
