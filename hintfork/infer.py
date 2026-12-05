import hashlib
import json
import os
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import time
import torch
from .acceleration import prepare
from .core.communication import Communication
from .core.eval_attempt_budget import bounded_router_class
from .core.eval_pair_router import Router
from .core.runtime import HintForkActor
from .data import load_inputs
from .distributed import setup
from .eval_inputs import released_evaluation_input
from .io import append, atomic_json, read_json, rows, sha, write_rows
from .lora import restore
from .model import Actor

Engine = bounded_router_class(Router)


def physical_batches(actor, cases, batch_size=32, max_positions=32768):
    lengths = []
    for case in cases:
        prepared = actor.prepare([case], evaluation=True, on_device=False)
        lengths.append(int(prepared["input_ids"].shape[-1]))
    from .batching import partitions

    families = defaultdict(list)
    for indices in partitions(lengths, max_rows=batch_size, max_positions=max_positions):
        group = dict(
            case_ids=[cases[i]["case_id"] for i in indices],
            width=max(lengths[i] for i in indices),
        )
        families[len(indices)].append(group)
    ordered = sorted(
        families.values(),
        key=lambda groups: -sum(len(g["case_ids"]) * g["width"] for g in groups),
    )
    return [group for family in ordered for group in sorted(family, key=lambda g: -g["width"])]


def remaining_pair_count(batches, left_shape, right_shape, engine):
    count, position = 0, 0
    while position + 1 < len(batches):
        left, right = batches[position : position + 2]
        if engine.can_pair(left[0], left[1], right[0], right[1]):
            position += 2
        elif (
            len(left[0]) == left_shape[0]
            and left[1] <= left_shape[1]
            and len(right[0]) == right_shape[0]
            and right[1] <= right_shape[1]
        ):
            count += 1
            position += 2
        else:
            position += 1
    return count


def evaluate(
    dataset,
    split,
    adapter,
    output,
    model,
    *,
    actor=None,
    communication=None,
    batch_size=32,
    decoder=None,
):
    mmk_id = dataset == "mmk" and split == "id"
    if decoder is None:
        decoder = "transformers" if mmk_id else "accelerated"
    if decoder not in ("transformers", "accelerated"):
        raise ValueError(f"Unknown inference decoder: {decoder}")
    accelerated = decoder == "accelerated"
    if communication is None:
        world, rank, local = setup()
        communication = Communication(world, rank)
    else:
        world, rank = (communication.world, communication.rank)
        local = int(os.environ.get("LOCAL_RANK", "0"))
    adapter = Path(adapter)
    if adapter.is_dir():
        adapter = adapter / "adapters.pt"
    identity = sha(adapter)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    public = load_inputs(dataset, split)
    if split == "ood" or (mmk_id and not accelerated):
        public = [released_evaluation_input(row) for row in public]
    public_by_id = {row["case_id"]: row for row in public}
    contract = dict(
        dataset=dataset,
        split=split,
        adapter_sha256=identity,
        public_sha256=hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest(),
        world=world,
        batch_size=batch_size,
        max_prefill_positions=32768,
        greedy=True,
        max_new_tokens=2048,
        decoder="shape_family_pair_overlap" if accelerated else "transformers_greedy",
    )
    fixed_groups = None
    if mmk_id and not accelerated and batch_size == 32:
        layout = Path(__file__).with_name("mmk_id_batches.json")
        by_rank = read_json(layout)
        all_groups = [group for rank_groups in by_rank for group in rank_groups]
        if {qid for group in all_groups for qid in group["case_ids"]} == set(public_by_id):
            fixed_groups = by_rank[rank] if world == len(by_rank) else all_groups[rank::world]
            contract["batch_layout_sha256"] = sha(layout)

    def bind():
        path = output / "inference.json"
        if path.exists() and read_json(path) != contract:
            raise ValueError("The output belongs to a different inference configuration.")
        atomic_json(path, contract)

    communication.root_call(bind)
    if actor is None:
        if accelerated:
            config = dict(min_pixels=3136, max_pixels=401408)
            actor = HintForkActor(config, model_path=model, device=f"cuda:{local}")
            prepare(actor)
        else:
            actor = Actor(model_path=model, device=f"cuda:{local}", evaluation_only=True)
    restore(actor.model, torch.load(adapter, map_location="cpu", weights_only=True))
    selected = public[rank::world]
    if fixed_groups is not None:
        selected = [public_by_id[qid] for group in fixed_groups for qid in group["case_ids"]]
    response_file = output / f"responses.rank{rank:03d}.jsonl"
    previous = rows(response_file) if response_file.exists() else []
    known = {row["case_id"]: row for row in previous}
    if len(known) != len(previous) or set(known) - {row["case_id"] for row in selected}:
        raise ValueError("The saved responses do not match this inference shard.")
    layout_file = output / f"batches.rank{rank:03d}.json"
    if layout_file.exists():
        groups = read_json(layout_file)
        if fixed_groups is not None and groups != fixed_groups:
            raise ValueError("The saved batches differ from the released MMK12 ID layout.")
    else:
        groups = (
            physical_batches(actor, selected, batch_size) if fixed_groups is None else fixed_groups
        )
        atomic_json(layout_file, groups)
    by_id = {row["case_id"]: row for row in selected}
    planned = [qid for group in groups for qid in group["case_ids"]]
    if len(planned) != len(selected) or set(planned) != set(by_id):
        raise ValueError("The saved inference batches differ from the input cases.")
    if any(
        not group["case_ids"]
        or len(group["case_ids"]) > batch_size
        or type(group["width"]) is not int
        or group["width"] <= 0
        or len(group["case_ids"]) * group["width"] > 32768
        for group in groups
    ):
        raise ValueError("Invalid physical inference batch.")
    batches = [([by_id[qid] for qid in group["case_ids"]], group["width"]) for group in groups]
    returns = output / f"returns.rank{rank:03d}"

    def retain(parts):
        for part in parts:
            index, answers = part["index"], part["rows"]
            if type(index) is not int or not 0 <= index < len(batches):
                raise ValueError("Invalid retained inference batch index.")
            ids = [row["case_id"] for row in batches[index][0]]
            if [row["case_id"] for row in answers] != ids:
                raise RuntimeError("The decoder returned a different set of input cases.")
            for row in answers:
                qid = row["case_id"]
                if qid in known and known[qid] != row:
                    raise RuntimeError("Retained inference responses disagree.")
                known[qid] = row

    for file in sorted(returns.glob("batch_*.json")):
        saved = read_json(file)
        if saved["adapter_sha256"] != identity:
            raise ValueError("A retained batch belongs to another adapter.")
        retain(saved["batches"])

    def completed(index):
        present = [row["case_id"] in known for row in batches[index][0]]
        if any(present) and not all(present):
            raise ValueError("A retained physical inference batch is incomplete.")
        return all(present)

    engine = (
        Engine(actor, identity, output / f"decoder.rank{rank:03d}.jsonl") if accelerated else None
    )
    try:
        with actor.evaluation_head() if accelerated else nullcontext():
            index = 0
            recent_single = None
            while index < len(batches):
                batch, width = batches[index]
                if completed(index):
                    recent_single = None
                    index += 1
                    continue
                began = time.monotonic()
                paired = (
                    accelerated
                    and index + 1 < len(batches)
                    and not completed(index + 1)
                    and engine.can_pair(batch, width, *batches[index + 1])
                )
                if not accelerated:
                    base_model = actor.model.get_base_model().model
                    if hasattr(base_model, "rope_deltas"):
                        base_model.rope_deltas = None
                    answer_groups = [actor.generate(batch, evaluation=True)]
                elif paired:
                    next_batch, next_width = batches[index + 1]
                    answer_groups = engine.generate_pair([batch, next_batch], [width, next_width])
                    if len(answer_groups) != 2:
                        raise RuntimeError("The decoder returned an incomplete physical pair.")
                else:
                    answer_groups = [engine.generate(batch, width=width)]
                execution = dict(engine.last_execution) if accelerated else {"decoder": decoder}
                parts = [
                    dict(index=index + j, rows=answer) for j, answer in enumerate(answer_groups)
                ]
                retain(parts)
                atomic_json(
                    returns / f"batch_{index:04d}.json",
                    dict(adapter_sha256=identity, batches=parts),
                )
                append(
                    output / f"timing.rank{rank:03d}.jsonl",
                    dict(
                        rows=sum(map(len, answer_groups)),
                        tokens=sum(row["tokens"] for answer in answer_groups for row in answer),
                        seconds=time.monotonic() - began,
                        execution=execution,
                    ),
                )
                if paired:
                    recent_single = None
                    index += 2
                    continue
                if not accelerated:
                    index += 1
                    continue
                future = [batches[j] for j in range(index + 1, len(batches)) if not completed(j)]
                answers = answer_groups[0]
                if not engine.attempted and engine.last_original is not None:
                    eligible = sum(len(part) == len(batch) and w <= width for part, w in future)
                    engine.qualify(
                        batch, answers, original_fsynced=True, remaining_batches=eligible
                    )
                if recent_single is not None and execution.get("optimized"):
                    old_batch, old_width, old_answers, old_execution = recent_single
                    if old_execution.get("optimized"):
                        count = remaining_pair_count(
                            future, (len(old_batch), old_width), (len(batch), width), engine
                        )
                        engine.qualify_pair(
                            [old_batch, batch],
                            [old_width, width],
                            [old_answers, answers],
                            [old_execution, execution],
                            original_fsynced=True,
                            remaining_pairs=count,
                        )
                recent_single = (batch, width, answers, execution)
                index += 1
    finally:
        if accelerated:
            engine.close()
    write_rows(response_file, (known[row["case_id"]] for row in selected))

    def combine():
        mapping = {}
        for index in range(world):
            file = output / f"responses.rank{index:03d}.jsonl"
            for row in rows(file) if file.exists() else []:
                if row["case_id"] in mapping:
                    raise RuntimeError("Duplicate case IDs across inference shards.")
                mapping[row["case_id"]] = row
        if set(mapping) != {row["case_id"] for row in public}:
            raise RuntimeError("Complete every inference shard before scoring.")
        destination = output / "responses.jsonl"
        write_rows(destination, (mapping[row["case_id"]] for row in public))
        atomic_json(
            output / "complete.json",
            dict(rows=len(mapping), responses_sha256=sha(destination), adapter_sha256=identity),
        )

    communication.gather_root(True)
    communication.root_call(combine)
    return output / "responses.jsonl"
