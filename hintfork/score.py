from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .data import load_split
from .io import atomic_json, rows, sha, utc
from .scoring import matcher


def decide(row, public, label, judge=None):
    from .scoring.match_worker import match

    result = match(row, public, label)
    if judge is not None and result["pending_api"]:
        pending = result["pending_api"]
        decision = judge.resolve(pending, public)
        if decision is not None:
            if pending["stage"] == "extraction":
                result = match(row, public, label, resolved_extraction=decision)
                if result["pending_api"]:
                    pending = result["pending_api"]
                    decision = judge.resolve(pending, public)
                    if decision is not None:
                        result = matcher.apply_equivalence(
                            result, decision, cache_key=pending["cache_key"]
                        )
            else:
                result = matcher.apply_equivalence(result, decision, cache_key=pending["cache_key"])
    from .scoring.unresolved_adjudication import adjudicate

    return adjudicate(row, public, label, result, judge)


def score(dataset, split, responses, out, api=False, allow_partial=False):
    public, labels = load_split(dataset, split)
    by_id = {r["case_id"]: r for r in public}
    response_rows = rows(responses)
    mapping = {r["case_id"]: r for r in response_rows}
    assert len(mapping) == len(
        response_rows
    ), "Duplicate responses: do not silently overwrite a generation."
    if allow_partial:
        assert set(mapping) <= set(by_id)
    else:
        assert set(mapping) == set(by_id), "Complete the exact manifest before final scoring."
    expected_total = len(public)
    expected_benchmarks = Counter((p.get("benchmark") or dataset for p in public))
    public = [p for p in public if p["case_id"] in mapping]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prior = {}
    from .evaluation import scoring_contract

    contract = scoring_contract(dataset, split, responses)
    previous_contract = (
        __import__("json").loads((out / "SCORING_CONTRACT.json").read_text())
        if (out / "SCORING_CONTRACT.json").exists()
        else None
    )
    compatible = previous_contract is not None and {
        k: v for k, v in previous_contract.items() if k != "responses_sha256"
    } == {k: v for k, v in contract.items() if k != "responses_sha256"}
    if compatible and (out / "scored.jsonl").exists():
        prior = {r["case_id"]: r for r in rows(out / "scored.jsonl")}
        prior = {
            k: v
            for k, v in prior.items()
            if k in mapping
            and v["score"] is not None
            and (v.get("response_sha256") == matcher.digest(mapping[k].get("text")))
        }
    judge = None
    if api and split == "ood":
        from .judge import Judge

        judge = Judge()

    def process(case):
        cid = case["case_id"]
        if cid in prior:
            return prior[cid]
        if split == "id":
            from .scoring.reward import score_record, ScoringUnresolved

            try:
                graded = score_record(mapping[cid], {**case, **labels[cid]})
                value = dict(
                    case_id=cid,
                    benchmark=case.get("benchmark") or dataset,
                    score=graded["reward"],
                    route="reviewed_ID_MathRuler_format_compatibility",
                    verdict="correct" if graded["reward"] == 1 else "incorrect",
                    reason=graded["grading"]["reason"],
                    grading=graded["grading"],
                    pending_api=None,
                )
            except ScoringUnresolved as error:
                value = dict(
                    case_id=cid,
                    benchmark=case.get("benchmark") or dataset,
                    score=None,
                    route="shared_correctness_unresolved",
                    verdict="pending",
                    reason=str(error),
                    pending_api=None,
                )
        else:
            value = decide(mapping[cid], case, labels[cid], judge)
        value["response_sha256"] = matcher.digest(mapping[cid].get("text"))
        return value

    scored = []
    with ThreadPoolExecutor(max_workers=30 if api else 1) as pool:
        for result in pool.map(process, public):
            scored.append(result)
    temporary = out / "scored.jsonl.tmp"
    temporary.write_text(
        "".join((__import__("json").dumps(r, ensure_ascii=False) + "\n" for r in scored))
    )
    temporary.replace(out / "scored.jsonl")
    groups = defaultdict(list)
    for result in scored:
        groups[result.get("benchmark") or dataset].append(result)
    metrics = {}
    for benchmark, group in groups.items():
        complete = len(group) == expected_benchmarks[benchmark] and all(
            (r["score"] is not None for r in group)
        )
        metrics[benchmark] = dict(
            rows=len(group),
            decided=sum((r["score"] is not None for r in group)),
            correct=sum((r["score"] == 1 for r in group)),
            pending=sum((r["score"] is None for r in group)),
            accuracy=sum((r["score"] == 1 for r in group)) / len(group) if complete else None,
            routes=dict(Counter((r["route"] for r in group))),
        )
    complete = len(scored) == expected_total and all((r["score"] is not None for r in scored))
    result = dict(
        status="complete" if complete else "pending_unresolved",
        UTC=utc(),
        dataset=dataset,
        split=split,
        rows=len(scored),
        expected_rows=expected_total,
        decided=sum((r["score"] is not None for r in scored)),
        correct=sum((r["score"] == 1 for r in scored)),
        benchmarks=metrics,
        responses_sha256=sha(responses),
        scorer=(
            "reviewed_ID_MathRuler_format_compatibility"
            if split == "id"
            else "hybrid_final_answer_MathRuler010_v1"
        ),
        aggregation="equal_weight_domains",
    )
    if split == "id":
        result["accuracy"] = result["correct"] / len(scored) if complete else None
    else:
        result["five_OOD_equal_weight_macro"] = (
            sum(v["accuracy"] for v in metrics.values()) / 5 if complete else None
        )
    if split == "ood" and "hallubench" in expected_benchmarks:
        result["benchmark_scoring_policies"] = {"hallubench": matcher.HALLUSION_POLICY}
    atomic_json(out / "result.json", result)
    matcher.close()
    atomic_json(out / "SCORING_CONTRACT.json", contract)
    return result
