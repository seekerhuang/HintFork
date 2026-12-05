from hintfork.scoring import matcher
from hintfork.scoring.match_worker import match

VERSION = "one_gold_blind_extraction_after_equivalence_unresolved_v1"


def adjudicate(record, public, label, result, judge):
    old = result.get("api_resolution") or {}
    if (
        judge is None
        or result.get("score") is not None
        or old.get("stage") != "equivalence"
        or (old.get("decision", {}).get("verdict") != "unresolved")
        or (result.get("unresolved_adjudication") is not None)
        or (result.get("extraction", {}).get("resolved_extraction") is not None)
    ):
        return result
    pending = matcher._pending(
        record,
        public,
        label,
        result["extraction"],
        "extraction",
        "equivalence_unresolved_requires_gold_blind_final_answer_extraction",
    )
    if "reference_answer" in pending["request"] or pending["request"].get(
        "model_response"
    ) != matcher.response_text(record):
        raise ValueError(
            "Additional extraction must use the full unchanged response without a reference answer."
        )
    decision = judge.resolve(pending, public)
    provenance = dict(
        version=VERSION,
        original_equivalence_resolution=old,
        original_extraction=result["extraction"],
        gold_blind_extraction_cache_key=pending["cache_key"],
        extraction_decision=decision,
        maximum_additional_extraction_attempts=1,
        scope="One unchanged extraction rubric on a previously undecided equivalence result; no cap-only decision, no changed prompt, no regeneration.",
    )
    if decision is None:
        return dict(result, pending_api=pending, unresolved_adjudication=provenance)
    reviewed = match(record, public, label, resolved_extraction=decision)
    next_pending = reviewed.get("pending_api")
    if next_pending and next_pending["stage"] == "equivalence":
        equivalent = judge.resolve(next_pending, public)
        if equivalent is not None:
            reviewed = matcher.apply_equivalence(
                reviewed, equivalent, cache_key=next_pending["cache_key"]
            )
    return dict(reviewed, unresolved_adjudication=provenance)
