import hashlib
from pathlib import Path

from .io import data_root, sha


def scoring_contract(dataset, split, responses):
    root = data_root()
    directory = root / "eval"
    stem = "ood" if split == "ood" else dataset
    result = dict(
        dataset=dataset,
        split=split,
        responses_sha256=sha(responses),
        public_sha256=sha(directory / f"{stem}.public.jsonl"),
        labels_sha256=sha(directory / f"{stem}.labels.jsonl"),
    )
    package = Path(__file__).resolve().parent
    sources = sorted((package / "scoring").rglob("*.py")) + [package / "score.py"]
    result["scorer_sha256"] = hashlib.sha256(
        "".join(str(path.relative_to(package)) + sha(path) for path in sources).encode()
    ).hexdigest()
    aliases = root / "answer_aliases" / f"{dataset}.{split}.jsonl"
    if aliases.exists():
        result["answer_aliases_sha256"] = sha(aliases)
    return result
