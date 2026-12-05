from .io import data_path, data_root, rows


def load_inputs(dataset, split):
    if split not in ("id", "ood"):
        raise ValueError(split)
    name = "ood" if split == "ood" else dataset
    public = rows(data_root() / "eval" / f"{name}.public.jsonl")
    if len({row["case_id"] for row in public}) != len(public):
        raise ValueError("Public inputs must contain unique case IDs.")
    return public


def load_split(dataset, split):
    public = load_inputs(dataset, split)
    name = "ood" if split == "ood" else dataset
    labels = {row["case_id"]: row for row in rows(data_root() / "eval" / f"{name}.labels.jsonl")}
    if {row["case_id"] for row in public} != set(labels):
        raise ValueError("Public inputs and labels must contain the same case IDs.")
    aliases = data_root() / "answer_aliases" / f"{dataset}.{split}.jsonl"
    if aliases.exists():
        for row in rows(aliases):
            label = labels[row["case_id"]]
            if not row.get("proof"):
                raise ValueError("An answer correction requires its recorded justification.")
            label["accepted_answers"] = row["accepted_answers"]
            if "corrected_reference_answer" in row:
                label["original_answer"] = label["answer"]
                label["answer"] = row["corrected_reference_answer"]
                label["reference_erratum"] = row["proof"]
            if row.get("input_ambiguous"):
                label["input_ambiguous"] = True
            if "reference_unit_override" in row:
                label["original_official_reference_unit"] = label.get("official_reference_unit")
                label["official_reference_unit"] = row["reference_unit_override"]
    return public, labels


def absolute_case(row):
    row = dict(row)
    row["images"] = [
        dict(image, path=str(data_path(image["path"]))) for image in row.get("images", [])
    ]
    row["image_paths"] = [image["path"] for image in row["images"]]
    if row["image_paths"]:
        row["image_path"] = row["image_paths"][0]
    return row
