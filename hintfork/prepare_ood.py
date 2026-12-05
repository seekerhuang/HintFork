from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image
from .io import atomic_json, sha, write_rows

MATHVISTA_URL = "https://raw.githubusercontent.com/lupantech/MathVista/452b0f83e0079029fb48d1d1b606d3954d812db1/data/testmini.json"
MATHVISTA_SHA256 = "ab0148dca9d401c31cc47f29b3826eec28a76ff155a1c0878d81e8daf0413480"
COUNTS = dict(mathverse=3940, mathvista=1000, mathvision=3040, wemath=1740, hallubench=951)


def mathvista_query(row):
    if row["question_type"] == "multi_choice":
        hint = "Please answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
    elif row["answer_type"] == "integer":
        hint = "Please answer the question requiring an integer answer and provide the final value, e.g., 1, 2, 3, at the end."
    elif row["answer_type"] == "list":
        hint = "Please answer the question requiring a Python list as an answer and provide the final list, e.g., [1, 2, 3], [1.2, 1.3, 1.4], at the end."
    elif row["answer_type"] == "float" and row["precision"] == 1:
        hint = "Please answer the question requiring a floating-point number with one decimal place and provide the final value, e.g., 1.2, 1.3, 1.4, at the end."
    elif row["answer_type"] == "float" and row["precision"] == 2:
        hint = "Please answer the question requiring a floating-point number with two decimal places and provide the final value, e.g., 1.23, 1.34, 1.45, at the end."
    else:
        raise ValueError("Unsupported MathVista answer format.")
    question = row["question"]
    if row["unit"]:
        question += f" (Unit: {row['unit']})"
    query = f"Hint: {hint}\nQuestion: {question}"
    if row["choices"]:
        query += "\nChoices:\n" + "\n".join(
            f"({chr(65 + i)}) {value}" for i, value in enumerate(row["choices"])
        )
    return query.strip()


def prepare(source, destination, mathvista_metadata=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if mathvista_metadata is None:
        import httpx

        response = httpx.get(MATHVISTA_URL, timeout=60, follow_redirects=True)
        response.raise_for_status()
        metadata = response.content
    else:
        metadata = Path(mathvista_metadata).read_bytes()
    if hashlib.sha256(metadata).hexdigest() != MATHVISTA_SHA256:
        raise ValueError("MathVista metadata differs from the pinned original release.")
    vista = json.loads(metadata)

    def read(name):
        return json.loads((source / name).read_text())

    public, labels, cache = [], [], {}
    image_directory = destination / "images"
    image_directory.mkdir(parents=True, exist_ok=True)

    def picture(path):
        path = Path(path)
        if path not in cache:
            digest = sha(path)
            target = image_directory / (digest + ".img")
            if target.exists():
                if sha(target) != digest:
                    raise ValueError(f"An existing image differs from its checksum: {target.name}")
            else:
                shutil.copyfile(path, target)
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                pixels = hashlib.sha256(rgb.tobytes()).hexdigest()
            cache[path] = dict(
                sha256=digest,
                width=width,
                height=height,
                pixel_sha256=pixels,
                path="data/images/" + target.name,
            )
        return cache[path]

    def add(benchmark, index, source_id, prompt, answer, image, question=None, **attributes):
        source_id = str(source_id)
        identity = f"NoisyAuthorV1:{benchmark}:{index:05d}:{source_id}"
        image = picture(image)
        row = dict(
            case_id=identity,
            benchmark=benchmark,
            source_id=source_id,
            question=prompt if question is None else question,
            public_prompt=prompt,
            public_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            choices=attributes.pop("choices", []),
            **attributes,
        )
        row.setdefault("family_group_id", f"{benchmark}:image:{image['pixel_sha256']}")
        order = (
            "case_id",
            "benchmark",
            "source_id",
            "question",
            "public_prompt",
            "public_prompt_sha256",
            "choices",
            "question_type",
            "answer_type",
            "unit",
            "precision",
            "family_group_id",
            "problem_version",
            "problem_index",
        )
        row = {key: row[key] for key in order if key in row}
        row.update(images=[image], image_paths=[image["path"]])
        public.append(row)
        labels.append(
            dict(
                case_id=identity, benchmark=benchmark, answer=str(answer), role="LOCAL_SCORING_ONLY"
            )
        )

    for index, row in enumerate(read("mathverse/testmini.json")):
        add(
            "mathverse",
            index,
            row["sample_index"],
            row["query_cot"],
            row["answer"],
            source / "mathverse/images" / row["image"],
            question=row["question_for_eval"],
            question_type=row["question_type"],
            family_group_id=f"mathverse:problem:{row['problem_index']}",
            problem_version=row["problem_version"],
            problem_index=row["problem_index"],
        )
    for index, key in enumerate(sorted(vista, key=int)):
        row = vista[key]
        answer = row["answer"]
        if row["question_type"] == "multi_choice":
            answer = chr(65 + row["choices"].index(answer))
        add(
            "mathvista",
            index,
            row["pid"],
            mathvista_query(row),
            answer,
            source / "mathvista" / row["image"],
            choices=row["choices"] or [],
            question_type=row["question_type"],
            answer_type=row["answer_type"],
            unit=row["unit"],
            precision=float(row["precision"]) if row["precision"] is not None else None,
        )
    csv.field_size_limit(16 * 1024**2)
    with (source / "mathvision/MathVision.tsv").open(encoding="utf-8") as stream:
        for index, row in enumerate(csv.DictReader(stream, delimiter="\t")):
            identity = str(int(row["index"]))
            add(
                "mathvision",
                index,
                identity,
                row["question"],
                row["answer"],
                source / "mathvision/images" / (identity + ".jpg"),
            )
    for index, row in enumerate(read("wemath/testmini.json")):
        add(
            "wemath",
            index,
            row["ID"] + "@" + row["key"],
            f"{row['question']}\n\nOptions: {row['option']}",
            row["answer"],
            source / "wemath/images" / row["image_path"],
            question_type="multi-choice",
            answer_type="option_letter",
        )
    index = 0
    for row in read("hallubench/HallusionBench.json"):
        if not row["filename"]:
            continue
        question = row["question"]
        if "?" in question:
            question = question.split("?")[:-1][0]
        question += "? You final answer can only be \\boxed{yes} or \\boxed{no}."
        add(
            "hallubench",
            index,
            f"{row['set_id']}_{row['figure_id']}_{row['question_id']}",
            question,
            "yes" if int(row["gt_answer"]) == 1 else "no",
            source / "hallubench/images" / row["filename"].replace("./", ""),
            question_type="yes_no",
            answer_type="yes_no",
        )
        index += 1
    counts = dict(Counter(row["benchmark"] for row in public))
    if counts != COUNTS or len({row["case_id"] for row in public}) != 10671:
        raise ValueError(
            "The original OOD bundle must contain the complete five evaluation splits."
        )
    outputs = {}
    for kind, values in (("public", public), ("labels", labels)):
        path = destination / "eval" / f"ood.{kind}.jsonl"
        if path.exists():
            existing = [json.loads(line) for line in path.open() if line.strip()]
            if existing != values:
                raise FileExistsError(f"Existing OOD {kind} data differ from the original bundle.")
        else:
            write_rows(path, values)
        outputs[kind + "_sha256"] = sha(path)
    receipt = dict(
        rows=len(public), benchmarks=counts, mathvista_metadata_sha256=MATHVISTA_SHA256, **outputs
    )
    atomic_json(destination / "eval/ood.manifest.json", receipt)
    return receipt
