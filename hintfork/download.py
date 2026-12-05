from pathlib import Path, PurePosixPath
import json
import shutil
import tarfile
from tempfile import TemporaryDirectory
from .io import atomic_json, rows, sha
from .weights import MODEL, REVISION

DATA_REPOSITORY = "seekerhuang/hintfork-dataset"
DATA_REVISION = "a41fd0774078fd28b008b681ef12d759cb7bf7b5"
ADAPTER_REPOSITORY = "seekerhuang/hintfork"
ADAPTER_REVISION = "c64d0966886d708edf991c160b3af8747cd3e904"


def unpack_data(archive, manifest, destination):
    destination = Path(destination).resolve()
    if sha(archive) != manifest["archive"]["sha256"]:
        raise ValueError("The data archive differs from its manifest.")
    expected = manifest["files"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hintfork-data-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        seen = set()
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                name = member.name
                path = PurePosixPath(name)
                if (
                    not member.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or name not in expected
                    or name in seen
                    or member.size != expected[name]["bytes"]
                ):
                    raise ValueError("Unexpected data archive member.")
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if sha(target) != expected[name]["sha256"]:
                    raise ValueError(f"Data checksum mismatch: {name}")
                seen.add(name)
        if seen != set(expected):
            raise ValueError("The data archive is incomplete.")
        datasets = ("geo", "mmk")
        inputs = {f"eval/{dataset}.public.jsonl" for dataset in datasets}
        labels = {f"eval/{dataset}.labels.jsonl" for dataset in datasets}
        files = inputs | labels
        for name in sorted(inputs):
            for row in rows(staging / name):
                for image in row.get("images", []):
                    path = PurePosixPath(image["path"])
                    if path.parts and path.parts[0] == "data":
                        path = PurePosixPath(*path.parts[1:])
                    files.add(path.as_posix())
        if not files <= expected.keys():
            raise ValueError("The data archive is missing ID inputs, labels or images.")
        aliases = {
            f"answer_aliases/{dataset}.{split}.jsonl"
            for dataset in datasets
            for split in ("id", "ood")
        }
        files.update(aliases & expected.keys())
        for name in sorted(files):
            target = destination / name
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f"Data path leaves the destination: {name}")
            if target.exists() and (not target.is_file() or sha(target) != expected[name]["sha256"]):
                raise FileExistsError(f"Existing data differs from the release: {name}")
        for name in sorted(files):
            target = destination / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging / name).replace(target)
    return destination


def data(destination):
    from huggingface_hub import hf_hub_download

    manifest_path = hf_hub_download(
        DATA_REPOSITORY, "manifest.json", repo_type="dataset", revision=DATA_REVISION
    )
    manifest = json.loads(Path(manifest_path).read_text())
    archive = hf_hub_download(
        DATA_REPOSITORY,
        manifest["archive"]["filename"],
        repo_type="dataset",
        revision=DATA_REVISION,
    )
    return unpack_data(archive, manifest, destination)


def model(destination):
    from huggingface_hub import snapshot_download

    destination = Path(destination)
    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=destination,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
    )
    files = {
        file.name: sha(file)
        for file in sorted(destination.iterdir())
        if file.is_file() and file.name != "PORTABLE_MODEL_RECEIPT.json"
    }
    atomic_json(
        destination / "PORTABLE_MODEL_RECEIPT.json",
        dict(repo=MODEL, revision=REVISION, files=files),
    )
    return destination


def adapter(dataset, destination):
    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(ADAPTER_REPOSITORY, "config.json", revision=ADAPTER_REVISION)
    config = json.loads(Path(config_path).read_text())
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    result = hf_hub_download(
        ADAPTER_REPOSITORY,
        config["adapters"][dataset],
        revision=ADAPTER_REVISION,
        local_dir=destination,
    )
    return Path(result)
