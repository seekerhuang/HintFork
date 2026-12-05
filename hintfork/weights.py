import fcntl
import hashlib
import os
from pathlib import Path
from .io import ROOT, atomic_json, read_json, sha

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def model_identity(path=None):
    path = Path(
        path or os.environ.get("MODEL_PATH", ROOT / "models/Qwen2.5-VL-7B-Instruct")
    ).resolve()
    receipt_path = path / "PORTABLE_MODEL_RECEIPT.json"
    assert receipt_path.is_file(), "Download the pinned model and its checksum receipt first."
    receipt = read_json(receipt_path)
    assert (
        receipt["repo"] == MODEL and receipt["revision"] == REVISION
    ), "Wrong base model/revision."
    assert receipt.get("files") and any((n.endswith(".safetensors") for n in receipt["files"]))
    paths = {name: path / name for name in receipt["files"]}
    assert all(
        (p.is_file() and p.parent == path for p in paths.values())
    ), "Missing or invalid model inventory path."
    assert {p.name for p in path.glob("*.safetensors")} == {
        n for n in paths if n.endswith(".safetensors")
    }, "Unlisted weights can change Transformers model selection."
    identity = dict(
        repo=MODEL,
        revision=REVISION,
        receipt_sha256=sha(receipt_path),
        files_sha256=receipt["files"],
    )
    stat = {n: dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for n, p in paths.items()}
    expected = dict(model_path=str(path), identity=identity, stat=stat)
    cache = Path(
        os.environ.get("HINTFORK_MODEL_VERIFICATION_CACHE", Path.home() / ".cache/hintfork/models")
    )
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(path).encode()).hexdigest()
    stamp = cache / (key + ".json")
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not stamp.exists() or read_json(stamp) != expected:
            for name, file in paths.items():
                assert sha(file) == receipt["files"][name], "Base model file changed: " + name
            assert stat == {
                n: dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                for n, p in paths.items()
            }, "Model changed during verification."
            atomic_json(stamp, expected)
    return identity
