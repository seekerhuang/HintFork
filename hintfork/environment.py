import importlib.metadata as metadata
import json

TRANSFORMERS_COMMIT = "c472755e79aac54d675845bff5e5c821c21260af"


def assert_hintfork_environment():
    expected = {
        "torch": "2.11.0",
        "torchvision": "0.26.0",
        "tokenizers": "0.22.2",
        "Pillow": "12.2.0",
    }
    actual = {name: metadata.version(name) for name in expected}
    for name, version in expected.items():
        assert actual[name].split("+", 1)[0] == version, f"{name} must match HintFork ({version})."
    direct = json.loads(metadata.distribution("transformers").read_text("direct_url.json") or "{}")
    assert (
        direct.get("vcs_info", {}).get("commit_id") == TRANSFORMERS_COMMIT
    ), "Transformers must match the pinned HintFork source commit."
    return dict(actual, transformers_commit=TRANSFORMERS_COMMIT)
