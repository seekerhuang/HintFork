import math
from contextlib import contextmanager
from pathlib import Path
import re
from types import MethodType
import torch

RANK, ALPHA, SEED = (16, 32, 14161105)
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
MODULES = tuple(
    (f"model.language_model.layers.{i}.{p}" for i in range(28) for p in PROJECTIONS)
) + ("model.visual.merger.mlp.0", "model.visual.merger.mlp.2")
PARAMETER_COUNT = 40673280
RESIDUAL_CHUNK_ROWS = 512
TARGET_REGEX = "(?:model\\.(?:language_model\\.)?layers\\.[0-9]+\\.(?:self_attn\\.(?:q|k|v|o)_proj|mlp\\.(?:gate|up|down)_proj)|(?:model\\.)?visual\\.merger\\.mlp\\.(?:0|2))"


def add_residual_inplace(y, delta, chunk_rows=RESIDUAL_CHUNK_ROWS):
    assert not torch.is_grad_enabled()
    assert y.shape == delta.shape and chunk_rows > 0
    flat_y = y.view(-1, y.shape[-1])
    flat_delta = delta.view(-1, delta.shape[-1])
    for start in range(0, flat_y.shape[0], chunk_rows):
        stop = min(start + chunk_rows, flat_y.shape[0])
        flat_y[start:stop].add_(flat_delta[start:stop].to(y.dtype))
    return y


def module_dimensions(name):
    if name == "model.visual.merger.mlp.0":
        return (5120, 5120)
    if name == "model.visual.merger.mlp.2":
        return (5120, 3584)
    projection = name.rsplit(".", 1)[-1]
    return {
        "q_proj": (3584, 3584),
        "k_proj": (3584, 512),
        "v_proj": (3584, 512),
        "o_proj": (3584, 3584),
        "gate_proj": (3584, 18944),
        "up_proj": (3584, 18944),
        "down_proj": (18944, 3584),
    }[projection]


def fresh_initial_state(seed=SEED):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = {}
    for name in MODULES:
        dim_in, dim_out = module_dimensions(name)
        a = torch.empty(RANK, dim_in, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        state[name] = dict(A=a, B=torch.zeros(dim_out, RANK, dtype=torch.float32))
    validate_state(state)
    return state


def canonical_name(name):
    name = name.replace("_fsdp_wrapped_module.", "").removeprefix("base_model.model.")
    name = re.sub("\\.lora_([AB])(?:\\.default)?\\.weight$", ".\\1", name)
    if name.startswith("model.layers."):
        name = name.replace("model.layers.", "model.language_model.layers.", 1)
    if name.startswith("visual."):
        name = "model." + name
    return name


def canonical_state(value):
    if hasattr(value, "named_parameters"):
        value = [(n, p) for n, p in value.named_parameters() if p.requires_grad]
    elif isinstance(value, dict):
        if "adapters" in value:
            value = value["adapters"]
        if all((n in value and isinstance(value[n], dict) for n in MODULES)):
            value = [(n + "." + k, v) for n, ab in value.items() for k, v in ab.items()]
        else:
            value = list(value.items())
    result = {}
    for name, tensor in value:
        name = canonical_name(name)
        if not re.search("\\.[AB]$", name):
            continue
        module, letter = name.rsplit(".", 1)
        if module not in MODULES:
            raise ValueError("Unexpected trainable adapter: " + name)
        if hasattr(tensor, "full_tensor"):
            tensor = tensor.full_tensor()
        assert letter not in result.setdefault(module, {}), name
        result[module][letter] = tensor.detach().to(device="cpu", dtype=torch.float32).clone()
    validate_state(result)
    return result


def validate_state(state):
    assert set(state) == set(MODULES), set(state) ^ set(MODULES)
    count = 0
    for name, ab in state.items():
        assert set(ab) == {"A", "B"}, name
        a, b = (ab["A"], ab["B"])
        assert a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1] == RANK, name
        assert (
            a.dtype == b.dtype == torch.float32
            and torch.isfinite(a).all()
            and torch.isfinite(b).all()
        ), name
        count += a.numel() + b.numel()
    assert count == PARAMETER_COUNT, count


def assert_trainables(model):
    names = [canonical_name(n) for n, p in model.named_parameters() if p.requires_grad]
    assert len(names) == 2 * len(MODULES) and set(names) == {
        m + "." + k for m in MODULES for k in ("A", "B")
    }, names
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert sum((p.numel() for p in parameters)) == PARAMETER_COUNT
    assert all((p.dtype == torch.float32 for p in parameters))
    return parameters


def _residual_forward(self, x, *args, **kwargs):
    if self.disable_adapters:
        assert not self.merged, "Adapters must never be merged."
        return self.base_layer(x, *args, **kwargs)
    assert not self.merged and self.active_adapters == ["default"]
    y = self.base_layer(x, *args, **kwargs)
    assert not self.use_dora.get("default", False)
    bounded = not torch.is_grad_enabled() and x.numel() // x.shape[-1] > RESIDUAL_CHUNK_ROWS
    with torch.autocast(device_type=x.device.type, enabled=False):
        if bounded:
            delta = self.lora_B["default"](self.lora_A["default"](x.float()))
            delta.mul_(self.scaling["default"])
        else:
            delta = (
                self.lora_B["default"](self.lora_A["default"](x.float())) * self.scaling["default"]
            )
    if bounded:
        return add_residual_inplace(y, delta)
    return y + delta.to(y.dtype)


class OwnedLinear(torch.nn.Module):

    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.ModuleDict(
            {
                "default": torch.nn.Linear(
                    base.in_features,
                    RANK,
                    bias=False,
                    device=base.weight.device,
                    dtype=torch.float32,
                )
            }
        )
        self.lora_B = torch.nn.ModuleDict(
            {
                "default": torch.nn.Linear(
                    RANK,
                    base.out_features,
                    bias=False,
                    device=base.weight.device,
                    dtype=torch.float32,
                )
            }
        )
        self.disable_adapters = False
        self.merged = False
        self.active_adapters = ["default"]
        self.use_dora = {"default": False}
        self.scaling = {"default": ALPHA / RANK}

    forward = _residual_forward


@contextmanager
def _disable_owned(model):
    modules = [m for m in model.modules() if isinstance(m, OwnedLinear)]
    previous = [m.disable_adapters for m in modules]
    for module in modules:
        module.disable_adapters = True
    try:
        yield
    finally:
        for module, value in zip(modules, previous):
            module.disable_adapters = value


def initialize_owned(model, seed=SEED, initial_adapter=None):
    model.requires_grad_(False)
    targets = [
        (name, module) for name, module in model.named_modules() if re.fullmatch(TARGET_REGEX, name)
    ]
    assert len(targets) == len(MODULES)
    for name, module in targets:
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, OwnedLinear(module))
    model.get_base_model = MethodType(lambda self: self, model)
    model.disable_adapter = MethodType(_disable_owned, model)
    assert_trainables(model)
    restore(model, fresh_initial_state(seed))
    if initial_adapter:
        restore(
            model,
            torch.load(
                Path(initial_adapter) / "adapters.pt", map_location="cpu", weights_only=True
            ),
        )
    return model


def restore(model, state):
    state = canonical_state(state)
    with torch.no_grad():
        for n, p in model.named_parameters():
            name = canonical_name(n)
            if p.requires_grad:
                module, kind = name.rsplit(".", 1)
                assert p.shape == state[module][kind].shape
                p.copy_(state[module][kind].to(p.device))
