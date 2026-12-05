from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from types import MethodType
import weakref
import torch
from ..data import absolute_case
from ..model import SYSTEM


class TensorLRU:

    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.values = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key):
        value = self.values.pop(key, None)
        if value is None:
            self.misses += 1
            return None
        self.values[key] = value
        self.hits += 1
        return value[0]

    def put(self, key, value):

        def size(x):
            if isinstance(x, torch.Tensor):
                return x.numel() * x.element_size()
            if isinstance(x, dict):
                return sum((size(v) for v in x.values()))
            if isinstance(x, (tuple, list)):
                return sum(map(size, x))
            return 0

        amount = size(value)
        previous = self.values.pop(key, None)
        if previous:
            self.bytes -= previous[1]
        if amount > self.max_bytes or self.max_bytes <= 0:
            return
        while self.values and self.bytes + amount > self.max_bytes:
            _, (_, removed) = self.values.popitem(last=False)
            self.bytes -= removed
        self.values[key] = (value, amount)
        self.bytes += amount

    def clear(self):
        self.values.clear()
        self.bytes = 0


def input_identity(actor, case, evaluation=False):
    case = absolute_case(case)
    images = []
    for image in case["images"]:
        path = Path(image["path"])
        stat = path.stat()
        images.append((str(path), stat.st_size, stat.st_mtime_ns))
    visual = (
        images,
        case.get("image_mask_seed"),
        evaluation,
        actor.training_min_pixels,
        actor.training_max_pixels,
    )
    public = (
        case.get("public_prompt", case.get("question")),
        case.get("system_prompt", SYSTEM),
        visual,
    )
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return (digest(public), digest(visual))


class FrozenVisionCache:

    def __init__(self, model, max_bytes):
        self.model = model
        self.cache = TensorLRU(max_bytes)
        self.bindings = {}
        self.parameter_version = None
        self.installed = False
        base = model.get_base_model().model
        visual = getattr(base, "visual", None)
        if visual is None or not hasattr(base, "get_image_features"):
            return
        if any(
            (
                p.requires_grad
                for name, p in visual.named_parameters()
                if not name.startswith("merger.")
            )
        ):
            return
        self.visual, self.base = (visual, base)
        self.previous = base.get_image_features
        owner = self

        def features(module, pixel_values, image_grid_thw=None, **kwargs):
            return owner.forward(pixel_values, image_grid_thw, **kwargs)

        base.get_image_features = MethodType(features, base)
        self.installed = True

    def bind(self, inputs, identities):
        pixels = inputs.get("pixel_values")
        if not self.installed or pixels is None:
            return
        token = id(pixels)
        owner_ref = weakref.ref(self)

        def expired(_):
            owner = owner_ref()
            if owner is not None:
                owner.bindings.pop(token, None)

        self.bindings[token] = (weakref.ref(pixels, expired), tuple(identities))

    def forward(self, pixels, grid, **kwargs):
        binding = self.bindings.get(id(pixels))
        if (
            binding is None
            or binding[0]() is not pixels
            or grid is None
            or kwargs
            or (self.cache.max_bytes <= 0)
        ):
            return self.previous(pixels, grid, **kwargs)
        signature = tuple(
            (
                (id(p), p._version, p.data_ptr(), str(p.dtype), str(p.device))
                for name, p in self.visual.named_parameters()
                if not name.startswith("merger.")
            )
        )
        if signature != self.parameter_version:
            self.cache.clear()
            self.parameter_version = signature
        key = (
            binding[1],
            tuple(pixels.shape),
            str(pixels.dtype),
            str(pixels.device),
            tuple(map(tuple, grid.detach().cpu().tolist())),
        )
        cached = self.cache.get(key)
        if cached is None:
            with torch.no_grad():
                original = self.previous(pixels, grid)
                hidden = original.last_hidden_state.detach()
                window_index, _ = self.visual.get_window_index(grid)
                reverse = torch.argsort(window_index)
                sizes = (grid.prod(-1) // self.visual.spatial_merge_size**2).tolist()
            cached = (hidden, reverse, sizes)
            self.cache.put(key, cached)
        hidden, reverse, sizes = cached
        merged = self.visual.merger(hidden)[reverse, :]
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        output = BaseModelOutputWithPooling(
            last_hidden_state=hidden, pooler_output=torch.split(merged, sizes)
        )
        if cached is not None and "original" in locals():
            if not all(
                (
                    torch.equal(a.detach(), b.detach())
                    for a, b in zip(output.pooler_output, original.pooler_output)
                )
            ):
                self.cache.clear()
                raise RuntimeError("Frozen vision cache numerical qualification failed.")
        return output


def cached_prepare(actor, cases, *, evaluation=False, on_device=True):
    from ..model import Actor

    if len(cases) != 1 or evaluation:
        return Actor.prepare(actor, cases, evaluation=evaluation, on_device=on_device)
    if not hasattr(actor, "_input_cache"):
        actor._input_cache = TensorLRU(
            getattr(actor, "_generation_options", {}).get("input_cache_bytes", 512 * 1024**2)
        )
    case = dict(cases[0])
    prefix = list(case.pop("assistant_prefix_ids", []))
    key, visual_key = input_identity(actor, case, evaluation)
    stored = actor._input_cache.get(key)
    if stored is None:
        stored = Actor.prepare(actor, [case], evaluation=evaluation, on_device=False)
        stored = {name: value.detach().clone() for name, value in stored.items()}
        actor._input_cache.put(key, stored)
    batch = {name: value.clone() for name, value in stored.items()}
    if prefix:
        extra = torch.tensor([prefix], dtype=torch.long)
        batch["input_ids"] = torch.cat((batch["input_ids"], extra), -1)
        batch["attention_mask"] = torch.nn.functional.pad(
            batch["attention_mask"], (0, len(prefix)), value=1
        )
        if "mm_token_type_ids" in batch:
            batch["mm_token_type_ids"] = torch.nn.functional.pad(
                batch["mm_token_type_ids"], (0, len(prefix)), value=0
            )
    assert batch["input_ids"].shape[-1] + 2048 <= 8192, "Never silently truncate public inputs."
    if on_device:
        batch = {name: value.to(actor.device) for name, value in batch.items()}
    if hasattr(actor, "_vision_cache"):
        actor._vision_cache.bind(batch, [visual_key])
    if not hasattr(actor, "_prepared_visual_keys"):
        actor._prepared_visual_keys = {}
    token = id(batch["input_ids"])
    owner_ref = weakref.ref(actor)

    def expired(_):
        owner = owner_ref()
        if owner is not None:
            owner._prepared_visual_keys.pop(token, None)

    actor._prepared_visual_keys[token] = (weakref.ref(batch["input_ids"], expired), visual_key)
    return batch
