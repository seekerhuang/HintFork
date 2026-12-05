from types import MethodType
import torch
import triton
import triton.language as tl
from hintfork.lora import OwnedLinear, RESIDUAL_CHUNK_ROWS, add_residual_inplace

VERSION = "inference_LoRA_two_BF16_roundings_v1"
BLOCK = 1024


@triton.jit(do_not_specialize=["n_elements"])
def _epilogue(y_pointer, delta_pointer, n_elements, SCALE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = index < n_elements
    base = tl.load(y_pointer + index, valid, other=0).to(tl.float32)
    raw_delta = tl.load(delta_pointer + index, valid, other=0).to(tl.float32)
    scaled = raw_delta * SCALE
    rounded_delta = scaled.to(tl.bfloat16, fp_downcast_rounding="rtne")
    summed = base + rounded_delta.to(tl.float32)
    result = summed.to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(y_pointer + index, result, valid)


def supported_outputs(y, raw_delta):
    return (
        y.device.type == "cuda"
        and raw_delta.device == y.device
        and (y.dtype == torch.bfloat16)
        and (raw_delta.dtype == torch.float32)
        and (y.shape == raw_delta.shape)
        and y.is_contiguous()
        and raw_delta.is_contiguous()
    )


def fused_add_(y, raw_delta):
    if torch.is_grad_enabled():
        raise RuntimeError("The fused LoRA epilogue is inference-only.")
    if not supported_outputs(y, raw_delta):
        raise ValueError("The fused epilogue requires contiguous CUDA BF16/FP32 output tensors.")
    count = y.numel()
    if count:
        _epilogue[triton.cdiv(count, BLOCK),](
            y,
            raw_delta,
            count,
            SCALE=2.0,
            BLOCK_SIZE=BLOCK,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return y


def _forward(original, module, x, *args, **kwargs):
    if (
        torch.is_grad_enabled()
        or module.disable_adapters
        or x.device.type != "cuda"
        or (x.dtype != torch.bfloat16)
        or (module.scaling.get("default") != 2.0)
        or (type(module.base_layer) is not torch.nn.Linear)
    ):
        return original(x, *args, **kwargs)
    assert not module.merged and module.active_adapters == ["default"]
    assert not module.use_dora.get("default", False)
    y = module.base_layer(x, *args, **kwargs)
    with torch.autocast(device_type=x.device.type, enabled=False):
        raw_delta = module.lora_B["default"](module.lora_A["default"](x.float()))
    if supported_outputs(y, raw_delta):
        return fused_add_(y, raw_delta)
    bounded = x.numel() // x.shape[-1] > RESIDUAL_CHUNK_ROWS
    with torch.autocast(device_type=x.device.type, enabled=False):
        delta = raw_delta.mul_(2.0) if bounded else raw_delta * 2.0
    return add_residual_inplace(y, delta) if bounded else y + delta.to(y.dtype)


class Installation:

    def __init__(self, model):
        self._patches = []
        targets = [module for module in model.modules() if isinstance(module, OwnedLinear)]
        if any((getattr(module, "_exact_epilogue_candidate", False) for module in targets)):
            raise RuntimeError("The exact epilogue candidate is already installed.")
        for module in targets:
            original = module.forward
            had_local = "forward" in module.__dict__
            prior_local = module.__dict__.get("forward")

            def forward(current, x, *args, _original=original, **kwargs):
                return _forward(_original, current, x, *args, **kwargs)

            module.forward = MethodType(forward, module)
            module._exact_epilogue_candidate = True
            self._patches.append((module, had_local, prior_local))
        self.modules = len(self._patches)

    def remove(self):
        for module, had_local, prior_local in reversed(self._patches):
            if had_local:
                module.forward = prior_local
            else:
                del module.forward
            del module._exact_epilogue_candidate
        self._patches.clear()

    def receipt(self):
        return dict(
            version=VERSION,
            modules=self.modules,
            block=BLOCK,
            num_warps=4,
            scale=2.0,
            enable_fp_fusion=False,
            inference_only=True,
            intermediate_residual_rounding="FP32 scale then BF16 round-to-nearest-even",
            output_rounding="BF16 base plus BF16 residual, FP32 addition then BF16 round-to-nearest-even",
            unchanged="Base linear, both FP32 adapter module GEMMs, parameter objects, grad-enabled forward, frozen-adapter path",
            torch=str(torch.__version__),
            triton=triton.__version__,
        )

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.remove()


def install(model):
    return Installation(model)
