import ctypes
import ctypes.util
from functools import lru_cache
from pathlib import Path
import torch

VERSION = "BF16_source_FP32_head_FP64_probabilities_v1"
SOFTMAX_ROWS = 32


def configure_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


@lru_cache(maxsize=1)
def _cublas():
    candidates = list(
        (Path(torch.__file__).resolve().parent.parent / "nvidia/cublas/lib").glob("libcublas.so.*")
    )
    found = ctypes.util.find_library("cublas")
    if found:
        candidates.append(found)
    if not candidates:
        raise RuntimeError("cuBLAS is required for the B head in this older Torch environment.")
    lib = ctypes.CDLL(str(candidates[0]))
    p, i = (ctypes.c_void_p, ctypes.c_int)
    lib.cublasGemmEx.argtypes = [p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i]
    lib.cublasGemmEx.restype = i
    lib.cublasSetStream_v2.argtypes = [p, p]
    lib.cublasSetStream_v2.restype = i
    for name in ("cublasGetMathMode", "cublasGetPointerMode_v2"):
        fn = getattr(lib, name)
        fn.argtypes = [p, ctypes.POINTER(i)]
        fn.restype = i
    for name in ("cublasSetMathMode", "cublasSetPointerMode_v2"):
        fn = getattr(lib, name)
        fn.argtypes = [p, i]
        fn.restype = i
    return lib


def project(hidden, low_weight, *, _force_cublas=False):
    assert low_weight.dtype == torch.bfloat16
    x = hidden.reshape(-1, hidden.shape[-1]).to(torch.bfloat16).contiguous()
    assert x.device == low_weight.device and low_weight.is_contiguous()
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type != "cuda":
            result = x.float().mm(low_weight.float().t())
        elif not _force_cublas and "out_dtype" in (torch.mm.__doc__ or ""):
            result = torch.mm(x, low_weight.t(), out_dtype=torch.float32)
        else:
            lib = _cublas()
            with torch.cuda.device(x.device):
                handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
                stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
                code = lib.cublasSetStream_v2(handle, stream)
                if code:
                    raise RuntimeError(f"cublasSetStream failed: {code}")
                result = torch.empty(
                    (len(x), len(low_weight)), dtype=torch.float32, device=x.device
                )
                alpha, beta = (ctypes.c_float(1.0), ctypes.c_float(0.0))
                mode, pointer = (ctypes.c_int(), ctypes.c_int())
                for name, arg in [
                    ("cublasGetMathMode", ctypes.byref(mode)),
                    ("cublasGetPointerMode_v2", ctypes.byref(pointer)),
                ]:
                    code = getattr(lib, name)(handle, arg)
                    if code:
                        raise RuntimeError(f"{name} failed: {code}")
                try:
                    for name, value in [("cublasSetMathMode", 16), ("cublasSetPointerMode_v2", 0)]:
                        code = getattr(lib, name)(handle, value)
                        if code:
                            raise RuntimeError(f"{name} failed: {code}")
                    code = lib.cublasGemmEx(
                        handle,
                        1,
                        0,
                        len(low_weight),
                        len(x),
                        x.shape[-1],
                        ctypes.byref(alpha),
                        ctypes.c_void_p(low_weight.data_ptr()),
                        14,
                        x.shape[-1],
                        ctypes.c_void_p(x.data_ptr()),
                        14,
                        x.shape[-1],
                        ctypes.byref(beta),
                        ctypes.c_void_p(result.data_ptr()),
                        0,
                        len(low_weight),
                        68,
                        99,
                    )
                finally:
                    lib.cublasSetMathMode(handle, mode.value)
                    lib.cublasSetPointerMode_v2(handle, pointer.value)
                if code:
                    raise RuntimeError(f"BF16/FP32 cuBLAS GemmEx failed: {code}")
    return result.reshape(*hidden.shape[:-1], low_weight.shape[0])


class _Project(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, low_weight):
        assert weight.dtype == torch.float32 and (not weight.requires_grad)
        ctx.save_for_backward(weight)
        ctx.shape, ctx.dtype = (hidden.shape, hidden.dtype)
        return project(hidden, low_weight)

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        with torch.autocast(device_type=grad.device.type, enabled=False):
            dx = grad.reshape(-1, grad.shape[-1]).float().mm(weight)
        return (dx.reshape(ctx.shape).to(ctx.dtype), None, None)


class FrozenHead(torch.nn.Module):

    def __init__(self, head):
        super().__init__()
        assert getattr(head, "bias", None) is None
        self.weight = torch.nn.Parameter(head.weight.detach().float(), requires_grad=False)
        self.register_buffer(
            "low_weight", head.weight.detach().to(torch.bfloat16), persistent=False
        )
        self.return_hidden = False

    def forward(self, hidden):
        if self.return_hidden:
            return hidden
        return _Project.apply(hidden, self.weight, self.low_weight)


class Float64Scores:

    def __call__(self, input_ids, scores):
        return scores.double()


class _LogProbs(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, labels, temperature):
        x, y = (logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        ctx.save_for_backward(logits, labels)
        ctx.temperature = temperature
        out = torch.empty(len(y), dtype=torch.float64, device=x.device)
        for i in range(0, len(y), SOFTMAX_ROWS):
            z = x[i : i + SOFTMAX_ROWS].double() / temperature
            out[i : i + SOFTMAX_ROWS] = z.log_softmax(-1).gather(-1, y[i : i + SOFTMAX_ROWS, None])[
                :, 0
            ]
        return out.reshape(labels.shape)

    @staticmethod
    def backward(ctx, grad):
        logits, labels = ctx.saved_tensors
        x, y, g = (logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), grad.reshape(-1))
        dx = torch.empty_like(x)
        for i in range(0, len(y), SOFTMAX_ROWS):
            block = -(x[i : i + SOFTMAX_ROWS].double() / ctx.temperature).softmax(-1)
            block.scatter_add_(
                1,
                y[i : i + SOFTMAX_ROWS, None],
                torch.ones_like(y[i : i + SOFTMAX_ROWS, None], dtype=block.dtype),
            )
            dx[i : i + SOFTMAX_ROWS] = (block * g[i : i + SOFTMAX_ROWS, None] / ctx.temperature).to(
                x.dtype
            )
        return (dx.reshape(logits.shape), None, None)


def logprobs_from_logits(logits, labels, temperature=1.0, **kwargs):
    return _LogProbs.apply(logits, labels, float(temperature))


class _Entropy(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, temperature):
        ctx.save_for_backward(logits)
        ctx.temperature = temperature
        x = logits.reshape(-1, logits.shape[-1])
        out = torch.empty(len(x), dtype=torch.float64, device=x.device)
        for i in range(0, len(x), SOFTMAX_ROWS):
            lp = (x[i : i + SOFTMAX_ROWS].double() / temperature).log_softmax(-1)
            out[i : i + SOFTMAX_ROWS] = -(lp.exp() * lp).sum(-1)
        return out.reshape(logits.shape[:-1])

    @staticmethod
    def backward(ctx, grad):
        (logits,) = ctx.saved_tensors
        x, g = (logits.reshape(-1, logits.shape[-1]), grad.reshape(-1))
        dx = torch.empty_like(x)
        for i in range(0, len(x), SOFTMAX_ROWS):
            lp = (x[i : i + SOFTMAX_ROWS].double() / ctx.temperature).log_softmax(-1)
            p = lp.exp()
            h = -(p * lp).sum(-1, keepdim=True)
            dx[i : i + SOFTMAX_ROWS] = (
                -p * (lp + h) * g[i : i + SOFTMAX_ROWS, None] / ctx.temperature
            ).to(x.dtype)
        return (dx.reshape(logits.shape), None)


def entropy_from_logits(logits, temperature=1.0, **kwargs):
    return _Entropy.apply(logits, float(temperature))
