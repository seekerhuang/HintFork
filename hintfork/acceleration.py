import os


def configure():
    defaults = {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "HINTFORK_LORA_DUAL_STREAM": "1",
        "HINTFORK_EXACT_LORA_EPILOGUE": "1",
        "HINTFORK_STREAM_FENCES": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def prepare(actor, max_rows=64, max_prefill=49152):
    actor.set_generation_backend(
        "batched_icdf_v1",
        max_batch_rows=max_rows,
        max_prefill_tokens=max_prefill,
        mix_prefix_tail_batches=False,
    )
