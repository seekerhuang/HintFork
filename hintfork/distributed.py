from datetime import timedelta
import os
import torch
import torch.distributed as dist


def setup():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Inference requires a CUDA GPU.")
    torch.cuda.set_device(local)
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    if world > 1:
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda", local), timeout=timedelta(hours=2)
        )
    return (world, rank, local)


def close():
    if dist.is_initialized():
        dist.destroy_process_group()
