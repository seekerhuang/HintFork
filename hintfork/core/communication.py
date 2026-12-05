from datetime import timedelta
import torch.distributed as dist


class Communication:

    def __init__(self, world, rank, *, group=None):
        self.world, self.rank = (world, rank)
        self.group = group
        if group is not None:
            return
        if world > 1:
            self.group = (
                dist.group.WORLD
                if dist.get_backend() == "gloo"
                else dist.new_group(
                    backend="gloo", **{"timeout": timedelta(hours=6)} if world == 4 else {}
                )
            )

    def gather_root(self, value):
        if self.world == 1:
            return [value]
        result = [None] * self.world if self.rank == 0 else None
        dist.gather_object(value, result, dst=0, group=self.group)
        return result

    def broadcast(self, value):
        if self.world == 1:
            return value
        items = [value]
        dist.broadcast_object_list(items, src=0, group=self.group)
        return items[0]

    def root_call(self, function):
        result = None
        if self.rank == 0:
            try:
                result = dict(ok=True, value=function())
            except Exception as error:
                result = dict(ok=False, error_type=type(error).__name__, message=str(error))
        result = self.broadcast(result)
        if not result["ok"]:
            raise RuntimeError(f"Rank 0 {result['error_type']}: {result['message']}")
        return result["value"]
