import inspect
import torch
from hintfork.core import decode_backend as decode

VERSION = "decoder_group_stream_fences_v1"


def scheduler_without_top_fence(original):
    import ast

    source = inspect.getsource(original)
    tree = ast.parse(source)
    matches = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.body) == 1 and (not node.orelse):
            item = node.body[0]
            if (
                isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Call)
                and (ast.unparse(item.value.func) == "torch.cuda.synchronize")
            ):
                matches.append(node)
    if len(matches) != 1:
        raise RuntimeError("Expected one scheduler-wide CUDA synchronization.")
    node = matches[0]
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1 : node.end_lineno] = []
    namespace = dict(original.__globals__)
    exec(compile("".join(lines), __file__, "exec"), namespace)
    return namespace["_draw_many"]


class Installation:

    def __init__(self, actor):
        if getattr(actor, "_stream_fences_candidate", False):
            raise RuntimeError("Per-group stream fence candidate already installed.")
        self.actor, self.group_type = (actor, decode.PhysicalGroup)
        self.original_scheduler = decode._draw_many
        self.original_done = self.group_type.done
        scheduler = scheduler_without_top_fence(self.original_scheduler)
        original_scheduler, original_done = (self.original_scheduler, self.original_done)
        self.group_stream_joins = 0

        def done(group):
            if (
                group.actor is actor
                and actor.device.type == "cuda"
                and (group.stream is not None)
                and (group.done_cache_step != group.steps)
            ):
                state = group.state
                host_prefix_ready = (
                    group.host_stopping
                    and state.incremental_prefix_stop
                    and (state.host_prefix_step == group.steps)
                )
                if not host_prefix_ready:
                    torch.cuda.current_stream(state.token.device).wait_stream(group.stream)
                    self.group_stream_joins += 1
            return original_done(group)

        def draw_many(actual_actor, requests):
            if actual_actor is actor and actor.device.type == "cuda":
                return scheduler(actual_actor, requests)
            return original_scheduler(actual_actor, requests)

        self.installed_scheduler, self.installed_done = (draw_many, done)
        self.group_type.done = done
        decode._draw_many = draw_many
        actor._stream_fences_candidate = True
        self.removed = False

    def receipt(self):
        return dict(
            version=VERSION,
            group_stream_joins=self.group_stream_joins,
            removed="Only top-of-scheduler device-wide synchronize",
            retained="All prefix checks, CPU stop reads, capture/qualification fences, sinks and exception fences",
            concurrency="Original physical groups/streams and launch order; per-group join before its stop read",
        )

    def remove(self):
        if self.removed:
            return
        if (
            decode._draw_many is not self.installed_scheduler
            or self.group_type.done is not self.installed_done
        ):
            raise RuntimeError("Remove later scheduler candidates before this installation.")
        decode._draw_many = self.original_scheduler
        self.group_type.done = self.original_done
        del self.actor._stream_fences_candidate
        self.removed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.remove()


def install(actor):
    return Installation(actor)
