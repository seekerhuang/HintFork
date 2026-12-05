import atexit
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading


class MatchWorker:

    def __init__(self, timeout_seconds=300.0):
        self.timeout_seconds = float(timeout_seconds)
        self.process = None
        self.sequence = 0
        self.lock = threading.RLock()
        atexit.register(self.close)

    def close(self):
        with self.lock:
            process = self.process
            self.process = None
            if process is None:
                return
            try:
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()

    def match(self, record, public, label, resolved_extraction=None):
        with self.lock:
            try:
                if self.process is None:
                    self.process = subprocess.Popen(
                        [sys.executable, "-B", "-u", "-m", "hintfork.scoring.match_worker"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        bufsize=1,
                        env=dict(
                            os.environ,
                            PYTHONPATH=os.pathsep.join(
                                [
                                    str(Path(__file__).resolve().parents[2]),
                                    os.environ.get("PYTHONPATH", ""),
                                ]
                            ),
                        ),
                    )
                    if not select.select([self.process.stdout], [], [], 60)[0]:
                        raise RuntimeError("The CPU matching worker did not initialize.")
                    ready = json.loads(self.process.stdout.readline())
                    if ready.get("ready") is not True or ready.get("main_thread") is not True:
                        raise RuntimeError("Pinned matching requires an actual CPU main thread.")
                self.sequence += 1
                request = dict(
                    sequence=self.sequence,
                    record=record,
                    public=public,
                    label=label,
                    resolved_extraction=resolved_extraction,
                )
                self.process.stdin.write(
                    json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n"
                )
                self.process.stdin.flush()
                if not select.select([self.process.stdout], [], [], self.timeout_seconds)[0]:
                    raise RuntimeError(
                        "CPU matching transport exceeded its outer bound; retain unresolved work."
                    )
                response = json.loads(self.process.stdout.readline())
                if (
                    response.get("sequence") != self.sequence
                    or response.get("status") != "completed"
                ):
                    raise RuntimeError(
                        "Pinned CPU matching failed: "
                        + str(response.get("error_type", "invalid_response"))
                    )
                return response["result"]
            except (OSError, ValueError, EOFError, RuntimeError):
                self.close()
                raise


CLIENT = MatchWorker()


def match(record, public, label, resolved_extraction=None):
    if threading.current_thread() is threading.main_thread():
        from . import matcher

        return matcher.match(record, public, label, resolved_extraction)
    return CLIENT.match(record, public, label, resolved_extraction)


def serve():
    from . import matcher

    print(
        json.dumps(
            dict(ready=True, main_thread=threading.current_thread() is threading.main_thread())
        ),
        flush=True,
    )
    try:
        for line in sys.stdin:
            sequence = None
            try:
                request = json.loads(line)
                sequence = request["sequence"]
                with redirect_stdout(sys.stderr):
                    result = matcher.match(
                        request["record"],
                        request["public"],
                        request["label"],
                        request.get("resolved_extraction"),
                    )
                response = dict(status="completed", sequence=sequence, result=result)
            except Exception as error:
                response = dict(status="failed", sequence=sequence, error_type=type(error).__name__)
            print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        matcher.close()


if __name__ == "__main__":
    serve()
