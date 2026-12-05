import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(prog="hintfork")
    commands = parser.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("infer")
    infer.add_argument("--dataset", choices=("geo", "mmk"), required=True)
    infer.add_argument("--split", choices=("id", "ood"), required=True)
    infer.add_argument("--data", type=Path, required=True)
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--adapter", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--gpus", default="0")
    infer.add_argument("--batch-size", type=int, default=32)
    infer.add_argument(
        "--decoder",
        choices=("transformers", "accelerated"),
        help="MMK12 ID defaults to Transformers. Other runs default to accelerated decoding.",
    )
    score = commands.add_parser("score")
    score.add_argument("--dataset", choices=("geo", "mmk"), required=True)
    score.add_argument("--split", choices=("id", "ood"), required=True)
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--responses", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--api", action="store_true")
    download = commands.add_parser("download")
    download.add_argument("--data", type=Path)
    download.add_argument("--model", type=Path)
    download.add_argument("--adapter", choices=("geo", "mmk"))
    download.add_argument("--output", type=Path)
    prepare_ood = commands.add_parser("prepare-ood")
    prepare_ood.add_argument("--source", type=Path, required=True)
    prepare_ood.add_argument("--data", type=Path, required=True)
    prepare_ood.add_argument("--mathvista-metadata", type=Path)
    args = parser.parse_args()
    if getattr(args, "data", None) is not None:
        os.environ["HINTFORK_DATA_ROOT"] = str(args.data.resolve())
    if hasattr(args, "gpus") and "RANK" not in os.environ:
        try:
            indices = [int(index) for index in args.gpus.split(",")]
        except ValueError:
            parser.error("--gpus must be a comma-separated list of CUDA device indices.")
        if min(indices) < 0 or len(set(indices)) != len(indices):
            parser.error("--gpus must list distinct nonnegative CUDA device indices.")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = [str(index) for index in indices]
        if visible is not None:
            available = []
            for identifier in visible.split(","):
                if not (identifier.isdecimal() or identifier.startswith(("GPU-", "MIG-"))):
                    break
                available.append(identifier)
            if max(indices) >= len(available):
                parser.error("--gpus must select from the GPUs in CUDA_VISIBLE_DEVICES.")
            devices = [available[index] for index in indices]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        if len(indices) > 1:
            invocation = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={len(indices)}",
                "--module",
                "hintfork",
                *sys.argv[1:],
            ]
            return subprocess.call(invocation, env=os.environ)
    if args.command == "download":
        from . import download as files

        if sum(value is not None for value in (args.data, args.model, args.adapter)) != 1:
            parser.error("Choose one of --data, --model or --adapter.")
        if args.data:
            print(files.data(args.data))
        elif args.model:
            print(files.model(args.model))
        elif args.adapter and args.output:
            print(files.adapter(args.adapter, args.output))
        else:
            parser.error("Specify --adapter DATASET --output DIRECTORY.")
        return 0
    if args.command == "score":
        from .score import score as evaluate

        result = evaluate(args.dataset, args.split, args.responses, args.output, api=args.api)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["status"] == "complete" else 1
    if args.command == "prepare-ood":
        from .prepare_ood import prepare

        print(json.dumps(prepare(args.source, args.data, args.mathvista_metadata)))
        return 0
    from .acceleration import configure

    configure()
    from .distributed import close
    from .infer import evaluate

    try:
        evaluate(
            args.dataset,
            args.split,
            args.adapter,
            args.output,
            str(args.model.resolve()),
            batch_size=args.batch_size,
            decoder=args.decoder,
        )
    finally:
        close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
