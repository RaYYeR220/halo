"""Start a long training or eval job on the deployed ``maru-gpu`` app, so it runs to its end with no client attached.

A call made from ``modal run`` belongs to an ephemeral app: Modal stops it once the local entrypoint returns or the
client goes away, ``--detach`` and ``.spawn()`` included. A function of a deployed app does not depend on the client.

    modal deploy modal_app/gpu.py          # once per code change: snapshots this checkout into the app
    python modal_app/launch.py train --run-name arm-v-3 --config configs/maru/gptoss20b-arm-v.yaml \
        --gpu B200:2 --cpu 8 --module maru.train --timeout-min 260 \
        --pre "python -m maru.data.to_halo --splits train --variants B --out data/maru"
    python modal_app/launch.py eval --model unsloth/gpt-oss-20b-BF16 --name base-s1 --seed 1         --splits heldout --variants B
    python modal_app/launch.py general --model /runs/arm-w-f1/checkpoint-40 --name arm-w-f1-40

Follow a job with ``modal app logs maru-gpu``. A run's summary and logs land in ``/runs/<run>/log`` on ``maru-runs``,
an eval's results.json, trajectories and logs in ``/runs/eval/<name>``, a general check's general.json and replies in
``/runs/general/<name>``.
"""

import argparse
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu import CHECKOUT, _entry, _eval_settings, _general_settings, _gpu_count  # noqa: E402

APP = "maru-gpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="job", required=True)
    train = sub.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--run-name", required=True)
    train.add_argument("--gpu", default="B200:2")
    train.add_argument("--script", default="")
    train.add_argument("--module", default="")
    train.add_argument("--overrides", default="")
    train.add_argument("--pre", default="")
    train.add_argument("--timeout-min", type=int, default=45)
    train.add_argument("--servers", type=int, default=1)
    train.add_argument("--server-tp", type=int, default=1)
    train.add_argument("--server-extra", default="")
    train.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    train.add_argument("--cpu", type=float, default=8.0)
    evaluate = sub.add_parser("eval", help="bash maru/eval.sh <model> /runs/eval/<name> <seed> on one GPU")
    evaluate.add_argument("--model", required=True, help="a Hub id or a merged checkpoint on the volume")
    evaluate.add_argument("--name", required=True)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--splits", default="", help="space-separated; empty scores every split")
    evaluate.add_argument("--variants", default="", help="space-separated; empty scores B and D")
    evaluate.add_argument("--limit", type=int, default=0, help="rows per set, 0 = all")
    evaluate.add_argument("--workers", type=int, default=64)
    evaluate.add_argument("--gpu", default="B200")
    evaluate.add_argument("--cpu", type=float, default=16.0)
    evaluate.add_argument("--timeout-min", type=int, default=120)
    general = sub.add_parser(
        "general", help="bash maru/general_check.sh <model> /runs/general/<name> <seed> on one GPU"
    )
    general.add_argument("--model", required=True, help="a Hub id or a merged checkpoint on the volume")
    general.add_argument("--name", required=True)
    general.add_argument("--seed", type=int, default=0)
    general.add_argument("--limit", type=int, default=0, help="items per set, 0 = the whole fixed sets")
    general.add_argument("--workers", type=int, default=128)
    general.add_argument("--gpu", default="B200")
    general.add_argument("--cpu", type=float, default=8.0)
    general.add_argument("--timeout-min", type=int, default=45)
    args = parser.parse_args()
    if args.job in ("eval", "general"):
        _gpu_count(args.gpu)
        timeout_s = args.timeout_min * 60
        if args.job == "eval":
            settings = _eval_settings(args.splits, args.variants, args.limit, args.workers)
        else:
            settings = _general_settings(args.limit, args.workers)
        job = modal.Function.from_name(APP, f"{args.job}_job").with_options(
            gpu=args.gpu, timeout=timeout_s, cpu=args.cpu
        )
        call = job.spawn(args.model, args.name, args.seed, settings, timeout_s)
        sys.stdout.write(f"spawned {args.job} {args.name} on deployed {APP}: function call {call.object_id}\n")
        return

    if not (CHECKOUT / args.config).is_file():
        raise SystemExit(f"{args.config} is not a file of this checkout")
    timeout_s = args.timeout_min * 60
    job = modal.Function.from_name(APP, "train_job").with_options(gpu=args.gpu, timeout=timeout_s, cpu=args.cpu)
    call = job.spawn(
        gpu_count=_gpu_count(args.gpu),
        entry=_entry(args.script, args.module),
        config=args.config,
        overrides=args.overrides,
        run_name=args.run_name,
        timeout_s=timeout_s,
        pre=args.pre,
        servers=args.servers,
        server_tp=args.server_tp,
        server_extra=args.server_extra,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sys.stdout.write(f"spawned {args.run_name} on deployed {APP}: function call {call.object_id}\n")


if __name__ == "__main__":
    main()
