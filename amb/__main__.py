"""Unified CLI: data, model discovery, training and evaluation."""
import argparse
import json
import inspect
from . import REGISTRY
from .dataset import from_config, export_jsonl


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def nonnegative_int(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return n


def positive_float(value):
    import math
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return n


def json_object(value):
    try:
        result = json.loads(value)
        if not isinstance(result, dict):
            raise ValueError("expected JSON object")
        json.dumps(result, allow_nan=False)
        return result
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def task_selection(tasks):
    if tasks and tasks[0] in ("core", "all"):
        if len(tasks) != 1:
            raise ValueError("core/all must be specified alone")
        return tasks[0]
    return tasks


def data_options(parser):
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--tasks", nargs="+", help="task names, or core / all")
    parser.add_argument("--trace", action="store_true", default=None)


def model_options(parser):
    data_options(parser)
    parser.add_argument("--model", required=True, help="registered model name (see amb models)")
    parser.add_argument("--model-args", type=json_object, default={},
                        help="JSON object of constructor overrides (new models only)")
    parser.add_argument("--max-context", type=positive_int,
                        help="shortcut for model_args.max_context (new models only)")
    parser.add_argument("--device", help="cpu, cuda, cuda:0, etc. Default: CUDA if available")
    parser.add_argument("--seed", type=nonnegative_int, default=42,
                        help="model initialization and loader seed; dataset seed comes from config")


def build_parser():
    p = argparse.ArgumentParser(description="Algorithmic & Memory Benchmark")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list dataset tasks")
    sub.add_parser("models", help="discover registered model names and constructor arguments")
    for cmd in ("sample", "export"):
        q = sub.add_parser(cmd)
        data_options(q)
        q.add_argument("--split", default="train")
        q.add_argument("--count", type=nonnegative_int)
        if cmd == "export":
            q.add_argument("--output", required=True)

    q = sub.add_parser("train", help="train any registered model")
    model_options(q)
    q.add_argument("--steps", type=positive_int, default=10)
    q.add_argument("--batch-size", type=positive_int, default=4)
    q.add_argument("--num-workers", type=nonnegative_int, default=0)
    q.add_argument("--lr", type=positive_float, default=3e-4)
    q.add_argument("--checkpoint", help="explicit output path; default is an auto-named file under weights/")
    q.add_argument("--weights-dir", default="weights",
                   help="directory for automatic checkpoint names (default: weights/)")

    q = sub.add_parser("evaluate", aliases=["eval"], help="evaluate any registered model")
    model_options(q)
    group = q.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", help="load a trained checkpoint")
    group.add_argument("--untrained", action="store_true", help="explicitly evaluate randomly initialized model")
    q.add_argument("--split", nargs="+", default=["test"], help="one or more configured splits")
    count = q.add_mutually_exclusive_group()
    count.add_argument("--count", type=positive_int, default=10, help="samples per split (default: 10)")
    count.add_argument("--full", action="store_true", help="use entire configured split")
    q.add_argument("--max-new-tokens", type=positive_int, default=512)
    q.add_argument("--output", help="optional new JSON report path (no overwrite)")
    return p


def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    try:
        if a.command == "list":
            for name, t in REGISTRY.items():
                print(f"{t.category:28s} {name:30s} {'CORE' if t.core else 'EXT'} {'TRACE' if t.trace else '-'}")
            return
        if a.command == "models":
            from .models import discover_models
            for name, constructor in sorted(discover_models().items()):
                print(f"{name:24s} {inspect.signature(constructor)}")
            return
        a.tasks = task_selection(a.tasks)
        if a.command in ("sample", "export"):
            ds = from_config(a.config, a.split, a.tasks, return_trace=a.trace)
            if a.count is not None:
                ds.num_samples = a.count
            if a.command == "export":
                export_jsonl(ds, a.output)
            else:
                for i in range(min(len(ds), a.count if a.count is not None else 1)):
                    print(json.dumps(ds.sample(i).as_dict(), ensure_ascii=False))
            return
        if a.max_context is not None:
            if "max_context" in a.model_args:
                p.error("specify max_context through only one option")
            a.model_args["max_context"] = a.max_context
        from . import runner
        if a.command == "train":
            runner.train(a)
        else:
            if a.checkpoint and a.model_args:
                p.error("checkpoint evaluation uses saved model config; omit model overrides")
            if len(set(a.split)) != len(a.split):
                p.error("duplicate evaluation split")
            if a.full:
                a.count = None
            runner.evaluate(a)
    except (ValueError, TypeError, KeyError, ImportError, FileExistsError, FileNotFoundError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
