"""Shared model-independent training, checkpoint and prompt-only evaluation."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import re
import torch
from torch.nn import functional as F
from .dataset import from_config, make_loader
from .core import REGISTRY
from .metrics import Evaluator, causal_token_accuracy
from .models import create_model
from .tokenizer import ByteTokenizer


def causal_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100)


@torch.no_grad()
def greedy_completion(model, prompt, max_new_tokens=512):
    model.eval()
    device = next(model.parameters()).device
    ids = torch.tensor([prompt], device=device, dtype=torch.long)
    completion = []
    limit = model.config.get("max_context")
    for _ in range(max_new_tokens):
        if limit is not None and ids.shape[1] >= limit:
            break
        token = model(ids, attention_mask=torch.ones_like(ids))[0, -1].argmax().item()
        completion.append(token)
        if token == ByteTokenizer.eos_id:
            break
        ids = torch.cat((ids, torch.tensor([[token]], device=device)), dim=1)
    return completion


def _model(name, kwargs, device):
    model = create_model(name, **kwargs).to(device)
    if model.config.get("vocab_size") != ByteTokenizer.vocab_size:
        raise ValueError(f"model vocab_size must equal tokenizer vocab_size ({ByteTokenizer.vocab_size})")
    # Fail early if the constructor config cannot be stored/reconstructed.
    json.dumps(model.config, allow_nan=False)
    return model


def training_config(args, dataset, model, device):
    """Capture the effective settings, including defaults and resolved tasks."""
    return {
        "model_name": args.model,
        "model_config": model.config,
        "tasks": list(dataset.tasks),
        "dataset": {
            "split": dataset.split, "num_samples": len(dataset),
            "seed": dataset.seed, "size_range": list(dataset.size_range),
            "difficulty": asdict(dataset.difficulty),
            "return_trace": dataset.return_trace,
            "supervise_trace": dataset.supervise_trace,
            "max_tokens": dataset.max_tokens,
            "ood_axis": dataset.ood_axis, "ood_value": dataset.ood_value,
        },
        "training": {
            "steps": args.steps, "batch_size": args.batch_size,
            "num_workers": args.num_workers, "lr": args.lr,
            "optimizer": "AdamW", "seed": args.seed, "device": device,
        },
    }


def _slug(text, limit=48):
    """Portable filename segment, with a bounded length."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-_.")[:limit] or "run"


def default_checkpoint_path(settings, config_path, weights_dir="weights", *, started_at=None):
    """Build a readable, collision-resistant name for the effective run settings."""
    stamp = (started_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    stamp = stamp.strftime("%Y%m%dT%H%M%S%fZ")
    tasks = settings["tasks"]
    task_set = set(tasks)
    if task_set == set(REGISTRY):
        task_label = "all" + str(len(tasks))
    elif task_set == {name for name, task in REGISTRY.items() if task.core}:
        task_label = "core" + str(len(tasks))
    elif len(tasks) <= 3:
        task_label = "-".join(tasks)
    else:
        task_label = "-".join(tasks[:2]) + "-plus" + str(len(tasks)-2)
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    t = settings["training"]
    summary = f"s{t['steps']}-b{t['batch_size']}-lr{t['lr']:g}-seed{t['seed']}"
    name = (f"{_slug(task_label, 48)}__{_slug(settings['model_name'], 32)}__"
            f"{_slug(Path(config_path).stem, 24)}-{_slug(summary, 60)}-{fingerprint}__{stamp}.pt")
    return Path(weights_dir) / name


def save_checkpoint(path, name, model, step, *, settings=None, started_at=None, config_path=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": 1, "model_name": name,
               "config": model.config, "state_dict": model.state_dict(), "step": step}
    if settings is not None:
        payload["training_config"] = settings
    if started_at is not None:
        payload["started_at_utc"] = started_at.astimezone(timezone.utc).isoformat()
    if config_path is not None:
        payload["source_config"] = str(config_path)
    # Open exclusively to protect existing checkpoints, even across concurrent runs.
    with path.open("xb") as stream:
        try:
            torch.save(payload, stream)
        except Exception:
            stream.close()
            path.unlink()
            raise


def load_checkpoint(path, name, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    # Legacy v0.1 checkpoints were exclusively TinyTransformer.
    version = ckpt.get("format_version")
    if version not in (None, 1):
        raise ValueError(f"unsupported checkpoint format_version {version}")
    actual = ckpt.get("model_name", "tiny_transformer" if version is None else None)
    if actual != name:
        raise ValueError(f"checkpoint model {actual!r} does not match --model {name!r}")
    model = _model(name, ckpt["config"], device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model


def _device(device, seed):
    torch.manual_seed(seed)
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.device(resolved).type == "cpu":
        torch.set_num_threads(1)
    return resolved


def train(args):
    started_at = datetime.now(timezone.utc)
    if args.checkpoint and Path(args.checkpoint).exists():
        raise FileExistsError(args.checkpoint)
    device = _device(args.device, args.seed)
    ds = from_config(args.config, "train", args.tasks, return_trace=args.trace)
    if len(ds) == 0:
        raise ValueError("training split is empty")
    if args.trace:
        ds.return_trace = ds.supervise_trace = True
    model = _model(args.model, args.model_args, device)
    settings = training_config(args, ds, model, device)
    checkpoint = (Path(args.checkpoint) if args.checkpoint else
                  default_checkpoint_path(settings, args.config, args.weights_dir, started_at=started_at))
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    step, epoch = 0, 0
    while step < args.steps:
        ds.set_epoch(epoch)
        loader = make_loader(ds, args.batch_size, shuffle=True,
                             num_workers=args.num_workers, seed=args.seed+epoch)
        for batch in loader:
            ids, mask, labels = (batch[k].to(device) for k in
                                 ("input_ids", "attention_mask", "labels"))
            optimizer.zero_grad()
            logits = model(ids, attention_mask=mask)
            loss = causal_loss(logits, labels)
            loss.backward()
            optimizer.step()
            step += 1
            print(f"model={args.model} step={step} loss={loss.item():.4f} "
                  f"teacher_forced_accuracy={causal_token_accuracy(logits, labels):.4f}")
            if step >= args.steps:
                break
        epoch += 1
    save_checkpoint(checkpoint, args.model, model, step, settings=settings,
                    started_at=started_at, config_path=args.config)
    print(f"checkpoint={checkpoint}")
    return checkpoint


def evaluate(args):
    if args.output and Path(args.output).exists():
        raise FileExistsError(args.output)
    device = _device(args.device, args.seed)
    model = (_model(args.model, args.model_args, device) if args.untrained
             else load_checkpoint(args.checkpoint, args.model, device))
    tokenizer = ByteTokenizer()
    reports = {}
    for split in args.split:
        ds = from_config(args.config, split, args.tasks, return_trace=args.trace)
        n = min(args.count, len(ds)) if args.count is not None else len(ds)
        if n == 0:
            raise ValueError(f"empty evaluation split: {split}")
        evaluator = Evaluator()
        for i in range(n):
            sample = ds.sample(i)
            completion = greedy_completion(model, tokenizer.prompt(sample), args.max_new_tokens)
            try:
                target = tokenizer.parse_answer(completion)
                trace = None
                if tokenizer.trace_id in completion and tokenizer.answer_id in completion:
                    j, k = completion.index(tokenizer.trace_id), completion.index(tokenizer.answer_id)
                    trace = json.loads(tokenizer.decode(completion[j+1:k]))
                evaluator.add(sample, target, trace=trace)
            except (ValueError, UnicodeError, TypeError):
                evaluator.add(sample, valid=False)
        reports[split] = {"tasks": list(ds.tasks), "dataset_seed": ds.seed,
                          **evaluator.report()}
    report = {"model": args.model, "model_config": model.config,
              "checkpoint": args.checkpoint, "untrained": args.untrained,
              "config": args.config, "seed": args.seed, "device": device,
              "max_new_tokens": args.max_new_tokens, "splits": reports}
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        with Path(args.output).open("x", encoding="utf-8") as stream:
            stream.write(content+"\n")
    print(content)
    return report
