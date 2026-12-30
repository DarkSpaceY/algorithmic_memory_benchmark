"""Task registry and deterministic, index-addressable synthetic samples."""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import random
from typing import Any, Callable

@dataclass(frozen=True)
class Difficulty:
    size: int = 16
    vocab: int = 64
    memory: int = 8
    delay: int = 4
    noise: int = 4
    queries: int = 3
    depth: int = 3
    updates: int = 4
    composition: str = "train"

    def __post_init__(self):
        for name in ("size", "vocab", "memory", "queries", "depth", "updates"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.vocab < 2 or min(self.delay, self.noise) < 0:
            raise ValueError("vocab >= 2, nonnegative delay/noise required")
        if self.composition not in ("train", "ood"):
            raise ValueError("invalid composition mode")

@dataclass
class Sample:
    task: str
    input: Any
    target: Any
    trace: Any = None
    metadata: dict | None = None

    def as_dict(self): return asdict(self)

@dataclass(frozen=True)
class Task:
    name: str
    category: str
    generator: Callable
    core: bool
    axes: tuple
    trace: bool

REGISTRY: dict[str, Task] = {}

def family(category, names, *, core=(), axes=None, traces=()):
    """Register a family function f(task, rng, difficulty, trace) -> (input,target,trace)."""
    def decorate(fn):
        for name in names.split():
            if name in REGISTRY: raise ValueError(f"duplicate task {name}")
            REGISTRY[name] = Task(name, category, fn, name in core,
                                  tuple((axes or {}).get(name, ("size", "vocab"))), name in traces)
        return fn
    return decorate

def stable_seed(*parts):
    return int.from_bytes(hashlib.blake2b(json.dumps(parts, separators=(",", ":")).encode(), digest_size=16).digest(), "big")

def generate(task: str, *, index=0, seed=42, split="train", difficulty=None, return_trace=False, epoch=0):
    if index < 0 or epoch < 0: raise ValueError("negative index/epoch")
    d = difficulty or Difficulty()
    spec = REGISTRY[task]
    rng = random.Random(stable_seed(seed, split, epoch, index, task))
    x, y, trace = spec.generator(task, rng, d, return_trace and spec.trace)
    return Sample(task, x, y, trace if return_trace and spec.trace else None,
                  {"index": index, "seed": seed, "split": split, "epoch": epoch, "difficulty": asdict(d)})

def values(r, n, v): return [r.randrange(v) for _ in range(n)]
def pack(x, y, trace=None): return x, y, trace
