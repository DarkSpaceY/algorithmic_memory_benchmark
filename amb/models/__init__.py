"""Model plugin registry. Model modules are discovered lazily, without a manual list.

Each public .py module in this package may register a model using @register_model.
Models implement forward(input_ids, attention_mask=None) -> logits [B,T,V] and expose
a JSON-serializable .config dict accepted by the registered constructor.
"""
from importlib import import_module
from pkgutil import iter_modules
import re
from typing import Callable

MODEL_REGISTRY: dict[str, Callable] = {}


def register_model(name: str):
    """Register a constructor; duplicate names are rejected."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"invalid model name {name!r}; use lowercase snake_case")
    def decorate(constructor):
        if not callable(constructor):
            raise TypeError("model constructor must be callable")
        if name in MODEL_REGISTRY:
            raise ValueError(f"duplicate model name: {name}")
        MODEL_REGISTRY[name] = constructor
        return constructor
    return decorate


def discover_models():
    """Import public model modules in deterministic order.

    Only code already installed in this trusted package is executed. Import
    failures are explicit (including an optional model's missing dependency).
    Python's import cache makes repeated discovery idempotent.
    """
    for info in sorted(iter_modules(__path__), key=lambda i: i.name):
        if info.ispkg or info.name.startswith("_"):
            continue
        try:
            import_module(f"{__name__}.{info.name}")
        except ImportError as exc:
            raise ImportError(f"cannot load model module {info.name}: {exc}") from exc
    return dict(MODEL_REGISTRY)


def list_models():
    return sorted(discover_models())


def create_model(name, **kwargs):
    models = discover_models()
    if name not in models:
        raise ValueError(f"unknown model {name!r}; available: {', '.join(sorted(models))}")
    model = models[name](**kwargs)
    if not isinstance(getattr(model, "config", None), dict):
        raise TypeError(f"{name} must expose a config dict")
    return model
