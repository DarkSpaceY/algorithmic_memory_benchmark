# Algorithmic & Memory Benchmark (AMB)

**English** | [简体中文](README.zh-CN.md)

AMB is a Python / PyTorch framework for training and evaluating sequence models on synthetic algorithmic reasoning and memory tasks. It provides a modular task registry, a model registry, deterministic online generation, and shared training and evaluation commands.

## Features

- **120 tasks across 20 categories:** sequence, associative, selective, dynamic, compression and episodic memory; arithmetic, sorting, search, strings, data structures, graphs, dynamic programming, optimization, formal languages, logic, state tracking, program execution, composition, in-context learning and spatial reasoning.
- **40 core tasks** with independent reference-answer tests; a full [task catalog](TASKS.md) describes every generator, input/output convention and trace option.
- **100,000 main samples by default:** 80,000 train, 10,000 validation and 10,000 IID test samples, plus nine OOD suites and matched IID controls.
- **Online data generation** with configurable difficulty, stable random seeds, a byte tokenizer, PyTorch Dataset/DataLoader and JSONL export.
- **Automatic model registration**, with Transformer and GRU baselines.
- **Unified CLI** for training, checkpointing, prompt-only generation and evaluation across multiple splits.

See [References](REFERENCES.md) for research context.

## 1. Installation

Python 3.10+.

```bash
pip install -e ".[torch]"
```

For data generation and JSONL export alone, install with `pip install -e .`.

Run commands from the repository root. Every command supports the equivalent `python -m amb` form.

## 2. Quick start

```bash
# Discover tasks and models
amb list
amb models

# Inspect generated samples
amb sample --tasks copy mqar --count 4

# Train a model; the checkpoint is named automatically under weights/
amb train --model tiny_transformer --tasks copy mqar \
  --steps 100 --batch-size 8
```

The last line prints the saved checkpoint path as `checkpoint=weights/...`. Set `CHECKPOINT` to that path for evaluation:

```bash
# Replace the filename with the path printed by train.
CHECKPOINT="weights/your_checkpoint.pt"

amb eval --model tiny_transformer --checkpoint "$CHECKPOINT" \
  --tasks mqar --split iid_memory ood_memory \
  --count 100 --output results/transformer_memory.json
```

### CLI commands

| Command | Purpose |
|---|---|
| `amb list` | List registered tasks, core tier and trace support |
| `amb models` | Discover models and show constructor signatures |
| `amb sample` | Print generated samples |
| `amb export` | Export a split to JSONL |
| `amb train` | Train a model selected by name |
| `amb eval` / `amb evaluate` | Evaluate one or more splits |

Use `amb <command> --help` for options. Task selection accepts individual names, `core`, or `all`; when omitted it uses the selected data configuration.

## 3. Checkpoints and output directories

Training automatically saves weights to `weights/` relative to the working directory. The name is assembled from the effective run settings:

```text
weights/<tasks>__<model>__<config>-s<steps>-b<batch>-lr<lr>-seed<seed>-<hash>__<UTC timestamp>.pt
```

- **Tasks:** names for up to three tasks; `core40` / `all120` for full groups, or a shortened multitask label.
- **Model:** registered model name.
- **Configuration:** data configuration stem, steps, batch size, learning rate, model seed and a 12-character SHA-256 fingerprint of the effective tasks, model, dataset and training settings.
- **Time:** UTC start time formatted as `YYYYMMDDTHHMMSSffffffZ` (microsecond resolution).

The checkpoint stores weights, registered model name, constructor config, completed optimizer steps, the effective training configuration and source config path. Evaluation reconstructs the model using these saved parameters.

Use `--weights-dir` to change the automatic destination or `--checkpoint` to provide an exact output path:

```bash
amb train --model gru --tasks mqar --steps 100 --weights-dir weights/experiments
amb train --model gru --tasks mqar --steps 100 --checkpoint weights/gru_mqar.pt
```

An exact path takes precedence. New checkpoints are created exclusively to protect existing runs.

| Directory | Contents |
|---|---|
| `weights/` | Model checkpoints (automatic default) |
| `data/` | Dataset exports (recommended explicit destination) |
| `results/` | Evaluation JSON reports (recommended explicit destination) |
| `tests/artifacts/` | Test and smoke-run logs |

The runtime output directories have directory markers and are excluded from version control. Export a dataset and save an evaluation report using explicit paths:

```bash
amb export --split train --count 1000 --output data/train_preview.jsonl
amb eval --model gru --checkpoint weights/gru_mqar.pt \
  --tasks mqar --split test --count 100 --output results/gru_test.json
```

## 4. Models

| Registered name | Architecture |
|---|---|
| `tiny_transformer` | Causal decoder-style Transformer |
| `gru` | Unidirectional GRU language model |

Override constructor settings at training time:

```bash
amb train --model tiny_transformer --tasks copy reverse \
  --model-args '{"width":128,"heads":4,"layers":2,"max_context":8192}' \
  --steps 100 --batch-size 8 --seed 42
```

`--max-context` is a shortcut for the corresponding constructor argument. The data configuration controls the dataset seed; `--seed` controls model initialization and loader shuffling.

### Add a model

Create a public Python file in `amb/models/`, such as `my_model.py`:

```python
from torch import nn
from . import register_model

@register_model("my_model")
class MyModel(nn.Module):
    def __init__(self, vocab_size=262, width=64, max_context=8192):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, width=width,
                           max_context=max_context)
        self.embedding = nn.Embedding(vocab_size, width)
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        hidden, _ = self.rnn(self.embedding(input_ids))
        return self.head(hidden)
```

The model registry automatically discovers the file. Implement a unique lowercase snake_case name, a JSON-serializable `config` that reconstructs the model, and causal logits shaped `[batch, sequence, vocabulary]` from `forward()`. Batches use right padding; the shared runner computes the shifted next-token loss. Install any model-specific dependencies before discovery.

```bash
amb models
amb train --model my_model --tasks copy --steps 100
```

## 5. Datasets

A sample contains `task`, `input`, `target`, optional `trace` and metadata:

```json
{
  "task": "copy",
  "input": [3, 7, 2, 9],
  "target": [3, 7, 2, 9],
  "trace": null
}
```

Use the generation API directly:

```python
from amb import Difficulty, generate
from amb.dataset import AlgorithmicDataset, make_loader

sample = generate("mqar", index=0, seed=42,
                  difficulty=Difficulty(memory=16, queries=4))

dataset = AlgorithmicDataset(
    tasks="core", num_samples=80_000, size_range=(16, 128), seed=42
)
loader = make_loader(dataset, batch_size=8, shuffle=True, num_workers=0)

for batch in loader:
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
```

Each indexed sample is reproducible from the seed, split, epoch, index and task. Call `dataset.set_epoch(epoch)` before a new iterator to generate a fresh deterministic epoch.

The fixed vocabulary has 262 tokens: six structural markers and all 256 UTF-8 bytes. The tokenizer formats the task and input as a JSON prompt, followed by optional trace and answer segments. Prompt and padding positions use ignored labels; the runner applies causal next-token loss. Use `--trace` to enable trace supervision or score traces during evaluation.

### Add a task

```python
from amb import family, generate, Difficulty

@family("my_tasks", "my_sum", core=(), axes={"my_sum": ("size", "vocab")})
def my_sum(task, rng, difficulty, trace):
    x = [rng.randrange(difficulty.vocab) for _ in range(difficulty.size)]
    return x, sum(x), None

print(generate("my_sum", difficulty=Difficulty(size=5)))
```

Register extensions in each process before constructing a Dataset. Add independent answer checks and relevant OOD cohorts for new generators.

## 6. Generalization and evaluation

`configs/default.json` contains 80k train, 10k validation, 10k test, and 1,000 samples per OOD split and matching IID split.

| OOD axis | Default training | OOD |
|---|---:|---:|
| Problem size | 16–128 | 256 |
| Memory | 16 | 64 |
| Delay | 32 | 512 |
| Noise | 16 | 128 |
| Depth | 3 | 6 |
| Updates | 4 | 32 |
| Composition | train combinations | OOD combinations |
| Symbol domain | 64 | 256 |
| Queries | 4 | 12 |

Problem size is measured in the task's natural units (sequence items, digits, nodes or operations). The tokenizer reports actual token length. OOD profiles select the associated task cohorts. Choose a model context and `--max-new-tokens` budget appropriate for the selected tasks and difficulty.

Evaluation generates outputs from the prompt and reports micro/macro exact match, per-task results, answer byte accuracy, valid JSON rate and trace accuracy where requested. Use matching task sets and IID/OOD cohorts for controlled experiments.

`--count` limits samples per split (default 10); `--full` uses the configured split size. `--untrained` evaluates a seeded random model. Checkpoints from earlier AMB Transformer runs can also be loaded with `--model tiny_transformer`.

## 7. Project layout and tests

```text
amb/
  models/           # model registry, one file per model
  tasks/            # task generators
  core.py           # task registry and deterministic generation
  tokenizer.py      # byte tokenizer
  dataset.py        # Dataset, DataLoader and export
  metrics.py        # benchmark metrics
  runner.py         # shared train, evaluate and checkpoint
  __main__.py       # unified CLI
configs/            # experiment configuration
weights/            # trained model weights
data/               # dataset exports
results/            # evaluation reports
tests/
  artifacts/        # test_results.txt, config_smoke.txt, model_smoke.txt
  test_*.py         # test source
  run_smoke.py      # regenerate smoke logs
README.md
README.zh-CN.md
TASKS.md
REFERENCES.md
pyproject.toml
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

The suite covers all task generators, independent core-task oracles, stable sampling, tokenizer and OOD configuration, model discovery, causality, training/evaluation CLI, checkpoint naming and round-trip loading. [Test artifacts](tests/artifacts/README.md) describe the recorded run logs.

## 8. License

Released under the [MIT License](LICENSE). Copyright (c) 2026 DarkSpaceY.
