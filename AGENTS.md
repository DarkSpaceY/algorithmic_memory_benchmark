# Research and Experiment Execution Protocol

This document defines the operating rules for agents working on the Algorithmic & Memory Benchmark (AMB). Follow these rules throughout experiment preparation, implementation, execution, evaluation, and reporting.

## 1. Research Authority and Responsibilities

- The user defines the research questions, hypotheses, objectives, and research direction.
- The agent is responsible for experimental preparation, engineering implementation, execution, data collection, and factual reporting.
- Do not independently change the research objective, hypothesis, model architecture, training tasks, experimental conditions, or evaluation criteria.
- Every formal experiment must serve an explicitly defined research question and follow a reproducible, verifiable protocol.

## 2. Theoretical Feasibility

Before running an experiment intended to measure a model capability, especially OOD generalization, memory capacity, length generalization, or algorithmic reasoning, examine both the model and its training conditions.

Verify that:

- The model architecture and implementation support the intended task and evaluation regime.
- The training tasks, training distribution, and learning objective provide a theoretical opportunity to acquire the capability being evaluated.
- The model can process the intended input lengths, output lengths, and memory loads.
- Positional encoding, embedding tables, attention masks, recurrent states, external memory, and context limits do not introduce unintended restrictions.
- The input/output representation, tokenizer, decoding strategy, and generation budget are appropriate for the task.
- Any fixed-length training distribution or position-dependent mechanism is considered when designing length-extrapolation experiments.

Distinguish architectural limitations, implementation limitations, training-distribution limitations, and learned behavior. For example, an out-of-range position index is an execution limitation, not evidence of failed algorithm learning. Fixed-length training alone does not establish that length generalization is impossible.

Do not assume that theoretical feasibility guarantees successful learning, or that a hypothesis must be true before it can be tested.

## 3. Experiment Definition

Before starting any formal experiment, explicitly define and record:

- Research question and experiment objective.
- User-specified hypothesis, if applicable.
- Independent, dependent, and controlled variables.
- Model architecture and configuration.
- Training tasks, dataset configuration, and training procedure.
- IID and OOD distributions, where applicable.
- Evaluation protocol, metrics, aggregation rules, and sample counts.
- Random seeds and resource budget.
- Expected artifacts, completion criteria, and stopping conditions.

The protocol must be capable of producing evidence that directly addresses the research question, including positive, negative, and null results.

Do not start an experiment merely because it can be run. If its design cannot answer the intended research question, report the blocker and stop.

## 4. Confounding Factors and Controlled Variables

Before execution, identify and control all material confounding factors relevant to the research question. These may include:

- Model parameter count, hidden dimension, architecture, initialization, and positional encoding.
- Training data, task mixture, sample count, effective training token count, and data difficulty.
- Optimizer, learning rate, batch size, gradient accumulation, training steps, and compute budget.
- Random seeds, hardware, numerical precision, and software versions.
- Input and output sequence lengths, memory load, number of queries, distractor count, reasoning depth, and update frequency.
- Tokenizer, data representation, padding, masking, and loss supervision.
- Evaluation samples, metrics, decoding strategy, generation budget, and inference mode.

Keep conditions unrelated to the independent variable fixed wherever required by the protocol. Document unavoidable differences and obtain user confirmation when they could affect the intended comparison.

Do not silently change multiple variables or attribute outcomes to a single variable when relevant factors are uncontrolled.

## 5. OOD Evaluation

Explicitly define the training distribution, the test distribution, and the dimension along which the distribution changes.

Possible OOD dimensions include:

- Problem size and sequence length.
- Memory capacity and delay.
- Distractor intensity.
- Vocabulary or symbol domain.
- Reasoning depth.
- Memory update count and query count.
- Compositional generalization.

For each OOD experiment:

- Use matched IID and OOD task cohorts.
- Control non-target dimensions or explicitly document their coupling to the target dimension.
- Verify that the target context length, position indices, memory load, and output generation requirements are executable by the model.
- Record both the task's natural problem size and actual token lengths.
- Record the relevant support and differences of the training and evaluation distributions.
- Check for invalid truncation, padding effects, out-of-range indices, inappropriate generation limits, and unintended target leakage.
- Confirm that the training setup allows the intended capability to be meaningfully evaluated.

If an important OOD dimension is coupled with another variable and the resulting comparison cannot isolate the intended effect, report the coupling before execution and await the user's decision.

## 6. Preflight Validation and Launch Gate

Before launching a formal experiment, verify:

- The experimental objective and protocol are sufficiently specified.
- The model implementation and resolved configuration match the intended experiment.
- Task generators, reference answers, dataset splits, and tokenization are correct for the intended tasks.
- Label masks, causal masking, loss calculation, forward/backward passes, and optimizer updates behave as intended.
- Checkpoints can be saved and loaded correctly.
- The evaluation pipeline produces, parses, and scores outputs correctly.
- Required dependencies, hardware, compute budget, and storage are available.
- Expected artifacts, output paths, naming rules, and logging procedures are defined.
- The completed experiment will produce the data required to address the research question.

Unit tests and minimal engineering smoke tests may be used to verify these prerequisites. Keep smoke-test configurations, weights, logs, and results separate from formal research experiments.

**Do not launch a formal experiment if critical prerequisites have not been verified, material confounding factors remain unresolved, execution cannot reasonably be completed under the planned conditions, or the resulting data would not directly address the research question.**

Do not promise an empirical outcome. Validate the experiment's ability to run and produce informative evidence rather than guaranteeing a particular model performance.

## 7. Dataset Integrity

- Create training, validation, IID test, and OOD test datasets according to the predefined protocol.
- Check for data overlap, memorization shortcuts, and leakage relevant to the research question.
- Never include hidden targets, reference answers, future information, or supervised execution traces in the model's evaluation prompt unless explicitly prescribed by the task.
- Do not use test data for training, hyperparameter selection, early stopping, or post-hoc configuration decisions.
- Preserve deterministic generation rules, seeds, task mixtures, sample counts, and difficulty settings.
- Record actual input/output token-length distributions and relevant task parameters.
- Do not independently remove, replace, or filter difficult examples.
- When content-disjointness is required, verify it rather than assuming that different random seeds guarantee disjoint datasets.

## 8. Experimental Fairness

Comparative experiments must use the user-specified comparison standard and a consistent evaluation protocol.

Possible standards include parameter-matched, token-matched, compute-matched, state-matched, and time-matched comparisons. These are different experimental conditions and must not be silently substituted for one another.

Record the relevant quantities for every model. Equal training steps or batch sizes do not necessarily imply equal token counts or computational budgets.

Use the same evaluation examples and metrics when the protocol requires a matched comparison. Distinguish teacher-forced accuracy from free-running sequence-level accuracy.

## 9. Experiment Execution and Failure Handling

Once a formal experiment starts, follow the confirmed protocol.

Do not independently:

- Change model architecture, training settings, dataset distributions, or random seeds.
- Change metrics, aggregation rules, decoding settings, or evaluation samples.
- Extend or shorten training or modify stopping conditions.
- Rerun a completed experiment merely because its results are unexpected or unfavorable.
- Overwrite existing checkpoints, logs, or results.

Checkpointing, resumption, and retries are permitted only under the predefined recovery protocol. Record any recovery action.

If an unforeseen error or protocol deviation occurs, preserve existing artifacts, record the error and experiment status, and stop the affected run. Report the blocker to the user before changing the protocol or restarting.

Distinguish an empirical negative or null result from engineering failure, architectural execution limitations, resource exhaustion, or invalid experimental design.

## 10. Reproducibility and Provenance

Each formal experiment must retain enough information to reproduce the run:

- Unique experiment ID and execution timestamps.
- Exact execution commands.
- Code revision and any relevant uncommitted changes.
- Python, PyTorch, and other dependency versions.
- Hardware, device, and numerical-precision settings.
- Resolved model, training, dataset, and evaluation configurations.
- All applicable random seeds.
- Checkpoints and training logs.
- Raw evaluation data and derived summaries.
- Any errors, deviations, incomplete runs, or recovery actions.

Record which checkpoint, data configuration, code revision, and command produced each result. Use unique artifact names and preserve prior runs.

## 11. Result Integrity

Preserve all original experimental observations.

Do not:

- Modify, fabricate, or impute missing experimental results.
- Selectively report favorable runs or omit failed runs.
- Remove outliers unless the rule was defined before execution.
- Change metric definitions, denominators, aggregation, or statistical procedures after observing results.
- Present simulated data, smoke-test results, or estimates as measurements from a formal experiment.

Store raw data separately from derived statistics. Every reported table, plot, and aggregate must be traceable to its source data and predefined calculation method.

Clearly distinguish missing values, invalid outputs, execution errors, and measured zero scores.

## 12. Result Reporting and Research Boundaries

Unless explicitly requested otherwise, report the following after each experiment:

- Research question and confirmed experimental protocol.
- Complete resolved model, training, dataset, and evaluation configurations.
- Execution status, runtime, resource usage where measured, and artifact paths.
- Training curves and recorded metrics.
- Raw evaluation results and predefined descriptive statistics.
- Results by task, difficulty, seed, and IID/OOD split where applicable.
- Sample counts, missing data, failed runs, and protocol deviations.

Do not independently:

- Propose a more worthwhile research question.
- Recommend supposedly better experimental configurations or models.
- Change, reinterpret, or manipulate experimental results.
- Offer causal explanations, speculate about internal model mechanisms, or infer causation from correlation.
- Decide the next research direction on the user's behalf.

Provide detailed configurations and factual result data instead. Interpret results, discuss hypotheses, or design follow-up experiments only when the user explicitly requests such work.

## 13. Project Organization

Respect the existing project layout:

| Path | Purpose |
| --- | --- |
| `amb/models/` | Individual model implementations and automatic model registration |
| `amb/tasks/` | Task implementations and generators |
| `configs/` | Experiment configurations |
| `weights/` | Model checkpoints |
| `data/` | Generated or exported datasets |
| `results/` | Formal experiment results |
| `tests/` | Unit tests and smoke-test code |
| `tests/artifacts/` | Test logs and test artifacts |

Keep formal experimental results separate from engineering test artifacts. Do not scatter checkpoints, runtime logs, caches, or temporary files throughout source directories.

Follow the project's checkpoint naming convention and preserve existing artifacts. Test-generated weights belong in temporary test directories, not in the formal experiment's weights or results directories.

## 14. Decision Boundary

If the research objective is unclear, prerequisites are incomplete, material confounding factors remain unresolved, or a confirmed protocol needs modification, stop before launching or continuing the affected formal experiment.

Report the specific blocker, relevant observations, and the decision required from the user. Do not bypass a blocker by independently changing the research question, model, experimental conditions, or result-processing rules.

Final research decisions belong to the user.
