# Algorithmic & Memory Benchmark（AMB）

[English](README.md) | **简体中文**

AMB 是用于算法推理与记忆能力研究的 Python / PyTorch 合成数据训练及评测框架。项目提供任务注册、模型注册、确定性在线数据生成，以及统一的训练和评测接口，适用于 Transformer、RNN、SSM 等序列模型的实验开发。

## 项目特性

- **20 类、120 种任务**：序列、关联、选择性、动态、压缩与情景记忆，以及算术、排序、搜索、字符串、数据结构、图、动态规划、优化、形式语言、逻辑、状态追踪、程序执行、组合泛化、上下文学习与空间推理。
- **40 个核心任务**拥有独立参考答案测试；[任务目录](TASKS.md)记录每种任务的输入输出约定和 Trace 支持情况。
- **默认 100,000 个主数据集样本**：80,000 训练、10,000 验证、10,000 IID 测试，另含 9 维 OOD 测试及匹配的 IID 对照。
- **在线数据生成**：难度调节、固定随机种子、统一 Byte Tokenizer、PyTorch Dataset/DataLoader 和 JSONL 导出。
- **模型自动发现与注册**：内置 Transformer 和 GRU。
- **统一 CLI**：指定模型名称完成训练、权重保存、自回归生成与多数据划分评测。

相关研究见[参考文献](REFERENCES.md)。

## 1. 安装

Python 3.10+。

```bash
pip install -e ".[torch]"
```

仅使用数据生成和 JSONL 导出时，可执行 `pip install -e .`。

在项目根目录运行命令，也可以使用等价的 `python -m amb` 形式。

## 2. 快速开始

```bash
# 查看任务与模型
amb list
amb models

# 查看数据样本
amb sample --tasks copy mqar --count 4

# 训练模型，权重自动命名并保存在 weights/
amb train --model tiny_transformer --tasks copy mqar \
  --steps 100 --batch-size 8
```

训练结束的最后一行会打印 `checkpoint=weights/...`。将该路径填入 `CHECKPOINT` 进行评测：

```bash
# 将文件名替换为训练实际打印的路径
CHECKPOINT="weights/your_checkpoint.pt"

amb eval --model tiny_transformer --checkpoint "$CHECKPOINT" \
  --tasks mqar --split iid_memory ood_memory \
  --count 100 --output results/transformer_memory.json
```

### CLI 命令

| 命令 | 功能 |
|---|---|
| `amb list` | 查看已注册任务、核心任务与 Trace 支持 |
| `amb models` | 自动发现模型并显示构造参数 |
| `amb sample` | 查看生成样本 |
| `amb export` | 导出 JSONL 数据集 |
| `amb train` | 指定模型训练 |
| `amb eval` / `amb evaluate` | 评测一个或多个数据划分 |

通过 `amb <命令> --help` 查看参数。任务支持指定名称、`core` 或 `all`，省略时使用数据配置中的任务集合。

## 3. 权重保存与产物目录

模型训练默认将权重保存到当前工作目录下的 `weights/`。文件名根据实际运行配置自动生成：

```text
weights/<任务>__<模型>__<配置>-s<步数>-b<批大小>-lr<学习率>-seed<种子>-<指纹>__<UTC时间>.pt
```

- **任务**：1–3 个任务展示名称；完整核心集合使用 `core40`，全部任务使用 `all120`，其他多任务集合采用简短任务标签。
- **模型**：已注册的模型名称。
- **训练配置**：数据配置文件名、步数、batch size、学习率、模型种子，以及由实际任务、模型、数据和训练配置计算的 12 位 SHA-256 指纹。
- **时间**：训练开始的 UTC 时间，格式为 `YYYYMMDDTHHMMSSffffffZ`，精确到微秒。

Checkpoint 同时保存模型权重、注册名称、模型构造参数、已完成步数、有效训练配置和来源配置路径。评测时根据保存的构造参数重建模型。

可以通过 `--weights-dir` 调整自动保存目录，或使用 `--checkpoint` 指定完整输出路径：

```bash
amb train --model gru --tasks mqar --steps 100 --weights-dir weights/experiments
amb train --model gru --tasks mqar --steps 100 --checkpoint weights/gru_mqar.pt
```

显式路径优先。权重采用独占创建方式，保护已有训练产物。

| 目录 | 内容 |
|---|---|
| `weights/` | 模型权重，训练默认保存位置 |
| `data/` | 数据集导出，推荐显式输出位置 |
| `results/` | 评测 JSON，推荐显式输出位置 |
| `tests/artifacts/` | 单元测试、配置检查及模型冒烟测试日志 |

运行产物目录保留目录占位文件，并通过 `.gitignore` 排除生成内容。导出数据及评测结果时使用对应目录：

```bash
amb export --split train --count 1000 --output data/train_preview.jsonl
amb eval --model gru --checkpoint weights/gru_mqar.pt \
  --tasks mqar --split test --count 100 --output results/gru_test.json
```

## 4. 模型

| 注册名称 | 架构 |
|---|---|
| `tiny_transformer` | 因果 Decoder-style Transformer |
| `gru` | 单向 GRU Language Model |

训练时可以指定模型超参数：

```bash
amb train --model tiny_transformer --tasks copy reverse \
  --model-args '{"width":128,"heads":4,"layers":2,"max_context":8192}' \
  --steps 100 --batch-size 8 --seed 42
```

`--max-context` 是对应构造参数的快捷设置。数据集随机种子由数据配置控制，`--seed` 控制模型初始化和 DataLoader 洗牌。

### 添加新模型

在 `amb/models/` 下创建一个公开 Python 文件，例如 `my_model.py`：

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

模型注册器会自动发现文件。模型提供唯一的小写蛇形注册名称、可重建模型的 JSON 配置字典，以及形状为 `[batch, sequence, vocabulary]` 的因果 logits。Batch 使用右侧 Padding，公共训练器计算移位后的 next-token loss。发现模型前安装该模型所需的依赖。

```bash
amb models
amb train --model my_model --tasks copy --steps 100
```

## 5. 数据集

每条样本包含 `task`、`input`、`target`、可选 `trace` 和元数据：

```json
{
  "task": "copy",
  "input": [3, 7, 2, 9],
  "target": [3, 7, 2, 9],
  "trace": null
}
```

也可直接调用 Python API：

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

每条索引样本由随机种子、数据划分、epoch、索引和任务确定。新一轮迭代前调用 `dataset.set_epoch(epoch)`，即可生成新的可复现 epoch。

统一词表包含 262 个 Token：6 个结构标记及 256 个 UTF-8 字节。Tokenizer 将任务和输入编码为 JSON Prompt，后接可选执行轨迹和答案。Prompt 与 Padding 使用忽略标签，公共 runner 计算因果预测损失。通过 `--trace` 启用轨迹监督或轨迹评分。

### 添加新任务

```python
from amb import family, generate, Difficulty

@family("my_tasks", "my_sum", core=(), axes={"my_sum": ("size", "vocab")})
def my_sum(task, rng, difficulty, trace):
    x = [rng.randrange(difficulty.vocab) for _ in range(difficulty.size)]
    return x, sum(x), None

print(generate("my_sum", difficulty=Difficulty(size=5)))
```

在构建 Dataset 前于每个进程注册扩展任务，并为其增加独立答案测试及适用的 OOD 测试集合。

## 6. 泛化与评测

`configs/default.json` 包含 80k 训练、10k 验证、10k 测试，以及每个 OOD 和匹配 IID 划分各 1,000 个样本。

| OOD 维度 | 默认训练 | OOD |
|---|---:|---:|
| 问题规模 | 16–128 | 256 |
| 记忆容量 | 16 | 64 |
| 延迟 | 32 | 512 |
| 干扰 | 16 | 128 |
| 推理深度 | 3 | 6 |
| 更新次数 | 4 | 32 |
| 操作组合 | 训练组合 | OOD 组合 |
| 符号取值域 | 64 | 256 |
| 查询次数 | 4 | 12 |

问题规模采用任务自然单位，如序列元素数、数字位数、图节点数或操作次数；实际 Token 数由 Tokenizer 计算。各 OOD 配置选择相应的任务集合。根据任务和难度设置模型上下文长度及 `--max-new-tokens`。

评测从 Prompt 自回归生成输出，统计 Micro/Macro Exact Match、分任务指标、答案字节准确率、有效 JSON 比例及可选 Trace 准确率。使用相同任务集合和匹配的 IID/OOD 划分完成控制变量实验。

`--count` 限制每个划分的样本量（默认 10）；`--full` 使用整个配置划分。`--untrained` 评测固定随机种子初始化的模型。之前 AMB 的 Transformer 权重也可使用 `--model tiny_transformer` 加载。

## 7. 项目结构与测试

```text
amb/
  models/           # 模型注册，每个模型一个文件
  tasks/            # 任务生成器
  core.py           # 任务注册与确定性生成
  tokenizer.py      # 字节 Tokenizer
  dataset.py        # Dataset、DataLoader 和数据导出
  metrics.py        # 评测指标
  runner.py         # 统一训练、评测与权重保存
  __main__.py       # 统一 CLI
configs/            # 实验配置
weights/            # 模型权重
data/               # 数据导出
results/            # 评测结果
tests/
  artifacts/        # test_results.txt、config_smoke.txt、model_smoke.txt
  test_*.py         # 测试源码
  run_smoke.py      # 重新生成冒烟测试日志
README.md
README.zh-CN.md
TASKS.md
REFERENCES.md
pyproject.toml
```

执行测试：

```bash
python -m unittest discover -s tests -v
```

测试覆盖全部任务生成器、核心任务独立答案验证、确定性采样、Tokenizer、OOD 配置、模型发现、因果性、训练与评测 CLI、权重自动命名及保存加载。[测试产物说明](tests/artifacts/README.md)记录每种日志的用途。

## 8. 许可证

本项目基于 [MIT 许可证](LICENSE) 发布，版权所有 (c) 2026 DarkSpaceY。
