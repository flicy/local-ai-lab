# 亲手跑一次 LoRA，怎样确认保存下来的模型有用？

[看日志和存档的区别](https://flicy.github.io/ccgrowth/local-ai-lab/#lora-check) · [练习脚本](../scripts/practice_lora.py) · [配置](../training/lora.yaml) · [首轮记录](experiment.md)

## 先猜一道题

第 8 行附近出现两种损失，训练结束还会多出一份适配器。哪一个数字可以写在这份适配器的验证报告上？

在这轮练习里，0.356 是第 8 次更新前的验证损失，1.792 是前 8 个训练批次的平均训练损失。把实际保存的文件重新加载，在相同的 16 道验证题上计算一次，得到 **0.210083**。这三个读数衡量的对象或时点不同。

## 在自己的 Mac 上试

环境按[中文指南](../README.zh-CN.md)准备到完成下载。项目已经带有合成样本。只要本地有 Qwen 基座和项目依赖，就能在仓库根目录执行以下命令。机器需要能使用 Metal。

```sh
python scripts/practice_lora.py --steps 8
```

每次都在仓库的 experiments 目录里创建新的 practice 子目录，训练和重载都用本地文件。输入只取 train.jsonl 和 valid.jsonl。基座、首轮 adapters 以及原始 results 保持原样。8 步只检查训练、保存和重载能否跑通，不据此选模型。遇到中断时保留已产生的文件。重试会开一个新目录。

1. 打开本次输出目录的 **events.jsonl**。看 kind 字段。validation 行的 display 是终端显示的编号，updates 是这次验证时已经完成的更新次数。training 行的 loss 是报告区间的平均训练损失，peak_gb 是该进程截至当时的 MLX 峰值分配量，按十进制 GB 计。
2. 看 **adapters**。适配器单独保存。预设只训练最后 12 层的低秩参数，rank 为 8。最终文件和最后一次编号存档的内容应相同。
3. 看 **report.json**。checkpoints 下的 validation_loss 来自真正重载后再次验证。把文件名、更新次数、验证损失抄在同一行。原始实验用了 168 个张量，合计 2,199,552 个可训练参数。不要上传整个练习目录，其中包含权重和本机路径。

### 继续做 96 步

下面的命令从基座重新开始，用原配置中的学习率、批量、种子和 rank，分别在 48 和 96 次更新后保存。无需先做短训练。

```sh
python scripts/practice_lora.py --steps 96
```

如果你**已有首轮 adapters 目录**，其中包括 48 和 96 两份存档，也可以单独复测。此命令不会重新训练。没有这两份本地权重时，用上面的完整练习，结果里已经包含两次重载。

```sh
python scripts/practice_lora.py --audit
```

## 日志编号和权重相差一次更新

这里使用 [MLX LM 0.32.2 的训练循环](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L276-L350)，每个批次更新一次，没有跨批累积梯度。验证发生在本次更新前，存档在更新后。若改变库版本或累积步数，先重新确认计数方式。

|终端 val 行号|已完成更新|当时验证损失|本轮更新完成后有存档吗|重载该存档后的验证损失|
|---:|---:|---:|---|---:|
|1|0|6.254|无|—|
|16|15|0.311|无|—|
|32|31|0.505|无|—|
|48|47|0.339|48 次|0.257159|
|64|63|0.155|无|—|
|80|79|0.051|无|—|
|96|95|0.109|96 次|0.156292|

表中前三列可对照[首轮日志](../results/training.txt)。最后一列来自[首轮权重重载记录](../results/checkpoint-audit.json)。同一台 Mac mini 用现有验证集、只计算回答部分的损失、4 个批次，每批 4 条，重新测量两份文件。每次验证都使用全部 16 条。训练期间显示的 7 个验证值中，最低点在做完 79 次更新时。这个状态没有存档，也没有量过完成 80 次更新后的验证损失。

另一次[独立 96 步复跑](../results/practice-96.json)得到相同的两份存档校验值。[8 步短训练](../results/practice-8.json)单独记录。复现结果仅限本次环境，设备和库变化可能让结果不同。打分标准仍需单独设计，验证损失无法换算为某个分类正确率。

## 你要留下的实验记录

- 你实际改变了哪组参数？在训练前先写出预期。
- 画出以完成更新次数为横轴的 7 个验证点。把重载得到的 48 和 96 次验证点另用一种标记。
- 如果下次要选验证损失最低的存档，先想清楚要保存哪个时刻的权重。可以分别重载每份候选存档，用同一批验证题比较，再对选定模型做独立测试。保持原测试集封存。

### 第 41 天 · 两份适配器改变了什么？

在项目根目录运行以下代码。它从最近一次 96 步练习提取两个存档，统计有多少张量发生变化，最后给这一轮末步适配器一道固定问题。若练习中断，先确认存在完整的 report.json。首轮有本地存档时，另运行 `python scripts/verify.py` 复核原实验。

```python
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from mlx_lm import load
from lab import ROOT, chat, run

reports = sorted((ROOT / 'experiments').glob('practice-96-*/report.json'),
                 key=lambda p: p.stat().st_mtime)
folder = reports[-1].parent / 'adapters'
a, b = [load_file(str(folder / f'{n:07d}_adapters.safetensors')) for n in (48, 96)]
assert a.keys() == b.keys()
print(folder.parent.name, sum(not np.array_equal(a[k], b[k]) for k in a), len(a))
print(sum(v.size for v in b.values()))
model, tok = load(str(ROOT / 'models/qwen'), adapter_path=str(folder))
print(run(model, tok, chat('如何让基座权重保持不变，只更新低秩矩阵？'))['output'])
```

这条题来自已经公开的六题诊断。它可以检查加载行为，不算新测试题。把命令、检查点路径与输出留在本机。公开记录只保留匿名的实验设置和结果。
