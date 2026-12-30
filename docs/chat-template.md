# 第 2 天 · 字数没变，模型为什么换了答案？

[切换输入，做交互练习](https://flicy.github.io/ccgrowth/local-ai-lab/template.html) · [上次的 6 道诊断题](field-test.md) · [运行脚本](../scripts/trace_chat.py) · [输入和输出原始记录](../results/chat-template.jsonl)

## 先猜第 4 题

> 如何让基座权重保持不变，只更新低秩矩阵？

这是技术笔记分栏任务，预期标签是「微调」。在同一个微调模型上，我把相同的分栏规则从 system 搬到 user 消息开头，空出 system 内容，在规则和问题之间加一个换行。两次输入长度都是 **96 个 token**。第一次输出「微调」，第二次输出「评测」。

还有另一个反例。分栏规则放回原位，在末尾加一句提示，提醒它检查启动环境。基座在这道低秩矩阵题上反而把「微调」改成了「部署」。这句话原本是给第 1 题准备的。第 1 题上，微调模型仍答「评测」。

## 一句话怎样变成输入

用第 1 题复现。先试着在纸上画出这三步，再运行下面的命令。

1. **消息对象**。用户写「离线启动时报缺 tokenizer 配置，先核对哪些配套文件？」。含空格和标点共 31 个字符。单独编码得到 17 个 token。项目里的 `chat(q)` 还配了一条 system 消息，指定四栏和回答格式。
2. **模板文字**。调用 `apply_chat_template(..., tokenize=False, add_generation_prompt=True)`，将消息按这份模型的模板排好。注意最后一行，它标记接下来的回答由 assistant 生成。
3. **数字序列**。用 `encode(..., add_special_tokens=False)` 编码已渲染的模板，得到 99 个编号。比单独编码多 82 个，里面有分栏规则、角色和边界。这个差额不能全部记到模板本身。

```text
<|im_start|>system
给技术笔记选择最相关的栏目。部署包括模型加载、端侧推理、内存和量化；检索包括切片、向量和知识库查找；微调包括训练样本、梯度与适配器；评测包括测试集、质量和对照实验。只能回答一个词：部署、检索、微调或评测。<|im_end|>
<|im_start|>user
离线启动时报缺 tokenizer 配置，先核对哪些配套文件？<|im_end|>
<|im_start|>assistant
```

只传用户消息呢？本机这份 Qwen 模板会补上自己的默认 system 内容，第 1 题变成 46 个 token。它此时没有拿到四分类要求。不能把这组长回答判成分类能力下降。

## 比一比第 4 个编号

|第 1 题条件|输入 token 数|前四个 token ID|基座输出|加 LoRA|
|---|---:|---|---|---|
|分栏规则放在 system|99|151644, 8948, 198, **89012**|部署|评测|
|在规则后加启动提示|116|151644, 8948, 198, **89012**|部署|评测|
|空 system，规则移入 user|99|151644, 8948, 198, **151645**|部署|评测|
|只传 user，未给分栏规则|46|151644, 8948, 198, **2610**|离线启动时报缺 tokenizer 配置，|评测评测|

原规则和移动规则两版，6 道题的长度各自相等，逐题比较时都从第 4 个编号开始不同。第 1 题答案未变，第 4 题却变了。这个对照同时改变了角色边界和换行位置，不能把变化归因于某一个编号。最后一行只演示默认模板，基座用完了 10 个生成 token 的上限。

## 全部 6 题怎样变

同一台 Mac mini 上使用 Qwen2.5-0.5B-Instruct 和原实验的第 96 步 LoRA。每个条件各测两个版本，贪心生成，最多 10 个 token。输出去首尾空白，精确匹配预期标签。复用看过的诊断题，提示也针对错题设计，不加入原 32 题，不用于独立评测。

|仍含四分类要求的条件|基座命中|加 LoRA 命中|与原规则相比|
|---|---:|---:|---|
|原规则|5/6|4/6|原有的 12 条输出全部复现|
|加启动提示|4/6|4/6|基座第 4 题改错。LoRA 第 3 题由检索改成评测，仍错|
|移动规则|4/6|3/6|基座第 6 题输出句子片段。LoRA 第 4 题改错|

启动提示的原文为「先看用户想解决什么。程序还没有启动时，先检查运行环境。」这次没有修好目标错题。给工具加一句规则后，值得再跑几道原先做对的题。

## 本机动手

按[项目说明](../README.zh-CN.md)准备依赖、分词器和模型。在仓库根目录运行。第一个命令只读本地分词器。第二个要有基座。第三个还要有原适配器。输出都写到终端，不改动训练和已有结果。

```sh
HF_HUB_OFFLINE=1 python scripts/trace_chat.py --case 1
HF_HUB_OFFLINE=1 python scripts/trace_chat.py --model qwen --case 4
HF_HUB_OFFLINE=1 python scripts/trace_chat.py --model both
```

没有模型也能练习。下载仓库后，在根目录用标准库读取已有记录。把下面的 4 换成 1，比较差异。

```python
import json
from pathlib import Path
records = Path("results/chat-template.jsonl").read_text(encoding="utf-8")
for row in map(json.loads, records.splitlines()):
    if row["case"] == 4:
        print(row["condition"], len(row["ids"]), row["ids"][:4])
        print(row["rendered"], row["outputs"])
```

**验收**　留下一张对照表，列出消息角色、完整模板、前四个编号、总长度和输出。解释第 4 题为什么不能只对比 token 总数。

**自测**　模板已经添加了特殊符号，再编码时怎样检查有没有加重？将直接分词的结果与先渲染再编码的结果逐个 ID 比较。脚本检查了 24 组输入。这个版本的分词器上，两条路径完全相同，额外测试中打开 `add_special_tokens` 也没改变这批编号。换分词器需要重新测。

[分词器与模板用法](https://huggingface.co/docs/transformers/chat_templating) · [项目实际调用](../lab.py) · [逐题看格式和错栏](experiment.md)
