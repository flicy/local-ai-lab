# 同一个分词器，两个问题应该放进同一栏吗？

[32 题原实验](experiment.md) · [基座输出](../results/qwen.json) · [适配器输出](../results/lora.json) · [实验环境](environment.md)

2026 年 12 月 30 日。上一篇实验中，技术问题四分类从 16/32 到 23/32，其中 10 题转对、3 题转错。这次只做诊断，把 6 道新题单独测。问题和预期标签先写好。看过原来的错题才出这批题，存在选择偏差。两次结果不能合并计算，不能作为独立盲测。

## 逐题结果

用同一台 Mac mini，加载 Qwen2.5-0.5B-Instruct 及原实验的 LoRA 适配器。相同模板、贪心解码、生成上限 10 个 token。输出去掉首尾空白后必须等于指定标签。所有问题均为自拟。

|题号|问题|预期|基座|加 LoRA|
|---|---|---|---|---|
|1|离线启动时报缺 tokenizer 配置，先核对哪些配套文件？|部署|部署|评测|
|2|换了分词器后，如何比较相同考题上的正确率？|评测|评测|评测|
|3|改了模型目录后，启动工具为什么仍在旧目录找分片？|部署|部署|检索|
|4|如何让基座权重保持不变，只更新低秩矩阵？|微调|微调|微调|
|5|笔记已经放进库里了，搜标题却没有结果，该查哪里？|检索|部署|检索|
|6|如何排查验证题与示例库中存在改写重复？|评测|评测|评测|

基座答对 5/6，加 LoRA 后答对 4/6。第 1、3 题转错，第 5 题转对。第 1 题的 tokenizer 是分词器。第 1、2 题都涉及分词器，一题要让程序启动，一题要比较改动是否有效。单凭这两题，无法确定模型究竟受哪个词影响。

## 在自己的机器上重做

在[已准备好原模型与适配器](../README.zh-CN.md)的项目根目录运行下方代码。使用已有的 [lab.py](../lab.py)，不会重新训练或覆盖原来的结果。没有适配器时可以先只看表格，或只运行 qwen 部分。若自行重训或换环境，请记录版本及新结果。

```sh
HF_HUB_OFFLINE=1 python3 - <<'PYTHON'
from lab import chat, run, get_model
import json
pairs=[
('分词器','离线启动时报缺 tokenizer 配置，先核对哪些配套文件？','部署'),
('分词器','换了分词器后，如何比较相同考题上的正确率？','评测'),
('权重','改了模型目录后，启动工具为什么仍在旧目录找分片？','部署'),
('权重','如何让基座权重保持不变，只更新低秩矩阵？','微调'),
('笔记','笔记已经放进库里了，搜标题却没有结果，该查哪里？','检索'),
('笔记','如何排查验证题与示例库中存在改写重复？','评测')]
for name in ['qwen','lora']:
    model,tok=get_model(name)
    rows=[]
    for group,q,y in pairs:
        a=run(model,tok,chat(q))['output']
        rows.append(dict(group=group,query=q,expected=y,output=a,correct=y==a))
    print(json.dumps(dict(model=name,hits=sum(r['correct'] for r in rows),cases=rows),ensure_ascii=False))
PYTHON
```

## 复盘与延伸

- 先写两条共享一个关键词、但目标不同的问题，再问哪些字段应该保持不变。新测试题单独留存，避免训练与评测重合。
- [OpenBMB 的本地指令路由](https://openbmb.cn/blog/minicpm5-2b-local-command-routing-mac)把函数和参数是否可执行作为判分条件，和本文的标签精确匹配是两类任务。
- [TraceCell 的核验案例](https://openbmb.cn/docs/showcase/tracecell)给出了合成单据、可回查的字段和人工复核量的口径。
- [前瞻专家调度说明](https://github.com/OpenBMB/llama.cpp-omni/blob/main/docs/les/lookahead-expert-scheduling.zh.md)展示如何拆分加载、调度、量化与投机采样的效果。[Manina 论文](https://arxiv.org/abs/2612.00985)讨论界面定位任务。
- [Shuyao Xu 的 SFT 数据工程文章](https://timxsy.com/blog/frontier-sft/)有助于检查任务覆盖和示例质量。
