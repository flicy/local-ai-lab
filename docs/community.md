# 面壁与端侧开源社区研究笔记

[研究者原文与 6 组练习](reading.md) · 从 32 道题的前后对照，读到 MiniCPM、LoRA、手机定位、文档核验和实时推理。

更新于 2026-12-29。以下按“能在本机验证什么”组织。项目方给出的演示、规格和基准需要独立复测。

|入口|先读什么|用来回答的问题与实践|
|---|---|---|
|[OpenBMB / MiniCPM](https://github.com/OpenBMB/MiniCPM) · [MiniCPM5-1B 模型卡](https://huggingface.co/openbmb/MiniCPM5-1B)|推理示例、对话模板、思考模式、许可证|先记录开关和模板，再谈指令遵循。当前本机已跑通 1B 非思考模式。[明细](../results/minicpm.json)|
|[MiniCPM-V 与 o 系列](https://github.com/OpenBMB/MiniCPM-V)|图像、语音和实时交互示例，逐版本看硬件说明|先用自己画的简单表格核对图中文字，再逐步增加截图和多帧任务。不能把纯文本模型当作视觉模型|
|[vLLM-Omni](https://github.com/vllm-project/vllm-omni)|模型支持和执行架构|画出多模态处理各阶段，记录资源要求，再决定是否需要另一台机器|
|[llama.cpp](https://github.com/ggml-org/llama.cpp)|GGUF、量化、设备后端|对照相同权重来源和相同提示，测量首字延迟与峰值|
|[MLX LM](https://github.com/ml-explore/mlx-lm) · [LoRA 文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)|数据格式、mask_prompt、检查点|先跑基线，再固定分割训练。比较相邻检查点的张量变化|
|[Qwen2.5 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)|小型对话基座、模板和许可|作为当前的训练对照。下载清单锁定 [ModelScope Qwen](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct) 和 [MiniCPM](https://modelscope.cn/models/OpenBMB/MiniCPM5-1B) 的文件摘要|
|[LoRA 论文](https://arxiv.org/abs/2106.09685) · [RAG 论文](https://arxiv.org/abs/2005.11401)|低秩更新与外部证据|为一个问题分别设计学习行为和补充知识两种方案|

## 追踪方法

每周第七天查看一次上述主仓库 Releases、模型卡的变更和一个与本机有关的 issue。记录版本、链接、影响、是否值得复测。优先验证模板改变、量化格式和内存变化。保留旧环境和清单。未实测的能力标作候选。

两个指定模型卡在查阅时均标明 Apache-2.0。项目的 MIT 许可只覆盖自写代码、原创文档和合成样本。仓库不分发模型权重、依赖源码或私人资料。换版本前重新查对应许可。
