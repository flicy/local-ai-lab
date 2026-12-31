# Local AI Lab · 本地智能实验室

[English](README.md) · [学习专栏](https://flicy.github.io/ccgrowth/local-ai-lab/) · [12 周练习](docs/roadmap.md) · [首轮实验](docs/experiment.md) · [研究者原文与 6 组练习](docs/reading.md) · [共学 01 · 六题诊断](docs/field-test.md) · [共学 02 · 对话模板](docs/chat-template.md) · [共学 03 · 逐题判分](docs/grading.md) · [权重拆解](docs/weights.md)

第一次实验从一个具体问题开始。让本地小模型把技术问题分到四栏，能否帮笔记助手更快找准资料？

Qwen2.5-0.5B-Instruct 在 32 条合成留出题中从 16 条严格命中变为 23 条。MiniCPM5-1B 在同一轮得到 3 条，主要问题是输出格式。分数只代表当前模板与任务。开放问答探针暴露专用模型的局限，所以原型用适配器做路由，用基座摘句，无法核对时回显卡片。

## 已有本地模型时，从 8 步练习开始

激活项目环境后运行 `python scripts/practice_lora.py --steps 8`。练习在新目录保存，不覆盖首轮权重。[练习说明](docs/lora-practice.md)带你核对更新次数、训练损失和存档重载。按当前配置，日志的 96 号验证在第 96 次更新前，重新加载那次更新后的文件得到 0.156292。

## 在 Apple Silicon 上复现

需要能使用 Metal 的 macOS 终端、Python 3.12、curl、Git 和约 5 GB 以上可用磁盘。首次安装和下载需要联网。脚本只取固定文件，逐个校验大小和 SHA-256。先阅读[环境和排障](docs/environment.md)。

~~~sh
git clone https://github.com/flicy/local-ai-lab.git
cd local-ai-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python synthetic.py
python lab.py qwen
python lab.py minicpm
mlx_lm.lora --config training/lora.yaml
python lab.py lora
python scripts/verify.py
RUN_MLX=1 python -m unittest -v
python assistant.py
~~~

浏览器打开 http://127.0.0.1:8721/ 。先问“微调效果如何？”，再试“海水的盐度”。前者应出现评测卡，后者应提示未命中。终端按 Ctrl+C 退出。也可单独执行下面的命令。

~~~sh
python assistant.py --ask '为什么测试集要独立？'
~~~

只想查笔记时可仅下载 qwen，跳过训练，运行 python assistant.py。无适配器时自动仅用关键词检索和基座摘句。重新实验应使用新的克隆目录，脚本会更新该目录中同名的结果和适配器。

## 验证顺序

1. [数据脚本](synthetic.py) 用 64 个原始训练问题扩写到 192 条，另有 16 条验证和 32 条测试。检查分组后再改问法。
2. [配置](training/lora.yaml) 固定 96 步。每 48 步存档。检查 [日志](results/training.txt) 和 [验证输出](results/verification.txt)。可用 python scripts/verify.py 离线复核已提交的原始成绩。存在适配器时再验证张量。
3. [应用入口](assistant.py) 加载 [本地卡片](resources/notes.json)。路由只给匹配加权，不过滤证据。卡片检索仅支持词面匹配，未索引电脑上的私人资料。
4. [开源生态](docs/community.md) · [复盘模板](docs/templates.md)。下一轮用新题比较提示位置和约束输出，避免用同一批题反复调参。

MIT 许可仅涵盖本项目原创内容。模型及依赖遵循各自许可，仓库不包含模型权重、适配器或私人笔记。
