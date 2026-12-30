# 从一道错题开始读小模型论文

2026-12-29 · [实验 01](experiment.md) · [12 周计划](roadmap.md) · [项目与工具索引](community.md)

先读一条模型输出，再带着问题看作者的做法。前两节只需 Python 和仓库里的合成数据。后面的练习是实验设计，尚未在这台 Mac 上复现那些论文或硬件演示。

## 先花 10 分钟，解释为什么多对了 7 题

问题是“笔记被改过了要重建向量吗”。Qwen 原来回答“向量查找”，微调后给出“检索”。前一个回答接近题意，程序却无法接收这个标签。相反，“启动时报找不到分词器文件”从“部署”变成“评测”，前后格式都对，分类却退步了。

从项目根目录运行下面的命令。脚本只读[原模型](../results/qwen.json)和[适配器](../results/lora.json)的已有输出，按问题配对并检查金标，无需下载模型。

~~~sh
python3 scripts/compare_routes.py
~~~

|原模型 → 微调后|正确|错栏|格式不合规|
|---|---:|---:|---:|
|正确|13|3|0|
|错栏|6|6|0|
|格式不合规|4|0|0|

“错栏”指输出了四个允许词之一，但选错了。格式不合规的 4 题和原先错栏的 6 题都改对了，另有 3 题退步。于是净增 4 + 6 − 3 = 7 题。这里记录的是输出变化，单凭这张表无法算出进步中有多少由格式约束造成。

**下一步**　先封存一套新题。同一 Qwen 基座、同一模板和生成上限，分别跑原提示、仅限制四个候选词、仅挂载适配器三组。另留开放问答检查模型会不会只吐标签。用[配对脚本](../scripts/compare_routes.py)逐一比较。这样才能检验只限制输出能追回多少分。

## 第 5–7 周 · 决定改数据、训练参数还是输出方式

### 1　小模型的训练预算怎么花

从 [Shengding Hu](https://shengdinghu.github.io/) 和 [Yuge Tu](https://tuyuge.github.io/) 等人的 [MiniCPM 论文](https://arxiv.org/abs/2404.06395)找两处。先看作者怎样在较小规模上检验训练选择，再看 Warmup–Stable–Decay 如何把学习率分成升高、稳定和下降三段。

**在 Mac 上做**　打开[训练日志](../results/training.txt)，圈出标为 80 和 96 的验证行。它们分别发生在更新 79 和 95 次后。哪一份能从存档取回？按[原配置](../training/lora.yaml)每 48 次更新后保存，只有 48 和 96 次的权重。先做[重载验证](lora-practice.md)，再讨论选模。原论文里的预训练策略仍需在小规模微调上另做对照。

### 2　想省内存，先辨认自己在训练什么

[Edward J. Hu 等的 LoRA](https://arxiv.org/abs/2106.09685)冻结原模型，训练低秩增量。[Tim Dettmers 等的 QLoRA](https://arxiv.org/abs/2305.14314)把冻结的基座量化到 4 位，论文还讨论 NF4 等方法。适配器的秩和基座的存储精度是两个独立的选择。

**在 Mac 上做**　对照[张量检查](../results/verification.txt)和[训练配置](../training/lora.yaml)，找出末 12 层、rank 8、只对答案计算损失这三个条件。用自己的话解释为什么 rank 8 不代表 8 位量化。下一轮若比较秩，先固定基座精度、数据划分、步数和缩放方式。

### 3　手机界面定位为什么要单独评估

[Henry Yuan 的 Manina 论文第 2 节](https://arxiv.org/html/2612.00985v1)把问题拆成目标是否存在、目标框在哪里、定位是否可靠。一次前向计算最多使用 1,280 个视觉 token。作者还说明了如何筛掉与评测截图重复或近似的训练图。[模型卡](https://huggingface.co/manina-ai/Manina-4B-HD-1.0)和 [iPhone 项目](https://github.com/onehumanbeing/esp32-iphone-agent)分别对应定位模型与应用。点中控件的比例只能回答定位问题，完成一串操作还要单独测。

**在 Mac 上做**　手绘 12 张虚构界面，文字按钮、纯图标、目标缺失各 4 张。为前两组标目标框，分别统计中心点落框数。第三组统计错误提出点击的次数。把同一界面的裁剪和改色版放在同一个数据分组，避免近似图片跨组。全程离线，不连接手机。

## 第 4、8–11 周 · 从模型输出走到应用

### 4　读表格时，怎么知道哪一格需要人看

[姚远的研究主页](https://yaoyuanthu.github.io/)列出 MiniCPM-V 和 MiniCPM-o 两条路线。读[姚远、Tianyu Yu、Ao Zhang 等的 MiniCPM-V 论文](https://arxiv.org/abs/2408.01800)，再看 [logicore-code 的 TraceCell 案例](https://openbmb.cn/docs/showcase/tracecell)与[源码](https://github.com/logicore-code/TraceCell)。案例把 OCR 候选、区域评分、视觉复核和人工处理串到一起。模型版本与最初论文存在差异，复现要按案例锁定。

**在 Mac 上做**　制作一张 5 行的虚构收据，把一位数字改模糊。每行保留原图位置、识别值和处理决定。先数自动放行中有几行错，再数要人看的行数。改变阈值后，两项代价会怎样变化？

### 5　手机上的大模型在等什么

面壁团队的 [LES 技术说明](https://openbmb.cn/newsroom/les-35b-moe-on-device-real-time)和[实现文档](https://github.com/tc-mb/llama.cpp-omni/blob/master/docs/les/lookahead-expert-scheduling.md)以 MiniCPM-V 4.7 的 35B-A3B 为例。当前层计算时，先预测下一层要读哪些专家并提前加载。真正的路由结果出来后，仍要补齐需要的专家。提前猜错会浪费读取，正确性由实际路由决定。

**在 Mac 上做**　画两条时间线。假设下一层需要 A、C，提前加载的是 A、B，标出能立即算的 A、多读的 B、仍需等的 C。再看[本机日志](experiment.md)，找出哪些计时没有包含模型加载。当前文本基座的计时不能用来证明 LES 的收益。

### 6　机器人“反应慢”到底慢在哪里

[Peiqi Yin、Jiangyun Zhu、Han Gao 等的 vLLM-Omni 论文](https://arxiv.org/abs/2602.02204)和[团队技术报告](https://arxiv.org/abs/2610.09307)解释了如何分阶段处理不同模态。Apple Silicon 的后端可另查 [vLLM Metal](https://github.com/vllm-project/vllm-metal)。阅读时分别核对模型支持、平台和计算发生的位置。

[thomas-yanxin 的 YRobot 案例](https://openbmb.cn/docs/en/showcase/yrobot)使用 MiniCPM-o 4.5 实时 API，[仓库说明](https://github.com/thomas-yanxin/YRobot)在本次查阅时已改用 MiniCPM-o 5。机器人在桌上不代表推理也在桌上。要复现需固定提交、模型版本与服务端点。

**在 Mac 上做**　用本地文本模拟三次指令，记录接收、输出首字、生成完整建议、虚拟动作结束四个时刻。把首次和后两次分开写。报告中标清这是文字模拟，真实音视频传输和机械执行仍未测量。

## 如何持续追踪

研究者主页和论文用来核对署名、方法与评测条件。仓库和模型卡用来核对版本与运行要求。项目公开指向的 X 账号有 [@iamhenryyuan](https://x.com/iamhenryyuan) 和 [@thomas_yanxin](https://x.com/thomas_yanxin)，可用来发现更新。以上技术判断均可回到原文或代码核对。

每周选一条写进[复盘模板](templates.md)。列出原作者的主张、自己的复现条件、观察到的反例和下一步只改的一个变量。没有跑过的内容标成阅读笔记。
