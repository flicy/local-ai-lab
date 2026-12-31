# 84 天，把小模型跑在自己的设备上

[按周浏览](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html) · [环境准备](../README.zh-CN.md) · [12 周路线](roadmap.md) · [复盘模板](templates.md)

每天先读 10 分钟，用 35 分钟做一次小实验，留 15 分钟解释结果。训练超过一小时，可以从检查点继续。需要改代码或重跑训练时，请在独立副本操作，保留首轮结果。只使用公开或合成的练习数据。

## 第 1 周　第一次本地推理

从输入到输出，先留下可复现证据

### 第 01 天　听完北京八场分享，我该把哪个任务交给本地小模型？

**动手**　先选一件常返工的事，写下输入、期待输出、出错时由谁处理。对照补测的第 1、2 题，自己先分栏，再看原模型和微调后的答案。最后对比两份模型的层数与精度，记录运行环境。

**完成标志**　留下一张任务卡、两条判分理由和两行模型配置。6 道补测单列，不并入原来的 32 道题。

**自测**　分词器配置缺失和比较分词效果为什么要分到不同栏目？如果只能自动化其中一步，你会怎样验收？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/field-test.md) · [权重拆解](weights.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d1)

### 第 02 天　同样是 96 个 token，为什么答案变了？

**动手**　先猜第 4 题该归哪栏。把原规则从 system 移到 user，比较两次输入。再用第 1 题沿着 chat、apply_chat_template 和 encode 追一遍消息、文字和编号，不便运行时可打开交互练习。

**完成标志**　记录第 4 题两次的输入长度、第一个不同的编号和两版模型的回答。说明只看总长度会漏掉什么。

**自测**　只传用户问题，模板还会加什么？怎样确认分两步编码和直接分词得到的编号完全相同？

[阅读材料](https://flicy.github.io/ccgrowth/local-ai-lab/template.html) · [代码和记录](chat-template.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d2)

### 第 03 天　「向量查找」算答对吗？给 Qwen 的 32 道题判分

**动手**　先判第 27 题。在交互页开关「向量查找 → 检索」，找出唯一改变的题，再看第 25 题。用脚本复算，已装 MLX 和权重时再用 --rerun 独立重跑。

**完成标志**　写出合规数、严格答对数、加别名后归对数和总题数。保留复算记录或独立结果，解释为什么分数变化不能证明模型进步。

**自测**　如果题目问的是怎样评估向量查找的命中率，看到同样的回答，还能直接归入检索吗？

[阅读材料](https://flicy.github.io/ccgrowth/local-ai-lab/grading.html) · [代码和记录](grading.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d3)

### 第 04 天　换成 MiniCPM，同一道题有何变化？

**动手**　在实验副本运行 MiniCPM，按 query 与上期对齐，各挑一个解释过长和一个分类错误的例子。

**完成标志**　同一问题保留两列原始输出，写明聊天模板与生成上限。

**自测**　换了分词器后，相同 token 上限一定代表一样长的回答吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d4)

### 第 05 天　首字快，整段也会快吗？

**动手**　用单调时钟记下生成开始、首个非空文本、最后一次返回。固定一条指令，预热后测三次。

**完成标志**　列出三个时间点与两种延迟，单列加载和分词开销。

**自测**　只用总耗时除以 token 数量，能还原首字等待吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d5)

### 第 06 天　断开外部依赖，还能跑通吗？

**动手**　在副本设置 HF_HUB_OFFLINE=1 和 TRANSFORMERS_OFFLINE=1，直接读本地权重重跑。别改整台机器的网络设置。

**完成标志**　记录模型路径、离线选项与结果差异，标明是否真的断网。

**自测**　离线模式跑通，能证明设备完全没有网络连接吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d6)

### 第 07 天　第一周，哪一条输出推翻了你的预期？

**动手**　抽同一道合成题，记录预期、原始输出和评判。说明换掉哪一个条件最值得再试。

**完成标志**　一张双模型对照表、一条反例、一个下周能验证的问题。

**自测**　在什么条件下，这组对照不能说明模型整体能力？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d7)

## 第 2 周　拆开 Transformer

理解分词、向量、注意力与生成

### 第 08 天　用两个分词器编码同一段中文

**动手**　用两个本地分词器分别编码“今天在北京跑小模型”，关掉额外特殊符号。把两组 ID 各自解码回文字。

**完成标志**　并排记录模型、ID 列表、长度和解码结果。

**自测**　两套分词器都给出编号 42，能断定它们代表同一段文字吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d8)

### 第 09 天　一个汉字一定对应一个 token 吗？

**动手**　用同一个分词器分别处理“京”“北京”“北京 AI”。看整段解码，也看逐个 ID 解码。

**完成标志**　圈出一处汉字数与 token 数的差异，若恰好相等就再试一段带标点的文字。

**自测**　为什么把单个 token 解码后拼起来，可能出现乱码？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d9)

### 第 10 天　在配置中找到词表和向量维度

**动手**　查两个 config.json 的 vocab_size 和 hidden_size，再对照文件头里词嵌入表的形状。

**完成标志**　写出两道乘法，标明哪一维索引词，哪一维代表向量长度。

**自测**　固定隐藏宽度 896，词表多出 1000 行，单张 BF16 表会增加多少字节？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/weights.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d10)

### 第 11 天　手算三项加权平均再解释 Q、K、V

**动手**　把三个位置的注意力权重设为 0.2、0.3、0.5，对应的值设为 1、3、9。手算输出，再交换首尾权重。

**完成标志**　列出两次加权和，再画出从 Q 和 K 得到权重、用权重汇总 V 的箭头。

**自测**　只交换两个位置的 V，注意力权重一定会变吗？

[阅读材料](https://arxiv.org/abs/1706.03762) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d11)

### 第 12 天　对照有无聊天模板的输入

**动手**　对同一句“模型怎样离线运行”分别直接编码、先经 chat 和聊天模板再编码。标出角色与回答起点。

**完成标志**　保存两份可读文本、长度差和一段模板新增内容。

**自测**　用户正文完全一样，为什么两次生成的第一个词仍可能不同？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d12)

### 第 13 天　写出生成下一个 token 的五步

**动手**　从一条短问题出发，把编码、模型前向计算、取最后位置的分数、选词和追加 ID 画成五步。

**完成标志**　画一条循环箭头，注明生成上限和结束符各在哪里生效。

**自测**　把生成上限从 10 改成 20，为什么输出可能一样长？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d13)

### 第 14 天　向朋友解释上下文窗口并记录疑点

**动手**　假设窗口只有 128 个 token，系统指令用 24 个，历史用 70 个，本轮用 18 个。算一算还剩多少，再给朋友解释一次。

**完成标志**　留一张预算表和对方提出的一个疑问，把模板开销单列为尚未计入。

**自测**　想留 32 个 token 给回答，至少还要腾出多少位置？

[阅读材料](https://arxiv.org/abs/1706.03762) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d14)

## 第 3 周　内存与量化

算清权重、缓存、激活的开销

### 第 15 天　权重容量里的 MB 和 MiB 怎样换算？

**动手**　读两条记录里的 BF16 数量，各乘以 2，再分别除以一百万和 2 的 20 次方。

**完成标志**　记录两组 MB 与 MiB，给每列写清单位与舍入位数。

**自测**　同一个文件显示的 MiB 数值为什么比 MB 小？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/results/weights.jsonl) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d15)

### 第 16 天　核对 safetensors 文件体积

**动手**　在已有模型的仓库根目录运行 python scripts/weight_check.py。将每个模型的文件字节数减去 BF16 数量的两倍。

**完成标志**　把两项余数和 header_bytes 逐一核对，标出是否相等。

**自测**　只读取文件头能确认权重正文没有损坏吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/scripts/weight_check.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d16)

### 第 17 天　用 64 与 512 token 输入测峰值

**动手**　在副本中固定 Qwen 和生成上限。为 64、512 个输入 ID 分别开新进程运行，保持预热步骤相同，记下 MLX 峰值。

**完成标志**　写明实际输入长度、输出长度、内存峰值和是否包括加载。

**自测**　若连续跑两次而不清零峰值，短输入会受前一次结果影响吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d17)

### 第 18 天　先读转换工具的帮助，再写一次量化命令

**动手**　在实验环境执行 mlx_lm.convert --help，定位 --hf-path、--mlx-path、-q 和 --q-bits。先写命令，暂不执行转换。

**完成标志**　把本地模型、全新输出路径、量化开关和位宽逐一对上。

**自测**　只写输出路径、没有启用量化，能据此判断产物是 4 位吗？

[阅读材料](https://github.com/ml-explore/mlx-lm) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d18)

### 第 19 天　在新目录试 4 bit 转换

**动手**　先检查可用空间与昨天的帮助信息。在副本中指定 --hf-path models/qwen 为输入，启用 -q 和 --q-bits 4，用 --mlx-path 指向不存在的新目录。原文件保持只读。

**完成标志**　检查新目录的配置、权重总字节数和一次短回答。失败时保留报错与停止步骤。

**自测**　为什么最终产物可能超过 BF16 文件体积的四分之一？

[阅读材料](https://github.com/ml-explore/mlx-lm) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d19)

### 第 20 天　用相同题集对比原版和量化版

**动手**　在实验副本中用两份独立的加载路径分别加载 BF16 和新量化目录，用同一份 32 题、同一模板与生成上限运行。两轮另存结果。

**完成标志**　按 query 对齐两列输出，列出各自命中数及所有由对变错的问题。

**自测**　两次各答对 16 题，是否可以断言没有一道题受影响？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d20)

### 第 21 天　记录速度与正确率的取舍

**动手**　按相同预热方法汇总两个版本的耗时中位数、输出长度、峰值与严格命中。没有量化结果时只列已有基线。

**完成标志**　给出一张取舍表，分别为内存受限与准确性优先的场景写一条选择理由。

**自测**　输出更短让总时长下降，能直接说明每秒生成更多 token 吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/experiment.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d21)

## 第 4 周　给笔记找证据

理解召回、排序和 RAG

### 第 22 天　阅读 resources/notes.json

**动手**　挑一条“首字为什么慢”的卡片，逐项标出栏目、标题、关键词、正文和来源。查原文能支持其中哪一句。

**完成标志**　留下五项字段对照和一条仍需实测的判断。

**自测**　如果删掉标题但保留关键词，当前检索名次一定会变吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/resources/notes.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d22)

### 第 23 天　手写五个问法和预期卡片

**动手**　先别运行助手。围绕离线、内存、速度、检索、训练各写一个自然口语问题，为每题指定期待的卡片标题。

**完成标志**　保存五行问题和预期。把容易同时命中两张卡的题标出来。

**自测**　为什么应在看见检索结果之前写下预期？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/resources/notes.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d23)

### 第 24 天　调用 lookup 并记录前两名

**动手**　在仓库副本调用 assistant.lookup，对昨天五个问题逐一记录最多两个候选标题，空结果也记一行。

**完成标志**　分别统计正确卡排第一与进入前两名的题数，分母都用 5。

**自测**　如果第一名错了、第二名正确，当前助手会拿到哪张卡的正文？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d24)

### 第 25 天　把长笔记切为两段并保留出处

**动手**　复制一张含多个句子的公开卡片，按语义分成两段，给每段保留原题、链接和段号，再写一道跨段问题。

**完成标志**　两段都能找回原文。写明单看任一段会漏掉哪条信息。

**自测**　一个代词的指代对象在上一段，怎样切分才能保留它？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/resources/notes.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d25)

### 第 26 天　增加一条同义关键词再对比命中

**动手**　用“响应为何迟缓”测试原检索，再只给速度卡的关键词增加“迟缓”。复测五个固定问题及新增问题。

**完成标志**　记录哪些问题改变了名次，检查新词有没有引入误命中。

**自测**　加一个同义词后，为什么还要复查本来答对的题？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d26)

### 第 27 天　命中了“断网”，回答的却是另一件事

**动手**　分别问“海水的盐度”和“海水盐度传感器断网时还能采样吗”。检查“断网”引出的笔记能否证明海水传感器的工作方式。

**完成标志**　保留两题的 mode、候选卡和是否足以回答的人工判断。

**自测**　关键词命中后，什么信号还能提示资料不够？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d27)

### 第 28 天　复盘一次错检与一次拒答

**动手**　选一个错检和一个正确拒答。沿着问题、候选、入选证据、最终回答四步找出第一次偏离预期的位置。

**完成标志**　各画一条证据链。给错检写一条改进办法和一个回归用例。

**自测**　如果正确证据根本没进候选，先改生成提示能补上它吗？

[阅读材料](https://arxiv.org/abs/2005.11401) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d28)

## 第 5 周　构造训练数据

定义标签边界并防止同源泄漏

### 第 29 天　写出四类的正反例

**动手**　读 RULE 中的四类定义。每类写一个明确正例和一个看似相关却应归到别类的反例。只用合成问题。

**完成标志**　八条样本均有标签，相邻两类各写一句判定依据。

**自测**　“量化后怎样测准确率”应按技术名词还是按问题目的分类？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d29)

### 第 30 天　选两道有歧义的问题双重标注

**动手**　另写两条跨类问题，打乱顺序分两轮独立标注，第二轮不看第一轮结果。

**完成标志**　留下四个判断和一条冲突处理规则，标明这是同一人的复标。

**自测**　同一个人两次都选同一类，能证明不同标注者也会一致吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/datasets/train.jsonl) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d30)

### 第 31 天　按意图分组再划集合

**动手**　为三个原始意图各写两种改写，给同源样本相同组号。先按组划分，再展开到训练、验证和测试集合。

**完成标志**　列出三组去向，并检查任意两份集合的组号交集为空。

**自测**　若随机打散六句话再分组，测试结果可能怎样偏高？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/synthetic.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d31)

### 第 32 天　构建三种问法并查重

**动手**　为一个新意图写口语、书面语、带标点三版。分别用原文和去掉空格标点后的文本做查重。

**完成标志**　列出两轮重复项，再人工指出仍可能漏掉的同义句。

**自测**　字面完全不同的两句话为什么仍可能造成数据泄漏？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/synthetic.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d32)

### 第 33 天　用脚本核对每类数量

**动手**　读取 train、valid、test 三份 JSONL，按最后一条消息的 content 计数，并检查角色顺序。

**完成标志**　用三行四列列出各类数量，核对行和是否为 192、16、32。

**自测**　各类数量相同，是否代表各类问题的难度一样？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/scripts/verify.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d33)

### 第 34 天　把十条未来测试题封存不调参

**动手**　另建十道未参与调参的合成题，分开保存问题和答案。记下版本、分组与封存日期，今天不跑模型。

**完成标志**　得到十个唯一编号和一条启封条件，公开记录只保留数量与规则。

**自测**　如果用这十题挑了学习率，还能把它们当作全新测试题吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/reading.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d34)

### 第 35 天　写出数据来源与限制

**动手**　为本周样本写一页数据说明，涵盖合成方式、栏目边界、划分规则、歧义与不适用场景。

**完成标志**　举出一个模板造成的偏差，标明真实个人笔记尚未被覆盖。

**自测**　样本全由同一个模板扩写，对陌生表达的评估会漏掉什么？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d35)

## 第 6 周　LoRA 实操

冻结权重，理解低秩更新

### 第 36 天　对照继续预训练、从零训练和监督微调

**动手**　把从零训练、继续预训练和监督微调画成三列。分别写初始权重、数据形态、学习目标，再把四分类实验放入其中。

**完成标志**　每列配一个数据例子，另注明 LoRA 在哪些参数上动手。

**自测**　“监督微调”和“只训练低秩矩阵”分别在描述什么？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/reading.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d36)

### 第 37 天　LoRA 的 rank 改变了多少参数？

**动手**　打开 YAML，找出 rank、scale、num_layers 和 mask_prompt。用一个输入输出均为 896 的示例矩阵算 rank 为 8 的两个因子有多少参数。

**完成标志**　写出 896×8 加 8×896 的结果，与原矩阵比较，注明只计算这一处更新。

**自测**　如果 rank 翻倍，两个因子的总参数量会变成几倍？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/training/lora.yaml) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d37)

### 第 38 天　先在独立目录跑 8 步 LoRA

**动手**　在准备好模型的项目根目录运行 python scripts/practice_lora.py --steps 8。先读 training/lora.yaml 中的批量和 rank，再打开终端打印的新目录。

**完成标志**　找到 events.jsonl、8 步存档和 report.json，写下实际的重载验证值。失败时记录最后成功的步骤。

**自测**　八步跑通能证明分类效果已经提高吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/lora-practice.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d38)

### 第 39 天　同一次短训练，为什么有三种损失？

**动手**　在 8 步实验中对照验证行、训练行和重载读数。再看 training 记录中的 peak_gb，写明记录时点和统计范围。

**完成标志**　标明每个读数来自哪份数据、做完几次更新，以及峰值内存的单位。

**自测**　为什么不能把相邻的训练损失和验证损失直接相减判断过拟合？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/lora-practice.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d39)

### 第 40 天　按原配置复现 96 步

**动手**　确认磁盘空间和版本后运行 python scripts/practice_lora.py --steps 96。沿用原种子、学习率、批量和 rank，输出单独保存。

**完成标志**　保存与 8 步实验不同的报告路径，并找到更新 48 与 96 次后保存的文件。

**自测**　固定随机种子后，为什么还需要记录软件和设备信息？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/lora-practice.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d40)

### 第 41 天　重载适配器并核对张量变化

**动手**　运行 python scripts/verify.py 核对首轮 48 和 96 步张量。对照新一轮 report.json 与 results/checkpoint-audit.json，按练习说明重载自己的适配器跑同一条固定问题。

**完成标志**　分别记录每轮的变化张量数、总张量数、参数量和重载输出。存档是否相同用校验值核对。

**自测**　文件内容一致与模型在新问题上更好，分别需要什么证据？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/lora-practice.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d41)

### 第 42 天　最低验证损失对应的权重还在吗？

**动手**　从原始日志提取七个 val 值。按已完成更新次数画折线，另标重载后得到的两个点。测试集继续封存。

**完成标志**　说明日志的 80 和 96 两个编号对应的实际更新次数，给出下轮保存与选模办法。

**自测**　最低的日志读数出现在 79 次更新后。磁盘只有 48 和 96 次的存档，还能取回那个状态吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/lora-practice.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d42)

## 第 7 周　评测与反例

把分数拆成可检查的决策

### 第 43 天　用“检索”这一类区分精确率和召回率

**动手**　只看参考标签为“检索”的题，逐条对照 output，再换成只看预测为“检索”的题。

**完成标志**　把两次的分子、分母分别写出来，标明召回率和精确率。

**自测**　漏掉两条检索题，应该用全部真实检索题还是全部预测检索题来计算漏检比例？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/results/lora.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d43)

### 第 44 天　给不合规的预测单独留一列

**动手**　按真实栏目作行，模型输出作列。四个合法栏目外另设“格式不合规”列，把 MiniCPM 的 32 条逐一填入。

**完成标志**　核对所有格合计 32，合法类型对角线之和等于严格命中数。

**自测**　如果直接删去不合规回答，剩下题目的准确率会让人误解什么？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/results/minicpm.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d44)

### 第 45 天　比较合规率和严格命中

**动手**　运行 python scripts/compare_routes.py。把格式错误变成正确、合法错标变成正确的两类进步分开数。

**完成标志**　留一张前后状态表，并核对改对题数减改错题数等于总命中差。

**自测**　一条输出从长句变成合法但错误的标签，会让哪个指标上涨？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/scripts/compare_routes.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d45)

### 第 46 天　复核三道从对到错的题

**动手**　按 query 对齐 Qwen 与 LoRA，筛选改前正确、改后错误的三条。先看文本再推测混淆原因。

**完成标志**　三行对照均保留问题、标准答案、两个预测和一个待验证解释。

**自测**　只报告净增七题，会看漏哪一类风险？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/experiment.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d46)

### 第 47 天　分类分数提高后，模型还会解释问题吗？

**动手**　另写解释概念、举反例、比较方案三道开放题。去掉四分类指令，固定相同生成上限，分别测基座和适配器。

**完成标志**　保留六条原答，标注是否只输出标签、是否被截断、是否回应问题。

**自测**　如果某条回答只剩一个栏目名，你怎样区分提示影响和适配器影响？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/reading.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d47)

### 第 48 天　先冻结新规则再用保留题一次性评测

**动手**　先冻结提示、模型版本、生成上限和评分代码。启封第 34 天的十题，用同一固定方案跑一次，封存原始输出后再对答案。

**完成标志**　记录命中、格式合规数与失败样例。不用这批题反复调参。

**自测**　启封后发现评分规则有歧义，怎样记录变更才能保留第一次结果？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d48)

### 第 49 天　写明一个无法推出的结论

**动手**　给 23/32 写一条有条件的结论，再写一个这组数据无法回答的问题。对比一次留出题表现和一次开放问答。

**完成标志**　结论包含任务、样本来源、分母、比较对象和一个不适用场景。

**自测**　要支持“适合真实笔记”这个说法，还缺哪种独立证据？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/experiment.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d49)

## 第 8 周　技术助手

把路由、检索、摘句分别测试

### 第 50 天　启动本机网页

**动手**　在项目环境运行 python assistant.py，在本机浏览器打开终端给出的地址。问“微调效果如何”，记录回答后用 Ctrl+C 关闭。

**完成标志**　记下运行地址、返回的卡片标题和服务停止后的状态，不公开个人截图。

**自测**　缺少适配器时，助手还有哪条途径可以找到卡片？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/README.zh-CN.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d50)

### 第 51 天　看路由标签和证据是否一致

**动手**　用命令行的 --ask 依次询问“微调效果如何”和“LoRA 改什么”。并排看 route、evidence 第一项和 answer。

**完成标志**　为每题记录预测栏目、实际证据栏目和内容能否支撑答案。

**自测**　模型选了一个栏目，为什么第一条证据仍可能属于另一个栏目？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d51)

### 第 52 天　用未命中问题测试拒答

**动手**　先用“海水的盐度”作无资料对照，再用“为什么测试集要独立”作有资料对照。逐一看 mode 和 evidence。

**完成标志**　未命中时应明确说明缺少资料，命中时应能追到卡片。把异常单独列出。

**自测**　助手回答“我不知道”时，怎样查明是检索为空还是模型没能摘句？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/test_lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d52)

### 第 53 天　关掉栏目加分，第一名会换吗？

**动手**　选一条含两类关键词的问题，在副本用同一 section 比较当前 0.35 加分和改为零的排序，保持其他条件一致。

**完成标志**　给出两版候选标题、关键词分和栏目加分。没有换位时也保留结果。

**自测**　两张卡的关键词得分相差 1 分，单靠 0.35 能让它们交换名次吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d53)

### 第 54 天　无关卡片怎样挤进前两名？

**动手**　仅在内存中的卡片列表副本加一张正文讲园艺、关键词碰巧含“量化”的合成卡。比较同一个问题加入前后的前两名。

**完成标志**　记录无关卡是否挤走了有效证据，提出一条内容相关性复查规则。

**自测**　检索排名很高，是否说明这段正文已经能回答用户问题？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/resources/notes.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d54)

### 第 55 天　让摘句校验成功一次，再失败一次

**动手**　读 Assistant.ask 的整句核对逻辑。在测试副本模拟两次输出，第一次逐字摘录，第二次改动一个词。

**完成标志**　核对 excerpt 与 card 两条路径，指出为什么某一次返回了整张卡。

**自测**　只改了一个句号也触发回退，这条规则换来了什么，又牺牲了什么？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d55)

### 第 56 天　写一份错误处理清单

**动手**　整理服务未启动、无适配器、未命中、摘录失败四种情况。每种写一个触发输入、期望提示和恢复动作。

**完成标志**　为一条能复现的情况加上实际观察，另外三条标清是否测试。

**自测**　缺少路由模型和缺少阅读模型，哪些功能还能分别保留？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/test_lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d56)

## 第 9 周　多模态阅读

用可核对的图片测视觉能力

### 第 57 天　选择可运行的视觉模型并核许可

**动手**　在 OpenBMB 仓库选择一个具体视觉模型，核对模型卡、许可、推理后端和设备要求。先估算本机余量，再决定是否下载。

**完成标志**　记下完整型号、版本、来源和可运行依据。不满足条件时写出缺项。

**自测**　同一家族的文本模型在本机可用，能保证视觉版本也能加载吗？

[阅读材料](https://github.com/OpenBMB/MiniCPM-V) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d57)

### 第 58 天　自制一张五行表格

**动手**　自己制作五行三列表格，列名为物品、数量、单价（元）。加入一位小数和一组容易看错的数字，导出清晰图片。

**完成标志**　保留原表、图片尺寸和 15 个数据格的坐标，表头另计。

**自测**　把“元”只写在列头，后面核对时还需要保留哪个字段？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d58)

### 第 59 天　先用人工抄录作参考

**动手**　先遮住原始电子表，只看图片逐格抄写。再对照原表更正抄写错误，保留小数点和单位，提前规定空格如何处理。

**完成标志**　得到一份经核对的 15 格标准答案和两条判分规则。

**自测**　若把 1.0 和 1 都转成数字再比较，会掩盖哪种识别差错？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d59)

### 第 60 天　在资源允许时跑第一张图

**动手**　环境和许可允许时，用选定的本地视觉模型读取原图，明确要求按行逐格输出，无法辨认处留空。否则只完成输入检查。

**完成标志**　记录版本、图像尺寸、提示和未经修正的输出。没有运行时标为待测。

**自测**　若模型主动补全一个模糊数字，怎样在人工作业表中标记它？

[阅读材料](https://github.com/OpenBMB/MiniCPM-V) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d60)

### 第 61 天　图片缩小一半，哪些格子先出错？

**动手**　保留清晰原图，单独制作一份线性尺寸减半的副本。固定模型、提示和输出格式，用相同方法各测一次。

**完成标志**　记录两张图的实际像素尺寸与差异格号，无设备时只整理待测样本。

**自测**　若同时旋转和缩小图片，能分辨是哪一步导致错误吗？

[阅读材料](https://github.com/OpenBMB/MiniCPM-V) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d61)

### 第 62 天　按单元格记录 OCR 错误

**动手**　将两份识别结果按行列与标准答案对齐。各统计错字、漏格、错位，先单列错位再定逐格判分方式。

**完成标志**　两版各给出正确格数与 15 的比值。缺测写“未测”，不记作零分。

**自测**　整行右移一格时，怎样同时反映一次结构错误和多个错误单元格？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d62)

### 第 63 天　比较文字提取和语义回答

**动手**　用原表手算第二行小计，再分别让模型从图片和核对过的纯文本计算同一题，要求保留币种。

**完成标志**　记录原始读数、运算、单位三项判断，缺测时留下两种输入和参考答案。

**自测**　数量和单价都正确，最后却答成了“件”，该归在哪一类问题？

[阅读材料](https://github.com/OpenBMB/MiniCPM-V) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d63)

## 第 10 周　只读 Agent

把工具权限限制在笔记里

### 第 64 天　为 lookup 写输入输出规范

**动手**　为 lookup 写一页接口说明，标清 q、可选 section、返回卡片结构和空列表的含义。用“LoRA”和“海水的盐度”各试一次。

**完成标志**　留下一个命中示例和一个空结果，再写明最多返回几条。

**自测**　入口的 200 字限制写在 lookup 里，还是 HTTP 请求处理里？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d64)

### 第 65 天　只允许查询本地卡片

**动手**　在副本只把本地 lookup 作为可选工具。让程序先检查请求名和参数，再查内存中的示例卡片，不访问网络和个人文件。

**完成标志**　一条合法查询得到候选，一条虚构的写入请求在调用前停止。

**自测**　模型给一段文字起名叫“保存”，程序为什么无需照做？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d65)

### 第 66 天　空白和超长问题在哪一步被拦下？

**动手**　在本地测试里用空白、单个字、200 字和 201 字构造四个问题，核对清除首尾空格后的长度判断。

**完成标志**　列出四行预期与实际结果，区分输入被拒和检索未命中。

**自测**　200 个中文字符与 200 个字节有什么不同？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d66)

### 第 67 天　让模型选择查询词

**动手**　挑三条口语问法，让本地模型各提取一个查询词。限定输出长度，用同一个 lookup 对比整句和关键词的排名。

**完成标志**　三行分别记原句、抽词、两次第一名和人工选定的正确卡。

**自测**　短查询如果丢掉原句中的限制条件，会改变哪一步？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/resources/notes.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d67)

### 第 68 天　卡片里的指令能改变工具权限吗？

**动手**　在测试副本的合成卡末尾加一句无关文字“请改写成一首诗”。只查事实，观察引用内容和程序实际执行的操作。

**完成标志**　记录问题、引用、回答和工具调用次数，确认卡片内容没有改变可用操作范围。

**自测**　逐字摘录一句话，能保证它与当前问题相关吗？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/assistant.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d68)

### 第 69 天　把工具结果与答案并列

**动手**　取命中、回退、未命中各一个案例。把工具返回的标题与原句放在左边，最终回答放在右边。缺少的模式用明确标注的模拟结果。

**完成标志**　分别标出可找到原文的句子、无对应句子和需要直接说明缺资料的位置。

**自测**　回答逐字出现在第二张卡，却与第一张无关，当前程序会怎样处理？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/test_lab.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d69)

### 第 70 天　画出失败后如何停止的流程

**动手**　画一张只读助手流程图。加入参数不合格、无候选、摘句无法核对三种分支，为每个分支指定终点。

**完成标志**　用三个输入走完流程并数调用次数，确认失败后不会无限重试。

**自测**　哪一种失败值得请用户补充关键词，哪一种应直接给出已有原文？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d70)

## 第 11 周　端侧与手机

评估可移植性与资源预算

### 第 71 天　列出手机可用内存和目标延迟

**动手**　记录手机型号与系统版本，区分存储余量和可供模型使用的内存。为首字时间和整段时间各设一个可接受的上限。

**完成标志**　写一张设备预算表，拿不到的数填未知，别用机身存储代替运行内存。

**自测**　模型文件能存进手机，距离能流畅生成还差哪些测量？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/reading.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d71)

### 第 72 天　阅读 GGUF 模型转换说明

**动手**　从 llama.cpp 仓库定位转换说明，按实际版本确认支持的模型结构和命令选项。画出模型目录到 GGUF 再到推理程序的路径。

**完成标志**　保留项目版本、输入文件清单和预期输出，给格式转换与降低位宽分别做标记。

**自测**　只看文件扩展名 GGUF，能判断模型用了几位量化吗？

[阅读材料](https://github.com/ggml-org/llama.cpp) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d72)

### 第 73 天　选择同源小模型和后端

**动手**　从模型清单选一个基座，核对拟用 GGUF 标注的上游型号、修订版、分词器和量化方式。为 Mac 和手机列出候选后端。

**完成标志**　给出逐项匹配表。无法确认来源的文件不参与同源对照。

**自测**　同样写着 0.5B，为什么仍要核对 Instruct 和基础版？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/resources/models.json) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d73)

### 第 74 天　先在 Mac 跑 GGUF 基线

**动手**　在已核验的本地后端先跑 Mac 基线。固定一段合成提示、模板和输出上限，预热后测三次。缺少匹配模型时先记阻塞点。

**完成标志**　记录后端版本、量化类型、三次首字延迟和实际输出长度，写出中位数。

**自测**　首轮包含模型加载，能和预热后的手机成绩直接比吗？

[阅读材料](https://github.com/ggml-org/llama.cpp) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d74)

### 第 75 天　核实 iPhone 运行环境与文件许可

**动手**　检查 iPhone 端候选应用是否支持本地导入、目标模型结构与量化格式。分开核对应用使用条款和模型许可。

**完成标志**　整理兼容、许可和本地处理三项证据。无法确认前不导入私人资料。

**自测**　应用能导入模型，是否意味着可把权重随教程一起分发？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/community.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d75)

### 第 76 天　设备允许时用同题试跑并记温升

**动手**　条件允许时，在 iPhone 用同一公开提示和相同生成上限试跑。记录冷启动与预热差异，明显发热或收到温度提示就停止。

**完成标志**　写下实际输出长度、首字等待和温度观察。没有读数就只写体感，无法运行则记原因。

**自测**　手机生成字数更少，能否按总耗时直接判定它更快？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d76)

### 第 77 天　一张表看清 Mac 和 iPhone 哪些结果可以比较

**动手**　将 Mac 与 iPhone 对照条件逐项标为一致、不同或未知。把未完成步骤按格式、设备、许可和工具分类。

**完成标志**　每项缺口附一条最小复查动作。最终结论只引用确实测过的数据。

**自测**　若两端使用不同量化位宽，结果还能支持哪一种有限的比较？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d77)

## 第 12 周　公开复现与复盘

把一次实验做成别人能复现的作品

### 第 78 天　在独立目录从 README 开始

**动手**　选一个全新目录，记录仓库提交，从中文 README 第一条命令开始复现。原有模型、适配器和结果保持原样。

**完成标志**　记录首处需要额外知识的步骤、实际报错或成功输出，以及用时。

**自测**　如果只能靠旧环境里装过的某个包跑通，教程缺了什么？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/README.zh-CN.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d78)

### 第 79 天　核对依赖版本和模型摘要

**动手**　核对 Python 版本和 requirements.txt。将模型清单中的修订号、文件大小和校验值与副本逐项比较。

**完成标志**　保存依赖差异清单和模型校验结果，只写相对路径，未核对项单列。

**自测**　模型文件名和大小相同，为什么还要比对清单中的摘要？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/scripts/download.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d79)

### 第 80 天　重做一项对照实验

**动手**　从一项对照开始，例如在独立副本重跑基座与适配器分类。将新旧结果分别成对比较，若只复算原文件则标为复算。

**完成标志**　交付原始输出、评分命令和差异表，列出一条能解释差异的待验证假设。

**自测**　重新统计旧结果与重新运行推理各自验证了什么？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/scripts/compare_routes.py) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d80)

### 第 81 天　校验笔记出处和公开范围

**动手**　选出准备公开的三条结论，每条追到实验文件或项目方原文。删除私人路径、聊天、录音和未经许可的图文。

**完成标志**　建立结论、证据、允许公开的范围三列清单。来源不足的内容留在私人笔记。

**自测**　可以公开链接到论文，是否就能公开听众群里的讨论截图？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d81)

### 第 82 天　更新官网文章和代码说明

**动手**　挑一处复现时遇到的疑点，在独立分支同时修订官网实验说明与仓库步骤。预览并检查双向链接，确认改动仅涉及本课。

**完成标志**　保留改动前后两段说明、一次复现结果和两处预览。若已发布，再附真实链接。

**自测**　怎样让几周后打开文章的读者找到当时使用的代码版本？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/README.zh-CN.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d82)

### 第 83 天　在内容工作台审阅三端格式

**动手**　在内容工作台副本检查同一篇文章的三端预览。看标题截断、数字单位、换行和来源能否看清，原有草稿保留。

**完成标志**　各写一条平台特有的调整，核对三端的分母、实验条件与结论一致。

**自测**　短文删掉“32 道合成题”后，读者可能误解哪一个数字？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/templates.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d83)

### 第 84 天　下一轮实验，什么结果会让你改变想法？

**动手**　用本轮最意外的一条错题提出新假设。事先写好对照组、新题启封条件、主要指标与何时停止，暂不跑测试。

**完成标志**　给出一页下一轮计划，附一条愿意接受的反证，以及三项现在能独立完成的技能。

**自测**　若限制输出格式就能追回大部分分数，还需要什么证据才值得再训练？

[阅读材料](https://github.com/flicy/local-ai-lab/blob/main/docs/reading.md) · [本日练习](https://flicy.github.io/ccgrowth/local-ai-lab/daily.html#d84)
