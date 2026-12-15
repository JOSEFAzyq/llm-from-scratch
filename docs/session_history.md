# 学习会话与上下文交接记录

## Session 01

会话名称：01｜从零手写 GPT 与现代 LLM 学习基础

归档日期：2026-12-08

### 一、历史学习背景

学习者最初以 TinyStories 小型语言模型训练为切入点学习 Transformer。

在已有 GPT 实现的基础上，学习目标逐渐扩展到现代 LLM 底层原理。

当前达成的长期方向：

从零手写 GPT，逐步掌握现代 LLM 架构、训练工程、推理优化和后训练技术。

TinyStories 继续作为当前实验平台。

### 二、本会话完成的主要工作

1. 检查已有 GPT 架构和训练代码。
2. 确认手写 MHA 的基本数学计算和维度变换合理。
3. 确认 TransformerBlock 使用 Pre-LayerNorm 和 Residual Connection。
4. 确认 SwiGLU 实现的基本结构。
5. 分析 ReLU 与 SwiGLU 的近似等参数量设计。
6. 检查 Dataset 的 Next Token Prediction 构造。
7. 检查 BF16 Autocast 训练流程。
8. 检查训练吞吐量、GPU 计时和峰值显存统计。
9. 分析跨实验固定验证集的问题。
10. 讲解 LayerNorm 数学原理。
11. 完成均值和方差手写练习及纠错。
12. 讲解 LayerNorm 的 Weight 和 Bias。
13. 讲解 RMSNorm 数学原理。
14. 讲解数学期望 E 和方差公式展开。
15. 讲解 RMS 与方差的关系。
16. 完成 RMSNorm 核心计算练习及纠错。
17. 讲解 square、sqrt、rsqrt 的区别。
18. 讲解 FP32 与 BF16 归一化计算。
19. 完成 RMSNorm 类的首次实现及 Review。
20. 建立 GitHub 仓库代码读取工作流。
21. 确定长期学习档案维护方式。

### 三、本会话重要代码

仓库：
https://github.com/JOSEFAzyq/llm-from-scratch

默认分支：main

主要代码：

    config.py
    train.py
    train_fn.py
    generate.py
    evaluate.py
    evaluate_compare.py
    prepare_fixed_val.py
    inspect_optimizer.py
    src/dataset.py
    src/models/attention.py
    src/models/feed_forward.py
    src/models/transformer_block.py
    src/models/transformer.py
    src/models/gpt.py

源代码不在本文件重复保存。

新的会话应优先读取 GitHub 最新文件。

### 四、当前模型

    EXPERIMENT_NAME = "model_v4_bf16"
    FFN_TYPE = "swiglu"

    BLOCK_SIZE = 128
    D_MODEL = 256
    HIDDEN_DIM = 682
    NUM_HEADS = 4
    NUM_LAYERS = 4

    BATCH_SIZE = 16
    LEARNING_RATE = 3e-4
    STEPS_PER_EPOCH = 200
    TOTAL_STEPS = 40001
    VAL_STEPS = 10

当前模型使用：

- Learned Absolute Position Embedding
- Multi-Head Attention
- Causal Mask
- Pre-LayerNorm
- Residual Connection
- SwiGLU
- Final LayerNorm
- BF16 Autocast（硬件支持时）

### 五、当前学习断点

学习者已经提交手写 RMSNorm 类。

首次测试：

    torch.allclose(y1, y2, atol=1e-6)

实际结果：

    False

已发现两个核心错误：

1. 使用 x.sqrt().mean()，而不是 x.square().mean()。
2. 错误地为 RMSNorm 添加 Bias。

ChatGPT 已提供修正方案，但尚未收到修正后的实际测试结果。

正确的核心逻辑应为：

    input_dtype = x.dtype
    x = x.float()

    mean_square = x.square().mean(
        dim=-1, keepdim=True
    )

    x_hat = x * torch.rsqrt(mean_square + self.eps)

    output = x_hat * self.weight

    return output.to(input_dtype)

只有 Weight，没有 Bias。

### 六、下一会话第一项任务

从 GitHub 读取最新 RMSNorm 实现。

如果尚未提交修正代码，先完成修正及测试。

测试要求：

- 输出 Shape 为 [16,128,256]。
- 参数数量为 256。
- 不存在 NaN 或 Inf。
- 与相同 eps 和 Weight 的 nn.RMSNorm 输出近似一致。
- 零向量输入能够正常处理。
- 验证梯度能够正常传播。

实际测试通过后再开始模型集成。

### 七、后续模型集成计划

在 config.py 中增加：

    NORM_TYPE = "layernorm"

或者：

    NORM_TYPE = "rmsnorm"

需要检查和修改的相关模块：

    src/models/transformer_block.py
    src/models/transformer.py
    src/models/gpt.py
    train.py
    train_fn.py
    generate.py
    其他负责 Checkpoint 加载和模型重建的脚本

注意：

旧 Checkpoint 没有 norm_type 字段时，应按旧架构默认使用 LayerNorm。

不能直接将 LayerNorm Checkpoint 当作 RMSNorm Checkpoint 严格加载，因为参数结构不同。

模型架构切换时应区分旧模型正常恢复与新模型架构转换。

### 八、下一实验

    model_v5_rmsnorm

实验目标：

在保持其他主要配置不变的情况下，比较 LayerNorm 和 RMSNorm。

重点记录：

- Validation Loss
- Train Loss
- Tokens/s
- Peak VRAM
- Parameter Count
- Generation Samples

当前没有实际 v5 实验结果。

### 九、教学方式交接

学习者希望：

- 理解原理而不只是调用 API。
- 自己手写核心代码。
- ChatGPT 负责讲解和代码检查。
- 数学符号需要解释含义。
- 数学推导不跳过关键步骤。
- 优先使用具体数字举例。
- 结合 PyTorch 代码和 Tensor Shape。
- 每次只学习一项主要技术。
- 不盲目扩大模型规模。

学习者曾明确表示 Codex 的交互方式不太适合当前教学，因此优先使用普通 ChatGPT 教学对话与 GitHub 代码读取相结合。

### 十、GitHub 权限状态

已经验证普通 ChatGPT 对话能够读取仓库信息、目录和源代码。

GitHub 端已安装 ChatGPT Codex Connector。

上次实际查询结果：

    pull = true
    push = false

因此尚未确认普通 ChatGPT 对话具有写入权限。

当前学习文档由 ChatGPT 整理，学习者负责提交。

后续如具备写入能力，ChatGPT 默认仅负责 docs 目录维护，不修改模型核心代码。

### 十一、下一会话建议名称

02｜现代 LLM 架构进阶：RMSNorm 与 RoPE

### 十二、新会话启动指令

请读取以下 GitHub 仓库：

https://github.com/JOSEFAzyq/llm-from-scratch

优先读取 docs/README.md、teaching_rules.md、learning_progress.md 和 session_history.md，恢复学习进度和教学规则。

然后读取与 RMSNorm 有关的最新源代码，继续上一次课程。

不要重新从 Transformer 基础开始讲解，也不要直接替我完成全部模型代码。

优先检查 RMSNorm 当前实现及验证状态，然后指导我完成 GPT v5 模型集成与对照实验。

---

## Session 02

会话名称：02｜中文对话基线准备与 BPE Tokenizer

归档日期：2026-12-09

### 一、方向与环境

项目「鸡哥 LLM From Scratch 之旅」转向从零训练并部署中文小型对话模型。环境为 RTX 4060 8GB、32GB 系统内存、Windows 和 PyTorch。TinyStories、`model_v4_bf16` 和 Session 01 的 RMSNorm 首次测试均为历史记录。

### 二、已完成及待核实

- 本地 `help/rms_norm.py` 已修正 square/sqrt 混淆并移除 Bias。学习者报告输出 `torch.Size([16, 128, 256])`、参数量 256，与 `nn.RMSNorm` 一致性为 `True`。边界条件和梯度测试待完成，GPT 集成和对照训练暂缓。
- 已下载 Chinese Cosmopedia 前五个 Parquet 分片，完成非随机初步统计。详细数据见[实验历史](experiment_history.md)。`opencsg/smoltalk-chinese` 尚未确定或下载，数据许可证及部署条件待核实。
- 已讲解字符级 Tokenizer、BPE 基本思想、相邻 Pair 计数、词表与序列长度的权衡和词表相关参数量。本地 `test/bpe.py` 已将相邻 Pair 用 tuple 计数，学习者尚未反馈修正后的运行结果。
- 本地静态核查确认 `train.py` 仍把 `VAL_FIX_DATA_PATH` 的 NPZ 传给按原始 `uint16` 读取的训练 `GPTDataset`。训练入口尚未接入持久化验证样本。

### 三、下一会话的第一项练习

先查看当前版本的 `test/bpe.py` 和学习者的 tuple 计数输出。请学习者用 `while` 指针自行完成 `merge_pair`，验证空输入、单 Token、无匹配、末尾匹配和重叠候选。ChatGPT 负责逐步讲解、代码 Review 和检查实际测试结果。当前 `merge_pair` 只有骨架，完整 BPE 尚未实现。

完成字符级 BPE 后，按[学习路线](learning_roadmap.md)推进 Byte-level BPE、正式中文 Tokenizer、固定数据集、中文 Base Model 和 SFT，建立带固定能力评估集的中文对话基线后再继续架构对照实验。

### 四、教学分工

延续数学推导、手写核心代码、逐步练习、Code Review、实际测试和控制变量实验。ChatGPT 负责原理、课程设计和代码检查，学习者负责核心实现和模型实验，Codex 可协助维护档案及非核心工程任务。

### 五、BPE 练习增量记录

学习者已学习 Token Pair 的 tuple 结构及 Token 边界，并手写 `merge_pair`。首次实现的 `while i < len(tokens)-1` 会遗漏未参与合并的尾 Token。已改为 `while i < len(tokens)`，并在访问 `tokens[i+1]` 前用 `and` 短路保护。修正后的实现已通过 ChatGPT 静态 Code Review。源码已有边界用例断言，实际测试结果待记录。

## Session 03

会话名称：03｜Tokenizer 底层原理：BPE、Byte-level BPE 与中文词表设计

归档日期：2026-12-15。第三阶段 Tokenizer 核心算法学习已结束。

### 一、开始时承接的任务（历史）

1. 确认 Pair 频率统计使用 tuple 作为键，并检查实际计数输出。
2. 运行 `merge_pair` 边界测试并记录实际结果。
3. 组合 Pair 统计与 `merge_pair`，实现 BPE Train 循环。
4. 维护 Vocabulary 和有序 Merge Rules。
5. 实现 Encode 与 Decode。
6. 进入 Byte-level BPE。

### 二、结束时的实现与验证

- 字符级 `test/bpe.py` 已实现 tuple 计数、非重叠合并、训练、规则重放和编解码。早期 `test/byte_bpe.py` 用于学习 UTF-8 和预切分，训练循环存在重复重建原始字节序列的限制。
- `test/byte_bpe_v2.py` 使用整数 ID、频率加权和 Rank-based Encode。`test/byte_bpe_v3.py` 增加 Pair 倒排索引、增量更新、Heapify 与 Lazy Deletion。已学习复杂度与贪心算法的局限。
- `test/byte_bpe_final.py` 加入特殊 Token、保存与加载。`test/train_custom_tokenizer.py` 提供真实语料训练和评估入口。以上按本地工作区静态核查，未据此推断各版本测试通过。
- [4096 实验](experiment_history.md)记录了 2000 篇训练、200 篇验证、种子 42，验证集 Round-trip 通过，字节级序列长度缩减 73.1801%。两组行号无交集，内容级去重待验证。V2/V3 Benchmark 和峰值内存暂无归档结果。

### 三、下一会话从词表选择开始

先读取 `artifacts/tokenizers/custom_4096/` 下三份 JSON，按同一划分比较 4096、8192、16384，结合压缩率和模型成本选词表。停止新增 BPE 优化版本。核心数学、架构和算法深入讲解，普通工程代码可一次提供完整实现。

正式接入前需注意，`scripts/prepare_data.py` 仍面向 TinyStories，预处理、`train.py` 和 `generate.py` 仍使用 AutoTokenizer。训练 Dataset 仍误接 `VAL_FIX_DATA_PATH`，压缩 NPZ 与原始 uint16 memmap 不兼容。后续按[学习路线](learning_roadmap.md#十三当前优先路线)完成数据隔离、生成中文二进制数据、修复路径并统一加载方式，再从随机权重开始中文预训练。
