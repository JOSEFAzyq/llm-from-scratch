# 学习进度

最后更新：2026-12-15

## 一、当前学习阶段

第三阶段 Tokenizer 核心算法学习已结束。当前任务是选择正式中文词表，再接入预处理和 GPT。`model_v4_bf16` 为 TinyStories 历史配置。

- **已讲解**：字符级 Tokenizer、BPE 基本思想、相邻 Token Pair 频率、Pair 的 tuple 结构与 Token 边界、`Counter` 与 `zip`、词表大小与序列长度的权衡、Embedding 和 LM Head 参数量。
- **已实现（本地静态核查）**：`test/bpe.py` 已使用 `zip(tokens, tokens[1:])` 产生的 tuple 作为 `Counter` 的键。学习者已手写 `merge_pair`，并修正首次实现中 `while i < len(tokens)-1` 遗漏未合并尾 Token 的问题。
- **静态 Review 已通过**：修正后的实现使用 `while i < len(tokens)` 遍历所有 Token，并先检查右邻居是否存在，再通过 `and` 的短路机制安全访问 `tokens[i+1]`。
- **已讲解并实现**：字符级 BPE 训练与编解码、UTF-8 字节级 BPE、预切分、整数 ID 与频率加权、按合并优先级编码、Pair 倒排索引、增量计数、堆及延迟删除、特殊 Token 和保存加载。已分析训练与编码复杂度。
- **静态验证**：已核对各教学版本和训练入口，4096 产物含 256 个基础字节、3833 条合并规则和 7 个特殊 Token。源码中的单元测试和 V2/V3 Benchmark 断言缺少独立运行记录。
- **运行验证**：[中文 4096 实验](experiment_history.md)已训练 2000 篇，验证 200 篇，Round-trip 通过。行号无交集，内容级去重待验证。
- **待完成**：8192、16384 对照，选定正式词表及预训练数据划分。当前 Tokenizer 抽样只用于词表实验。
- **数据准备**：已通过 HF-Mirror 下载 `opencsg/chinese-cosmopedia` 前五个 Parquet 分片，共 1,347,373 条、5.65 GiB，已完成非随机初步抽样。`opencsg/smoltalk-chinese` 是 SFT 候选，待定且尚未下载。数据许可证及部署条件待核实。

## 二、已实现的基础知识与模型功能

以下状态表示已经在学习项目中实现或应用，不代表所有理论细节均已完全掌握。

### Python 与 PyTorch

- [x] Tensor 基础操作
- [x] Tensor Shape 分析
- [x] Broadcasting 广播机制
- [x] reshape 和 transpose
- [x] nn.Module
- [x] nn.Parameter
- [x] nn.ModuleList
- [x] nn.Linear
- [x] nn.Embedding
- [x] 自动求导
- [x] 前向传播与反向传播
- [x] GPU Device 管理

### GPT 基础架构

- [x] Tokenizer 与 Token ID
- [x] Token Embedding
- [x] Learned Absolute Position Embedding
- [x] Query、Key、Value
- [x] Scaled Dot-Product Attention
- [x] Causal Mask
- [x] Softmax
- [x] Multi-Head Attention
- [x] Residual Connection
- [x] LayerNorm
- [x] Pre-Norm TransformerBlock
- [x] ReLU FeedForward
- [x] Transformer 多层堆叠
- [x] Final LayerNorm
- [x] LM Head
- [x] Decoder-only GPT

### 模型预训练

- [x] Next Token Prediction
- [x] Dataset 输入和标签错位构造
- [x] NumPy memmap 数据读取
- [x] 随机 Token 窗口采样
- [x] DataLoader
- [x] CrossEntropyLoss
- [x] AdamW
- [x] Training Loop
- [x] Validation Loop
- [x] Train / Eval 模式切换
- [x] Checkpoint 保存
- [x] 模型及优化器状态恢复
- [x] Global Step 管理
- [x] Tokens/s 统计
- [x] GPU 峰值显存统计
- [x] GPU 同步与训练计时

### 模型生成

- [x] Autoregressive Generation
- [x] Logits 转换概率
- [x] Temperature Sampling
- [x] Multinomial Sampling
- [x] EOS 停止生成
- [x] Context Window 截断
- [x] 固定 Prompt 批量评估
- [x] 独立生成随机种子
- [x] 生成结果保存

### 现代 LLM 技术

- [x] SwiGLU 数学原理
- [x] SwiGLU 手写实现
- [x] ReLU 与 SwiGLU 近似等参数量设计
- [x] BF16 基本概念
- [x] PyTorch Autocast
- [x] BF16 混合精度训练
- [ ] RMSNorm 模型集成
- [ ] RoPE
- [ ] MQA
- [ ] GQA
- [ ] Weight Tying
- [ ] KV Cache

## 三、RMSNorm 练习与暂缓事项

### 已讲解或完成练习的内容

- [x] LayerNorm 的归一化维度
- [x] 均值计算
- [x] 总体方差计算
- [x] 标准差
- [x] 中心化与缩放
- [x] LayerNorm Weight 和 Bias
- [x] 数学期望 E 的含义
- [x] 方差公式展开
- [x] RMS 与方差的数学关系
- [x] RMSNorm 数学原理
- [x] RMSNorm 与 LayerNorm 的区别
- [x] RMSNorm 核心计算练习
- [x] epsilon 的作用
- [x] rsqrt 算子
- [x] FP32 归一化计算与 BF16 的关系
- [x] RMSNorm 类的首次实现及代码 Review

### 已实现与已验证

- [x] 本地 `help/rms_norm.py` 已改用 `x.square().mean(...)`，仅保留可学习 Weight。
- [x] 学习者报告独立前向验证结果：输出 `torch.Size([16, 128, 256])`，参数量 256，与 `nn.RMSNorm` 的一致性检查为 `True`（`torch.allclose(y1, y2, atol=1e-6)`，两者 `eps=1e-5`）。

### 尚未完成

- [ ] 确认修正后的代码已经提交 GitHub
- [ ] 验证输出没有 NaN 或 Inf
- [ ] 验证零向量输入
- [ ] 验证反向传播
- [ ] 增加 NORM_TYPE 配置
- [ ] 接入 TransformerBlock
- [ ] 替换 Transformer 最终归一化层
- [ ] 更新训练 Checkpoint 配置
- [ ] 更新生成模块的模型加载逻辑
- [ ] 验证旧模型 Checkpoint 兼容性
- [ ] 进行 RMSNorm 对照训练

GPT 的 Block 和最终归一化层仍使用 LayerNorm。RMSNorm 集成及对照训练暂缓，优先建立中文对话基线。

## 四、当前模型配置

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

模型结构：

- Learned Absolute Position Embedding
- Causal Multi-Head Attention
- Pre-LayerNorm
- Residual Connection
- SwiGLU FeedForward
- Final LayerNorm
- 独立的 Token Embedding 和 LM Head
- 支持 BF16 Autocast

## 五、训练工程待完善事项

- [ ] 确认训练和验证数据不存在泄漏
- [ ] 跨 GPT 训练实验固定验证集（Tokenizer 的行号划分已单独归档）
- [ ] 独立训练与验证随机数生成器
- [ ] 统一实验随机种子
- [x] 可配置的 BF16 开关（`config.USE_BF16`，训练入口另检查 CUDA 设备与 BF16 支持）
- [ ] 保存随机数生成器状态
- [ ] Gradient Clipping
- [ ] Learning Rate Warmup
- [ ] Cosine Learning Rate Scheduler
- [ ] Gradient Accumulation
- [ ] AdamW 参数分组
- [ ] 持久化训练指标
- [ ] 更严谨的单变量对照实验

以上属于后续完善事项，不要求在当前章节全部实现。

已知问题仍存在。`train.py` 的训练 Dataset 将 `VAL_FIX_DATA_PATH` 指向的 `fixed_val_2048.npz` 作为原始 `uint16` 文件读取。实际验证从 `VAL_DATA_PATH` 随机采样，`val_batches` 只固定单次运行内的样本。详见[错题本 M008](mistakes.md#m008验证集固定范围的误区)。

## 六、下一课执行顺序

1. 对照 `custom_4096/corpus_split.json` 的源文件信息和行号，固定词表实验样本、预切分规则、最低频率与特殊 Token。
2. 比较三档词表的实际大小、CPT、BPT、序列长度缩减、吞吐量和模型成本，逐档核对 Round-trip。
3. 选定词表后按[学习路线](learning_roadmap.md#十三当前优先路线)进入正式数据预处理。停止新增 BPE 优化版本。

## 七、GitHub 状态

仓库：
https://github.com/JOSEFAzyq/llm-from-scratch

默认分支：main

截至初始化日期：

- 已验证仓库读取功能。
- 已成功读取 config.py。
- 已获取 src/models 目录结构。
- 上次查询时尚未发现正式接入模型目录的 rms_norm.py。
- 当前 ChatGPT 连接报告只有读取权限。

新会话应重新检查实际仓库状态，不应假设以上状态永远不变。
