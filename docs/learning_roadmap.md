# LLM From Scratch 学习路线

## 一、长期目标

在 NVIDIA RTX 4060 8GB、32GB 系统内存、Windows 和 PyTorch 环境下，从零实现、训练并部署中文小型对话语言模型。通过从随机权重开始的预训练、后训练和小模型架构对照实验，研究模型能力、训练成本和推理效率的取舍。

最终希望具备以下能力：

- 独立实现 Transformer 和 GPT。
- 理解现代 LLM 的核心组件。
- 阅读 LLaMA、Qwen 等主流语言模型的核心源码。
- 独立构建预训练及评估流程。
- 分析模型训练中的数值问题。
- 分析显存、计算量及推理性能。
- 理解模型微调和后训练的基本原理。
- 在低资源环境部署中文对话模型，后续深入研究前沿架构和底层算子。

## 二、学习原则

理解原理 → 手写实现 → 单元测试 → 模型集成 → 对照实验 → 分析结果

优先学习底层原理，不以调用现成框架完成任务作为主要学习目标。

以中文对话为当前主线，在消费级 GPU 的预算内设计实验。TinyStories 及其小型 GPT 保留为历史实验平台。

## 三、阶段一：Transformer 与 GPT 基础

状态：主要功能已实现。

学习内容：

- Tensor 基础
- Tokenization
- Embedding
- Position Embedding
- Self-Attention
- Multi-Head Attention
- Causal Mask
- Softmax
- Residual Connection
- LayerNorm
- FeedForward
- Pre-Norm / Post-Norm
- TransformerBlock
- Decoder-only GPT
- LM Head

阶段目标：独立实现基础 GPT 模型，并能够解释每个核心模块的数据流和 Tensor Shape。

## 四、阶段二：语言模型预训练

状态：基础训练流程已实现。

学习内容：

- Next Token Prediction
- 训练数据预处理
- Dataset 和 DataLoader
- Token 窗口采样
- CrossEntropyLoss
- Backpropagation
- AdamW
- Training Loop
- Validation
- Checkpoint
- 断点续训
- 自回归文本生成
- 基础模型评估

历史阶段目标是通过故事续写实验理解完整训练闭环。当前路线将这套经验用于从随机权重训练中文 Base Model。

## 五、阶段三：现代 LLM 架构

状态：已有部分独立实现及历史实验，新增架构对照排在中文对话基线之后。

### 3.1 SwiGLU

状态：已实现。

- ReLU、SiLU、GLU 的区别
- 门控机制
- SwiGLU 数学公式
- FFN 参数量对比
- 手写实现

### 3.2 RMSNorm

状态：手写模块已修正，学习者已报告基础前向验证结果。边界及梯度测试待完成，GPT 集成和对照训练暂缓。

- LayerNorm 数学原理
- 均值、方差、标准差
- RMS
- 数学期望 E
- RMS 与方差的关系
- RMSNorm 数学公式
- rsqrt
- 归一化与混合精度
- 手写实现
- 单元测试
- 模型集成和对照实验

### 3.3 RoPE

状态：待学习。

- 为什么 Attention 需要位置编码
- 绝对位置编码与相对位置信息
- 二维坐标与向量
- 三角函数基础
- sin 和 cos
- 向量旋转
- 旋转矩阵
- 内积与相对位置
- RoPE 频率计算
- Q 和 K 的旋转
- Tensor 维度变换
- 手写 RoPE
- 模型集成及对照实验

### 3.4 MQA 与 GQA

状态：待学习。

- MHA 的计算和参数结构
- Query Heads 与 KV Heads
- Multi-Query Attention
- Grouped-Query Attention
- Q/K/V 的 Shape
- KV Head 共享机制
- 参数量和显存变化
- 与 KV Cache 的关系
- 手写实现及验证

### 3.5 Weight Tying

状态：待学习。

- Token Embedding 矩阵
- LM Head 权重矩阵
- 输入与输出词表空间
- 参数共享
- 权重共享后的参数量
- Checkpoint 兼容性

阶段目标：将基础 GPT 逐步演进为具有现代 LLaMA 风格核心组件的小型语言模型。

不要求完全复刻某个商业模型的全部结构。

## 六、阶段四：训练工程与性能优化

状态：部分内容已实现。

学习内容：

- FP32、FP16、BF16
- Autocast
- GradScaler
- 浮点数精度与数值稳定性
- Gradient Norm
- Gradient Clipping
- AdamW Weight Decay
- Parameter Groups
- Learning Rate Warmup
- Cosine Scheduler
- Gradient Accumulation
- Effective Batch Size
- 训练随机性与可复现性
- Tokens/s
- GPU 异步执行
- CUDA Synchronization
- 显存构成
- Activation Checkpointing
- PyTorch SDPA
- FlashAttention 原理
- 算子融合
- 性能 Profiling

阶段目标：理解模型训练的速度、稳定性、显存消耗和优化方法。

## 七、阶段五：LLM 推理原理

状态：已实现基础自回归生成。

后续学习内容：

- Greedy Decoding
- Temperature
- Top-K
- Top-P
- Repetition Penalty
- Prefill
- Decode
- KV Cache
- KV Cache Tensor Shape
- RoPE 与缓存位置
- MHA/GQA 与缓存显存
- 增量推理
- Time To First Token
- Decode Tokens/s
- 推理吞吐量与延迟
- Batch Inference

阶段目标：理解现代 LLM 如何高效生成文本，并实现基础 KV Cache 推理。

## 八、阶段六：模型后训练

状态：待学习。

建议顺序：

1. Base Model 与 Chat Model 的区别
2. Instruction Dataset
3. Chat Template
4. Supervised Fine-Tuning
5. Loss Masking
6. LoRA
7. QLoRA
8. Preference Dataset
9. DPO
10. Reward Model
11. RLHF
12. PPO、GRPO 等方法

阶段目标：理解预训练语言模型如何进一步获得指令遵循等能力。

## 九、阶段七：模型量化与部署

状态：待学习。

- FP16 / BF16 推理
- INT8 量化
- INT4 量化
- Weight-only Quantization
- 量化误差
- 推理引擎
- 模型服务
- API 推理接口
- 推理性能测试

## 十、阶段八：高级模型技术

状态：远期计划。

- Mixture of Experts
- 长上下文技术
- 分布式训练
- Data Parallelism
- Tensor Parallelism
- Pipeline Parallelism
- FSDP
- ZeRO
- 训练规模与 Scaling Laws

这些内容不属于当前阶段的必学要求。

## 十一、暂缓学习的方向

- LangChain
- RAG 应用开发
- Agent 应用开发
- 多 Agent 系统
- 大规模集群训练
- 自定义 CUDA Kernel

这些技术并非不重要，而是暂时不属于当前模型底层学习主线。

## 十二、数学学习路线

数学知识与模型技术同步学习：

- Tensor 与矩阵乘法：Attention
- 均值、方差、标准差：LayerNorm
- 数学期望、均方根：RMSNorm
- 三角函数、向量旋转：RoPE
- 内积、向量空间：Attention 和 RoPE
- 导数、链式法则：Backpropagation
- 概率、对数、信息熵：CrossEntropyLoss
- 梯度与优化：AdamW
- 概率分布：Sampling
- KL 散度与优化目标：模型后训练

不要求先完成全部数学课程再开始模型学习。

## 十三、当前优先路线

第三阶段（Session 03）已完成字符级与字节级 BPE 核心算法学习及 4096 词表实验。上文的阶段编号按知识主题划分。后续停止新增 BPE 优化版本，按以下顺序推进。

1. 用相同样本比较 4096、8192、16384 的压缩率与模型成本，选择正式词表。
2. 将手写 Tokenizer 接入正式预处理流程，统一文档边界和 EOS 处理。
3. 固定中文预训练集与验证集，检查跨集合的行号和内容重复，处理数据泄漏。
4. 使用选定词表生成中文 `train.bin` 和 `val.bin`，核对 ID 范围、数据类型和样本错位关系。
5. 复查并修复 `train.py` 训练 Dataset 误读固定验证 NPZ 的问题，验证训练与验证各自的数据来源。
6. 更新 GPT 配置和 Tokenizer 加载方式，统一预处理、训练及生成时的 ID 映射。
7. 从随机权重开始中文 Base Model 预训练。
8. 建立中文生成评估基线，固定提示词、采样参数与评估条件。
9. 学习 SFT、Chat Template 和 Loss Mask，建立中文对话模型及固定能力评估集。
10. 对话基线建立后，继续 RMSNorm、RoPE、Weight Tying、GQA、KV Cache 等架构与推理对照实验。

长期继续研究训练优化、模型压缩、低资源本地部署、前沿架构与底层算子。
