# LLM From Scratch 学习路线

## 一、长期目标

从零实现 GPT，通过小规模语言模型实验，深入理解现代 LLM 的数学原理、模型架构、训练机制、推理优化和后训练技术。

最终希望具备以下能力：

- 独立实现 Transformer 和 GPT。
- 理解现代 LLM 的核心组件。
- 阅读 LLaMA、Qwen 等主流语言模型的核心源码。
- 独立构建预训练及评估流程。
- 分析模型训练中的数值问题。
- 分析显存、计算量及推理性能。
- 理解模型微调和后训练的基本原理。

## 二、学习原则

理解原理 → 手写实现 → 单元测试 → 模型集成 → 对照实验 → 分析结果

优先学习底层原理，不以调用现成框架完成任务作为主要学习目标。

使用现有 TinyStories 相关语料和小型 GPT 作为实验平台，不盲目扩大模型参数量。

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

阶段目标：训练出能够进行故事续写的小型语言模型，并理解完整训练闭环。

## 五、阶段三：现代 LLM 架构

状态：当前学习阶段。

### 3.1 SwiGLU

状态：已实现。

- ReLU、SiLU、GLU 的区别
- 门控机制
- SwiGLU 数学公式
- FFN 参数量对比
- 手写实现

### 3.2 RMSNorm

状态：正在进行。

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

RMSNorm → RoPE → MQA/GQA → Weight Tying

训练工程和推理知识可以根据实验需求穿插学习。

完成 RMSNorm 之前，不提前展开大量后续章节。

本路线允许根据实际学习进度调整，但调整时应记录原因。
