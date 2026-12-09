# 模型实验历史

最后更新：2026-12-08

## 一、实验目标

通过小规模语言模型训练，研究不同模型架构和训练技术对以下指标的影响：

- 语言建模能力
- 验证损失
- 文本生成质量
- 训练吞吐量
- GPU 显存占用
- 参数规模
- 数值稳定性

## 二、模型版本记录

| 版本 | 核心变化 | 状态 |
|---|---|---|
| v1 | 历史基础模型，具体配置待补充 | 历史记录 |
| v2 | 具体配置待补充 | 历史记录 |
| v3 | 具体配置待补充 | 历史记录 |
| model_v4_bf16 | 当前配置使用 SwiGLU 和 BF16 | 已实现，实验结果待归档 |
| model_v5_rmsnorm | 引入 RMSNorm | 计划中 |
| model_v6_rope | 引入 RoPE | 计划中 |
| model_v7_gqa | 引入 GQA | 计划中 |

未来版本名称仅为暂定计划，并非已经创建的 Git Tag 或已训练完成的模型。

## 三、当前基线：model_v4_bf16

### 模型配置

| 参数 | 数值 |
|---|---|
| Architecture | Decoder-only GPT |
| Block Size | 128 |
| D Model | 256 |
| Hidden Dim | 682 |
| Num Heads | 4 |
| Head Dim | 64 |
| Num Layers | 4 |
| FFN | SwiGLU |
| Normalization | LayerNorm |
| Norm Placement | Pre-Norm |
| Position Encoding | Learned Absolute |
| Weight Tying | 未使用 |
| Vocab Size | 待记录实际 Tokenizer 大小 |

### 训练配置

| 参数 | 数值 |
|---|---|
| Batch Size | 16 |
| Learning Rate | 3e-4 |
| Optimizer | AdamW |
| Total Steps | 40001 |
| Steps Per Epoch | 200 |
| Validation Steps | 10 |
| Precision | 硬件支持时使用 BF16 Autocast |
| Gradient Accumulation | 未实现 |
| LR Scheduler | 未实现 |
| Gradient Clipping | 未实现 |

### 理论训练规模

每个 Step 处理：

    16 × 128 = 2048 tokens

每个完整训练周期处理：

    200 × 2048 = 409600 tokens

配置对应的总训练 Token 数：

    40001 × 2048 = 81922048 tokens

验证集每次评估处理：

    10 × 16 × 128 = 20480 tokens

以上为配置计算值，不代表已经实际完成的训练量，也不代表不重复的语料 Token 数。

### 实际实验结果

| 指标 | 数值 |
|---|---|
| GPU 型号 | 待补充 |
| Actual Global Step | 待补充 |
| Total Parameters | 待补充 |
| Train Loss | 待补充 |
| Validation Loss | 待补充 |
| Perplexity | 待补充 |
| Tokens/s | 待补充 |
| Avg Step Time | 待补充 |
| Peak Allocated VRAM | 待补充 |
| Training Time | 待补充 |
| Generation Quality | 待补充 |

## 四、ReLU 与 SwiGLU 参数量对照

假设：

    d_model = 256
    ReLU hidden_dim = 1024
    SwiGLU hidden_dim = 682

不含 Bias：

    ReLU FFN:
    2 × 256 × 1024 = 524288

    SwiGLU FFN:
    3 × 256 × 682 = 523776

包含当前 Linear 默认 Bias：

    ReLU FFN:
    524288 + 1024 + 256 = 525568

    SwiGLU FFN:
    523776 + 682 + 682 + 256 = 525396

单层 FFN 参数量相差 172。

这属于近似等参数量的实验设计，但不代表计算速度和显存一定相同。

历史 ReLU 模型是否实际使用上述配置，仍需根据 Checkpoint 或 Git 历史确认。

## 五、下一实验：model_v5_rmsnorm

状态：尚未完成模型集成和训练。

实验目的：

研究 RMSNorm 替换 LayerNorm 后对当前小型 GPT 的影响。

计划变更：

    NORM_TYPE = "rmsnorm"

保持不变：

- SwiGLU
- Learned Absolute Position Embedding
- MHA
- 模型主要维度
- Batch Size
- 学习率
- 优化器
- 训练 Token 数
- 混合精度策略

### 理论参数量变化

当前模型包含：

    4 × 2 + 1 = 9 个 Norm 模块

LayerNorm 参数量：

    9 × 256 × 2 = 4608

RMSNorm 参数量：

    9 × 256 = 2304

减少：

    4608 - 2304 = 2304 个参数

注意：该变化仅针对归一化模块，不能认为整个 GPT 参数量减少 50%。

### 对照实验注意事项

- v4 和 v5 应使用相同验证样本。
- 尽量固定训练数据采样和随机种子。
- 应从相同训练条件出发进行对照。
- 如果 v5 直接继承 v4 权重，则属于架构转换或继续训练实验，不能直接视为从零训练的公平对照。
- 性能比较应使用相同硬件、精度和统计方法。
- 手写 RMSNorm 不一定比 PyTorch 优化后的 LayerNorm 更快，实际速度需要测量。

### 实验结果对照表

| 指标 | v4 LayerNorm | v5 RMSNorm |
|---|---|---|
| Global Step | 待补充 | 待训练 |
| Parameters | 待补充 | 待验证 |
| Train Loss | 待补充 | 待训练 |
| Val Loss | 待补充 | 待训练 |
| Perplexity | 待补充 | 待训练 |
| Tokens/s | 待补充 | 待训练 |
| Peak VRAM | 待补充 | 待训练 |
| Generation Quality | 待补充 | 待评估 |

当前结论：尚无充分实验数据判断 RMSNorm 在本项目中的实际效果。

## 六、实验评估方案

### 定量指标

- Train Loss
- Validation Loss
- Perplexity
- Parameter Count
- Tokens/s
- Avg Step Time
- Peak GPU Memory

### 定性指标

- 语言流畅性
- 故事连贯性
- 上下文一致性
- 重复问题
- 事实复现
- EOS 停止行为

使用固定 Prompt 和相同生成参数进行比较。

当前生成评估脚本曾采用：

    max_new_tokens = 200
    temperature = 0.7
    base_seed = 42

不同 Prompt 使用 base_seed + index。

由于当前上下文长度为 128 Token，超过窗口后最初的 Prompt 会逐渐被截断，因此长文本评估需要考虑上下文限制。

## 七、已知实验限制

当前训练代码使用随机窗口采样。

STEPS_PER_EPOCH 表示人工定义的统计、验证及保存周期，不等同于完整遍历整个训练数据集。

val_batches = list(val_loader) 可以固定单次运行期间的验证样本，但在随机 Dataset 下不能自动保证跨运行一致。

仓库已经存在 prepare_fixed_val.py 和 fixed_val_2048.npz 相关配置。是否已经完成持久化验证集接入，需要进一步检查实际代码。

当前 Checkpoint 保存了模型和优化器状态，但未确认保存随机数生成器状态，因此无法保证严格的逐步可复现式断点续训。

## 八、新实验记录模板

新增实验时记录：

- 实验名称：
- Git Commit / Tag：
- 实验日期：
- 实验目的：
- 修改的核心变量：
- 模型配置：
- 数据集及 Tokenizer：
- 随机种子：
- GPU 和软件环境：
- 训练步数：
- 实际训练 Token 数：
- Train Loss：
- Validation Loss：
- Perplexity：
- Tokens/s：
- Peak VRAM：
- 固定 Prompt 生成结果：
- 实验限制：
- 实验结论：
- 下一步计划：
