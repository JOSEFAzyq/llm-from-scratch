# 模型实验历史

最后更新：2026-12-15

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

## 三、TinyStories 历史基线：model_v4_bf16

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

## 五、暂缓的对照实验：model_v5_rmsnorm

状态：尚未完成模型集成和训练，优先建立中文对话基线。下列配置和参数量计算保留为当时的对照设计。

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

2026-12-09 本地源码复核：`train.py` 的训练 Dataset 仍误用 `VAL_FIX_DATA_PATH`，将 `fixed_val_2048.npz` 交给按原始 `uint16` 读取的 `GPTDataset`。训练入口的验证仍从 `VAL_DATA_PATH` 随机采样并在单次运行内固定。独立的 `evaluate_compare.py` 使用 `np.load` 加载持久化验证数据。

当前 `train_fn.py` 的 Checkpoint 保存了模型和优化器状态，未保存随机数生成器状态，因此无法保证逐步复现断点续训。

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

## 九、2026-12-09 独立 RMSNorm 练习验证

本地 `help/rms_norm.py` 已改为先平方再求均值，并移除 Bias。学习者报告的前向运行记录如下。

| 检查项 | 结果 |
|---|---|
| 输出 Shape | `torch.Size([16, 128, 256])` |
| 参数量 | 256 |
| 与 `nn.RMSNorm` 一致性 | `True`（两者 `eps=1e-5`，`torch.allclose` 使用 `atol=1e-6`） |

边界条件和梯度测试待完成，GPT 集成与对照训练暂缓。暂无 v5 训练结果。

## 十、2026-12-09 Chinese Cosmopedia 语料检查

已通过 HF-Mirror 下载 `opencsg/chinese-cosmopedia` 的前五个分片，目录为 `data/raw/chinese-cosmopedia/data/`。行数和抽样统计来自学习者的运行记录。

| 分片 | 样本数 |
|---|---:|
| `00000.parquet` | 269551 |
| `00001.parquet` | 269310 |
| `00002.parquet` | 269311 |
| `00003.parquet` | 269737 |
| `00004.parquet` | 269464 |
| 合计 | 1347373 |

总文件大小为 5.65 GiB。字段为 `text`（String）、`score`（Double）、`source`（String）和 `data_format`（String）。

### 初步抽样统计

`scripts/analyze_corpus.py` 每个文件顺序读取前 2000 条，共 10000 条。文本长度按 `len(text)` 计算。

| 指标 | 结果 |
|---|---|
| 文本长度 P25/P50/P75/P90/P99 | [1361, 2244, 4734, 7005.1, 10400.02] |
| Score Min | 0.75 |
| Score Max | 0.9462890625 |
| Score Mean | 0.838880810546875 |
| Score P25/P50/P75/P90/P99 | [0.81738281, 0.84375, 0.86376953, 0.87841797, 0.90185547] |

| Source | 条数 | Data Format | 条数 |
|---|---:|---|---:|
| baike | 6983 | middle school textbook | 2997 |
| knowledge qa | 1504 | normal story | 2192 |
| blog | 1398 | college textbook | 1974 |
| wiki | 115 | wikihow | 1764 |
| | | preschool story | 1073 |

本次是非随机初步抽样，完整语料分布仍待评估。文档占比与 Token 占比需分别测量。Score 的精确定义待确认，当前暂缓按评分做激进过滤。

中文对话 SFT 候选为 `opencsg/smoltalk-chinese`，尚未正式确定或下载。数据许可证及部署条件待核实。

## 十一、第三阶段手写中文 Byte-level BPE 实验

2026-12-15 归档。数据来源为 Chinese Cosmopedia 的五个分片。以下记录依据 [corpus_split.json](../artifacts/tokenizers/custom_4096/corpus_split.json)、[evaluation.json](../artifacts/tokenizers/custom_4096/evaluation.json) 和 [tokenizer.json](../artifacts/tokenizers/custom_4096/tokenizer.json)。

### 抽样与实现

`test/train_custom_tokenizer.py` 按排序后的文件顺序建立全局行号，用种子 42 无放回抽样，前 2000 个入训练集，后 200 个入验证集。已核对两组 ID 分别有 2000 和 200 个唯一值，交集为 0。内容级去重尚未验证。此划分用于 Tokenizer 实验，与前述每分片取前 2000 条的初步统计分开记录。中文 Base Model 的正式数据划分仍待建立。

当前入口调用 Final 版本，最低频率为 2，`debug=False`。训练计时覆盖 `tokenizer.train`。脚本保存并重新加载 Tokenizer 后评估，验证计时包含编码、解码、还原检查与统计。

| 指标 | 已归档结果 |
|---|---:|
| 目标 / 实际词表大小 | 4096 / 4096 |
| 基础字节 / 合并规则 / 特殊 Token | 256 / 3833 / 7 |
| 训练耗时 | 144.7123 秒 |
| 验证字符数 / UTF-8 字节数 / Token 数 | 593345 / 1615753 / 433343 |
| CPT（字符数 / Token 数） | 1.369227 |
| BPT（字节数 / Token 数） | 3.728578 |
| 字节级序列长度缩减 | 73.1801% |
| 编解码评估耗时 | 4.6729 秒 |
| 编解码吞吐量 | 92736 Token/s |
| 200 篇验证文档 Round-trip | 通过 |

### 证据范围与后续对照

当前工作区的训练脚本含重载一致性、特殊 Token 和字节覆盖断言。`test/benchmark_bpe.py` 设计了 3000 篇合成文本、目标词表 1024 的 V2/V3 耗时及一致性对照。这些检查未见独立运行记录，尚无可归档的加速比或峰值内存数据。

8192、16384 两档待实验。复用相同源文件与行号，固定预切分、最低频率和特殊标记，逐档核对实际词表、压缩指标、Round-trip、耗时与吞吐量，再结合 Embedding、LM Head 及序列长度成本选择正式词表。
