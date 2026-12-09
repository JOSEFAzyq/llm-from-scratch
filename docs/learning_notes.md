# LLM 核心知识笔记

最后更新：2026-12-09

## 01. Tensor Shape 约定

    B = Batch Size
    T = Sequence Length
    D = Model Dimension
    H = Number of Attention Heads
    HD = Head Dimension
    V = Vocabulary Size

当前模型：

    B = 16
    T = 128
    D = 256
    H = 4
    HD = D // H = 64

主要 Tensor：

    Token IDs: [B, T]
    Embedding: [B, T, D]
    Q/K/V:     [B, H, T, HD]
    Scores:    [B, H, T, T]
    Logits:    [B, T, V]

## 02. Self-Attention

Attention 的核心作用是根据 Query 与 Key 的匹配程度，对 Value 进行加权聚合。

公式：

    Attention(Q, K, V) =
        Softmax(QK^T / sqrt(head_dim)) @ V

计算过程：

1. 输入 X 通过三个 Linear 得到 Q、K、V。
2. 将 Q、K、V 拆分成多个 Head。
3. Q 与 K 的转置进行矩阵乘法。
4. 除以 sqrt(head_dim)。
5. 应用 Causal Mask。
6. 沿 Key 序列维度执行 Softmax。
7. 使用注意力权重对 V 加权求和。
8. 合并多头。
9. 通过输出投影。

Shape 变化：

    [B,T,D]
        ↓
    [B,H,T,HD]
        ↓
    Scores: [B,H,T,T]
        ↓
    Weighted Values: [B,H,T,HD]
        ↓
    [B,T,D]

Causal Mask 使用上三角掩码屏蔽未来 Token，保证自回归语言建模不会看到未来信息。

## 03. Pre-Norm TransformerBlock

当前实现：

    x = x + self.attention(self.ln_1(x))
    x = x + self.ff(self.ln_2(x))

归一化发生在 Attention 和 FFN 之前，因此属于 Pre-Norm。

Residual Connection 为特征传递和梯度传播提供直接路径。

Transformer 多层堆叠后，使用 Final LayerNorm。

## 04. Next Token Prediction

从数据中读取 block_size + 1 个连续 Token：

    chunk = data[start:start + block_size + 1]

构建训练样本：

    x = chunk[:-1]
    y = chunk[1:]

示例：

    原始数据: [A, B, C, D, E]
    输入 X:   [A, B, C, D]
    标签 Y:   [B, C, D, E]

模型同时预测各个位置的下一个 Token。

训练期间使用 Causal Mask 防止未来信息泄漏。

## 05. CrossEntropyLoss

模型输出：

    logits: [B,T,V]
    target: [B,T]

计算 Loss：

    loss = loss_fn(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

Shape：

    logits: [B*T,V]
    target: [B*T]

CrossEntropyLoss 接收原始 Logits，不需要提前执行 Softmax。

对于标准平均 Token 交叉熵：

    perplexity = exp(val_loss)

Perplexity 与 Loss 本质上反映同一个语言建模指标。

## 06. SwiGLU

传统 FFN：

    output = W_down(ReLU(W_up(x)))

SwiGLU：

    gate = SiLU(W_gate(x))
    up = W_up(x)
    output = W_down(gate * up)

SiLU：

    SiLU(x) = x * sigmoid(x)

SwiGLU 使用两个输入投影和一个输出投影。

两个分支通过逐元素乘法结合，使模型能够学习与输入相关的特征调节方式。

传统 FFN 有两个主要权重矩阵，SwiGLU 有三个。

为了近似保持参数量一致：

    SwiGLU Hidden Dim ≈ ReLU Hidden Dim × 2/3

当前示例：

    ReLU: 1024
    SwiGLU: 682

## 07. LayerNorm

LayerNorm 对每个 Token 的最后一个特征维度进行独立归一化。

输入：

    x: [B,T,D]

计算均值：

    mean = x.mean(dim=-1, keepdim=True)

计算总体方差：

    var = ((x - mean) ** 2).mean(
        dim=-1, keepdim=True
    )

归一化：

    x_hat = (x - mean) / torch.sqrt(var + eps)

可学习变换：

    output = x_hat * weight + bias

参数：

    weight: [D]，初始化为 1
    bias:   [D]，初始化为 0

中心化：

    x - mean

使输出的均值变为 0。

缩放：

    (x - mean) / sqrt(var + eps)

使方差接近 1。

这些性质针对可学习变换之前的归一化结果，并且会受到 epsilon 影响。

完整 LayerNorm 输出不保证始终具有零均值和单位方差。

## 08. 数学期望 E

E 是 Expectation，即数学期望。

数学期望一般表示按照概率进行加权平均。

在当前等权特征向量场景中，可以将 E 理解为 mean。

示例：

    x = [1,2,3,4]

    E[x] = 2.5

对应代码：

    x.mean()

必须区分：

    E[x²] → (x ** 2).mean()
    E[x]² → x.mean() ** 2

前者是平方的均值，后者是均值的平方。

两者通常不相等。

## 09. 方差公式展开

方差定义：

    Var(x) = E[(x - μ)²]

其中 μ 为均值。

完全平方展开：

    (x - μ)² = x² - 2xμ + μ²

代入：

    Var(x) = E[x² - 2xμ + μ²]

利用求均值的线性性质：

    Var(x) = E[x²] - 2μE[x] + μ²

由于：

    E[x] = μ

所以：

    Var(x) = E[x²] - μ²

注意：该公式在数学上成立，但浮点数实现中可能产生消减误差，因此不应随意替换稳定的方差计算方式。

## 10. RMS 与方差

RMS = Root Mean Square，即均方根。

计算过程：

    Square → Mean → Root

公式：

    RMS(x) = sqrt(E[x²])

由方差展开可得：

    RMS(x)² = Var(x) + Mean(x)²

示例：

    x = [1,2,3,4]

    Mean = 2.5
    Mean² = 6.25
    Var = 1.25
    RMS² = 7.5

    7.5 = 1.25 + 6.25

直观理解：

- 方差衡量特征偏离自身均值的程度。
- RMS 衡量特征相对于零点的整体尺度。

当输入均值为 0 时：

    RMS = Standard Deviation

## 11. RMSNorm

RMSNorm 使用均方根控制输入尺度，不执行减去均值的中心化操作。

核心实现：

    mean_square = x.square().mean(
        dim=-1, keepdim=True
    )

    x_hat = x * torch.rsqrt(mean_square + eps)

    output = x_hat * weight

标准 RMSNorm 没有 Bias。

参数：

    weight: [D]，初始化为 1

数学性质：

- 不具有 LayerNorm 的整体平移不变性。
- 忽略 epsilon 时，具有正比例缩放不变性。
- 可学习 Weight 变换之前的输出 RMS 接近 1。
- 不强制输出均值为 0。

RMSNorm 可以在许多 Transformer 架构中有效控制激活尺度，但不意味着在所有模型上一定优于 LayerNorm。

## 12. square、sqrt 与 rsqrt

    square(x) = x²
    sqrt(x) = sqrt(x)
    rsqrt(x) = 1 / sqrt(x)

数学等价关系：

    x / sqrt(a) = x * rsqrt(a)

使用 rsqrt 可以直接计算平方根的倒数。

实际计算速度需要结合硬件、算子实现以及算子融合情况判断。

## 13. epsilon

epsilon 是加入归一化分母计算的小正数。

例如：

    eps = 1e-5

作用：

- 防止零分母。
- 改善接近零时的数值稳定性。

RMSNorm：

    x * rsqrt(mean_square + eps)

LayerNorm：

    (x - mean) / sqrt(var + eps)

## 14. BF16 混合精度

FP32：

    符号位：1
    指数位：8
    尾数位：23

BF16：

    符号位：1
    指数位：8
    尾数位：7

BF16 具有接近 FP32 的数值范围，但有效精度更低。

当前项目使用：

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16
    ):
        logits = model(x)
        loss = loss_fn(...)

Autocast 根据算子选择计算精度，不代表所有模型参数、梯度和激活都变成 BF16。

BF16 混合精度训练通常不需要 GradScaler。

## 15. RMSNorm 与计算精度

对于当前手写 RMSNorm 的推荐方案：

    input_dtype = x.dtype
    x = x.float()

    mean_square = x.square().mean(
        dim=-1, keepdim=True
    )

    x = x * torch.rsqrt(mean_square + eps)
    output = x * weight

    return output.to(input_dtype)

使用 FP32 进行平方和均值计算，有助于减少归一化过程中的低精度误差。

当前 Autocast 模式下，RMSNorm 接收到的输入可能本身就是 FP32。

此实现针对当前 FP32/BF16 训练场景，不是所有 dtype 和所有官方 RMSNorm 实现的严格复刻。

## 16. 自回归生成

每次生成：

1. 获取当前上下文。
2. 执行模型前向传播。
3. 取最后一个位置的 Logits。
4. 除以 Temperature。
5. 执行 Softmax。
6. 根据概率分布采样 Token。
7. 将新 Token 追加到输出序列。
8. 检查 EOS。
9. 继续下一轮生成。

当前实现每一步重新计算整个有效上下文，尚未实现 KV Cache。

## 17. 训练吞吐量

每个训练 Step 处理的 Token 数：

    tokens_per_step = batch_size * block_size

训练吞吐量：

    tokens_per_sec = tokens_processed / elapsed

当前配置：

    16 * 128 = 2048 tokens/step

GPU 计算具有异步特性，因此计时前后使用：

    torch.cuda.synchronize()

GPU 显存指标：

    torch.cuda.max_memory_allocated()

表示 PyTorch Tensor 已分配显存的峰值，不等同于整个 GPU 的总显存占用。

频繁调用 loss.item() 可能导致 CPU/GPU 同步，后续性能优化阶段再深入研究。

## 18. Parquet、UTF-8 与 Tokenizer

已讲解 Parquet 的二进制列式存储。文件按行切分为 Row Group，每个 Row Group 中每列的数据形成一个 Column Chunk，Column Chunk 再分成 Page。Schema 描述字段及类型，Metadata 记录行数、Row Group 等信息，可用于查看文件结构和统计记录数。

UTF-8 将 Unicode 字符编码成字节。`len(text)` 统计 Python 字符串的 Unicode 码点数，UTF-8 字节数可用 `len(text.encode("utf-8"))` 计算。Tokenizer 按词表和切分规则把文本转成模型使用的 Token ID，Token 数取决于 Tokenizer。语料的文档占比也无法直接推算 Token 占比。

## 19. 字符级 BPE 与词表成本

已讲解从字符级 Token 开始，统计相邻 Token Pair 的频率，将高频 Pair 合并为新 Token，再基于新序列重复统计与合并。`zip(tokens, tokens[1:])` 生成相邻的二元组，`Counter` 以 tuple 保存 Token 边界。拼接字符串会让 `("人工", "智能")` 和 `("人工智", "能")` 得到同一个键。

较大的词表可能缩短同一段文本的 Token 序列，同时增大词表相关权重和输出 Logits。在当前独立权重的 GPT 中，词表大小为 `V`、特征维度为 `D` 时，Embedding 有 `V × D` 个参数，带 Bias 的 LM Head 有 `D × V + V` 个参数。比较不同词表时应在同一批文本上统计实际编码长度，并记录相应的模型成本。

本地练习已改用 tuple 计数，计数输出待确认。

## 20. merge_pair 的循环边界与短路求值

学习者已手写从左到右的非重叠合并。首次实现用 `while i < len(tokens)-1` 控制循环，最后一个 Token 若未被前一轮合并，循环会在处理它之前退出。

修正后，`while i < len(tokens)` 保证仍会处理最后一个 Token。匹配条件先检查 `i < len(tokens)-1`，再通过 `and` 比较 `(tokens[i], tokens[i+1])` 和目标 Pair。左侧为假时，Python 跳过右侧求值，因此末尾位置不会读取越界。匹配时合并并前进两位，其余情况保留当前 Token 并前进一位。

例如目标 Pair 为 `("a", "a")` 时，输入 `["a", "a", "a"]` 的预期结果是 `["aa", "a"]`。修正后的实现已通过 ChatGPT 静态 Code Review，单元测试状态以实际运行结果为准。
