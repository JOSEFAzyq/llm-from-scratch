# 学习错题本

最后更新：2026-12-15

本文件记录学习过程中出现的真实错误和知识理解障碍。

记录错误的目的是帮助复习和改进教学，而不是对学习者能力进行评价。

## M001：LayerNorm 中减错变量

### 错误代码

    x_hat = (x - var) / torch.sqrt(var)

### 错误原因

将中心化操作中的均值 mean 错写为方差 var。

### 正确代码

    x_hat = (x - mean) / torch.sqrt(var + eps)

### 核心知识

中心化是减去均值，缩放是除以标准差。

方差和均值虽然都是从输入中计算得到的统计量，但作用不同。

### 特殊现象

测试数据：

    [2,4,6,8]

均值和方差恰好都是 5。

因此错误公式在这个样本中也可能得到正确结果。

### 经验总结

不能只依赖单个测试样本。

应使用不同分布的输入，并验证输出统计性质。

状态：已讲解错误及修正方法。

---

## M002：RMSNorm 忘记使用 epsilon

### 错误代码

    eps = 1e-5
    rms = mean_square.sqrt()
    x_hat = x / rms

### 错误原因

定义了 eps，但实际没有参与计算。

### 正确代码

    rms = (mean_square + eps).sqrt()

或者：

    x_hat = x * torch.rsqrt(mean_square + eps)

### 潜在后果

输入为全零向量时：

    RMS = 0
    0 / 0 = NaN

### 经验总结

归一化模块必须测试全零输入和接近零的输入。

状态：已讲解错误及修正方法。

---

## M003：混淆 square 和 sqrt

### 错误代码

    mean_square = x.sqrt().mean(
        dim=-1, keepdim=True
    )

### 正确代码

    mean_square = x.square().mean(
        dim=-1, keepdim=True
    )

### 错误原因

square 表示平方。

sqrt 表示平方根。

RMSNorm 需要先平方，再求均值，再计算平方根的倒数。

### 潜在后果

torch.randn 生成的输入通常包含负数。

负数在实数浮点计算中直接执行 sqrt 会产生 NaN。

NaN 在后续 mean 和乘法操作中传播，可能使整个 Token 的归一化失败。

### 调试方法

    torch.isnan(x).any()
    torch.isinf(x).any()
    torch.isfinite(x).all()

后续状态（2026-12-09）：本地实现已改为 `x.square().mean(...)`，学习者报告与 `nn.RMSNorm` 的前向一致性检查为 `True`。专门的边界条件测试待完成。

---

## M004：错误地给 RMSNorm 添加 Bias

### 错误代码

    self.weight = nn.Parameter(torch.ones(d_model))
    self.bias = nn.Parameter(torch.ones(d_model))

    output = x_hat * self.weight + self.bias

### 错误原因

将 LayerNorm 的可学习仿射变换混入标准 RMSNorm。

### 正确代码

    self.weight = nn.Parameter(torch.ones(d_model))

    output = x_hat * self.weight

### 参数量

当 d_model = 256：

    LayerNorm 参数量 = 512
    RMSNorm 参数量 = 256

另外，即使使用标准 LayerNorm，Bias 默认初始化也应该是 0，而不是 1。

后续状态（2026-12-09）：本地实现已移除 Bias，学习者报告实际参数量为 256。

---

## M005：无法理解数学期望 E

### 学习问题

在学习 RMS 与方差关系时，学习者询问：

- E 是什么？
- 为什么方差公式可以展开？
- 这个知识点是否重要？

### 解决方法

在当前等权特征向量场景中，先将数学期望理解为 mean。

    E[x] → x.mean()

区分：

    E[x²] → (x ** 2).mean()
    E[x]² → x.mean() ** 2

使用具体数字和代码建立数学符号的含义，再进入抽象公式。

状态：已经讲解，实际掌握程度继续通过后续学习观察。

---

## M006：方差公式展开的理解障碍

### 原始公式

    Var(x) = E[(x - μ)²]

### 需要补充的数学知识

完全平方公式：

    (a - b)² = a² - 2ab + b²

求均值的线性性质。

常数可以提取到当前求均值操作之外。

### 最终结果

    Var(x) = E[x²] - μ²

进一步得到：

    RMS² = Var(x) + μ²

### 教学经验

后续数学推导不能直接跳过中间步骤。

尤其是 RoPE 章节，应先解释坐标、三角函数、向量旋转和旋转矩阵。

状态：已经进行逐步讲解。

---

## M007：Dataset 随机采样边界

### 原代码

    start = np.random.randint(
        0,
        len(self.data) - self.block_size - 1
    )

### 问题

np.random.randint 的上界不包含在采样范围内。

因此少采样了最后一个合法起始位置。

### 建议修改

    start = np.random.randint(
        0,
        len(self.data) - self.block_size
    )

状态：已建议修改，实际远程代码状态待确认。

后续状态（2026-12-09）：本地 `src/dataset.py` 已使用 `len(self.data) - self.block_size` 作为上界。

---

## M008：验证集固定范围的误区

### 原代码

    val_batches = list(val_loader)

### 问题

可以固定同一次训练进程中的验证 Batch。

但是 Dataset 随机采样时，重新运行程序可能得到不同验证样本。

### 影响

不同模型的 Validation Loss 可能受到验证样本差异影响。

### 解决方案

选择一种方法：

1. 使用持久化的固定验证样本。
2. 使用独立的验证 RNG 和固定 Seed，并保持采样配置一致。

最初检查时，仓库已有固定验证集脚本和配置，训练入口的接入情况当时待确认。

后续状态（2026-12-09，本地静态核查）：问题仍存在。`train.py` 将 `config.VAL_FIX_DATA_PATH` 传给训练 `GPTDataset`，该路径指向 `fixed_val_2048.npz`。`prepare_fixed_val.py` 将 `X` 和 `Y` 保存为压缩 NPZ，而 `GPTDataset` 使用 `np.memmap(..., dtype=np.uint16)` 读取原始 Token 流，无法按 NPZ 结构读取样本。训练配置另有 `TRAIN_DATA_PATH` 指向 `train.bin`。实际验证 Dataset 仍从 `VAL_DATA_PATH` 指向的 `val.bin` 随机采样，仅在单次运行内由 `val_batches` 固定。`evaluate_compare.py` 独立使用 `np.load` 读取 NPZ。

---

## M009：Epoch 的含义

### 当前实现

Dataset 的 __getitem__ 忽略 index，直接随机采样 Token 窗口。

因此即使 DataLoader 使用 shuffle=False，训练数据仍然具有随机性。

### 知识点

当前 STEPS_PER_EPOCH 是人工定义的训练统计周期，不保证遍历全部训练数据。

### 建议

主要关注：

    Global Step
    Tokens Seen
    Tokens/s

此项属于概念澄清，不属于必须修改的代码 Bug。

---

## M010：BPE Pair 拼接丢失 Token 边界

原练习把相邻 Token 拼接为字符串后用作 `Counter` 的键。`("人工", "智能")` 和 `("人工智", "能")` 都会变成 `"人工智能"`，导致不同 Pair 的频次相加。

已讲解直接用 tuple 作键。`test/bpe.py` 已按 tuple 计数，早期练习的独立计数输出未归档。此条归档时 `merge_pair` 尚待实现，后续实现与纠错见 M011。

---

## M011：merge_pair 遗漏未参与合并的尾 Token

首次实现使用 `while i < len(tokens)-1`。当最后一个 Token 未参与合并时，指针到达该位置就退出循环，尾 Token 因此丢失。单 Token 输入也会直接跳过循环。

已修正为 `while i < len(tokens)`。在尝试匹配相邻 Pair 时，先判断 `i < len(tokens)-1`，再借助 `and` 短路求值保护 `tokens[i+1]`。当右侧没有相邻 Token 时，保留当前 Token。

状态：学习者已修正，ChatGPT 静态 Code Review 已通过。源码已有边界用例断言，测试状态以实际运行结果为准。

---

## M012～M019：第三阶段 BPE 概念纠正

以下误区已讲解并纠正。示例用于说明原理。

| 编号 | 原先的理解 | 修正后的理解 |
|---|---|---|
| M012 | 每轮合并都让序列减半 | 每个实际发生的非重叠合并只减少一个位置。五个 Token 中仅合并一对时还剩四个。 |
| M013 | 贪心 BPE 总能得到最短序列 | 局部优先级可能阻碍后续合并。若规则依次为 bc、ab、cd，输入 abcd 会先变成 a、bc、d，而词表也允许 ab、cd 两段。 |
| M014 | 一个 Token 恒等于一个字符或一个字节 | 字节级 Token 能包含一个或多个字节，边界也可能落在 UTF-8 字符内部。 |
| M015 | Byte-level BPE 保证词表更小 | 256 个基础字节提供覆盖能力，最终规模还取决于目标大小、学到的合并和特殊 Token。 |
| M016 | 堆数组已全局排好序 | 小顶堆只保证父节点不大于子节点，兄弟之间没有固定次序。 |
| M017 | Heapify 就是 Heap Sort | Heapify 建立堆性质，堆排序还需反复取出堆顶并恢复堆性质。 |
| M018 | 压入新频率就能直接使用堆顶 | 某 Pair 频率从 10 降至 3 时，旧项 −10 可能先于有效的 −8 弹出。必须核对当前频率并丢弃过期项。 |
| M019 | Vocab 和 Merge Rules 可以混用 | V2 起，Vocab 用 ID 查 bytes，Merge Rules 用两个相邻 ID 查新 ID。解码依赖前者，编码选规则依赖后者。 |

---

## 后续错题记录模板

### 编号与标题

- 所属章节：
- 错误代码：
- 错误原因：
- 正确原理：
- 修正方法：
- 验证结果：
- 是否需要复习：
- 当前状态：
