# 学习进度

最后更新：2026-12-08

## 一、当前学习阶段

阶段：现代 LLM 架构进阶

当前模型：model_v4_bf16

当前知识点：RMSNorm

下一目标：model_v5_rmsnorm

学习主线：

基础 GPT → SwiGLU → RMSNorm → RoPE → MQA/GQA → 现代 LLM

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

## 三、当前章节：RMSNorm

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

### 尚未完成

- [ ] 修正 RMSNorm 中 square 与 sqrt 混淆的问题
- [ ] 删除 RMSNorm 中不应存在的 Bias
- [ ] 确认修正后的代码已经提交 GitHub
- [ ] 与 nn.RMSNorm 进行一致性验证
- [ ] 验证输出 Shape
- [ ] 验证参数数量为 256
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

注意：ChatGPT 已经给出错误原因和修正方案，但学习者尚未提供修正后的实际测试结果。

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
- [ ] 跨实验固定验证集
- [ ] 独立训练与验证随机数生成器
- [ ] 统一实验随机种子
- [ ] 可配置的 BF16 开关
- [ ] 保存随机数生成器状态
- [ ] Gradient Clipping
- [ ] Learning Rate Warmup
- [ ] Cosine Learning Rate Scheduler
- [ ] Gradient Accumulation
- [ ] AdamW 参数分组
- [ ] 持久化训练指标
- [ ] 更严谨的单变量对照实验

以上属于后续完善事项，不要求在当前章节全部实现。

## 六、下一课执行顺序

1. 读取最新 GitHub 源代码。
2. 检查 RMSNorm 是否已经修正。
3. 完成 RMSNorm 单元测试。
4. 理解如何通过配置切换 LayerNorm 和 RMSNorm。
5. 由学习者自行实现模型集成。
6. ChatGPT 进行代码 Review。
7. 建立 model_v5_rmsnorm 实验。
8. 在相同验证集上比较模型。
9. 记录实际 Loss、Tokens/s、显存和生成结果。
10. 进入 RoPE 章节。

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
