# LLM From Scratch — 学习档案

## 一、项目简介

项目名称：鸡哥 LLM From Scratch 之旅

GitHub 仓库：
https://github.com/JOSEFAzyq/llm-from-scratch

在消费级 GPU 的资源约束下，从零实现、训练并部署中文小型对话语言模型，深入研究现代 LLM 架构在模型能力、训练成本和推理效率之间的取舍。

研究重点包括现代 LLM 架构与数学原理、从随机权重开始的完整预训练与后训练、参数量与计算复杂度、显存与推理性能、小模型架构对照实验、低资源本地部署，以及后续对前沿模型架构与底层算子的研究。

本地环境为 NVIDIA RTX 4060 8GB、32GB 系统内存、Windows 和 PyTorch。项目主线转向中文对话，TinyStories 和儿童故事生成相关记录归入历史实验平台。

## 二、学习档案索引

| 文件 | 用途 |
|---|---|
| learning_progress.md | 当前学习进度和下一阶段任务 |
| learning_roadmap.md | 完整的长期学习路线 |
| teaching_rules.md | 教学规则、学习偏好和数学讲解要求 |
| experiment_history.md | 模型版本、配置和实验结果 |
| learning_notes.md | 已学知识的核心原理 |
| mistakes.md | 历史错误、知识误区及解决方法 |
| session_history.md | 学习会话记录和上下文交接 |

## 三、新会话恢复流程

ChatGPT 在开启新的学习会话后，应当：

1. 读取本文件。
2. 读取 teaching_rules.md。
3. 读取 learning_progress.md。
4. 读取 session_history.md 中最新的交接记录。
5. 根据当前课程读取 learning_notes.md、mistakes.md 和 experiment_history.md。
6. 读取 GitHub 仓库中与当前课程相关的最新源代码。
7. 检查文档记录与实际代码是否一致。
8. 从当前学习断点继续，不重复讲解已完成的基础课程。

## 四、项目分工

学习者负责：

- 理解数学和模型原理。
- 手写模型代码。
- 运行单元测试。
- 使用本地 GPU 训练模型。
- 提供真实实验结果。
- 提交最新代码。

ChatGPT 负责：

- 设计学习路线。
- 讲解数学和技术原理。
- 进行代码 Review。
- 分析训练及评估结果。
- 整理学习笔记和历史错误。
- 整理课程内容及会话交接信息。

Codex 可协助维护 `docs/` 学习档案及非核心工程任务。核心实现和模型实验由学习者负责。

未经学习者明确要求，ChatGPT 不应修改模型源代码或直接替代学习者完成核心练习。

如果没有仓库写入权限，由 ChatGPT 提供文档内容，学习者负责提交。

## 五、当前学习状态

- 历史 TinyStories 基线配置为 `model_v4_bf16`，中文 Base Model 和对话基线待建立。
- 2026-12-15 已结束第三阶段 Tokenizer 核心算法学习。手写 Byte-level BPE 已完成 4096 词表中文实验，验证集 Round-trip 通过。下一步在相同划分上比较 4096、8192、16384 的压缩率与模型成本，选定正式词表。
- 独立 RMSNorm 的基础前向验证已记录，边界和梯度测试待完成，GPT 集成和对照训练暂缓。
- Chinese Cosmopedia 已下载五个分片。数据与初步抽样结果见[实验历史](experiment_history.md)。

详细状态以 learning_progress.md 和实际仓库代码为准。

## 六、文档维护原则

- 实现状态以检查到的源码为准，注明本地工作区或 GitHub 提交版本。
- 分别记录已讲解、已实现、静态验证、运行验证和待完成事项。最新交接见[Session 03](session_history.md#session-03)。
- 不编造训练数据、实验结果或历史版本。
- 完成重要知识点、实验或课程阶段后更新相关文档。
- 切换学习会话前更新课程交接记录。
- 不将聊天中提出的建议直接视为已经完成的修改。

初始化日期：2026-12-08

## 七、目录规范

| 目录 | 用途 | Git 管理 |
|---|---|---|
| `data/` | 本地原始数据与预处理数据 | 忽略 |
| `artifacts/` | 词表、实验指标、数据划分及复现配置 | 跟踪 |
| `checkpoints/` | 模型权重及训练状态 | 忽略 |
| `logs/` | 完整运行日志 | 按规范忽略，当前规则仅覆盖 `*.log` |
| `test/` | 教学实现与算法实验 | 跟踪 |
| `scripts/` | 正式工程脚本 | 跟踪 |
| `src/` | 正式核心模块 | 跟踪 |
| `docs/` | 学习记录及会话交接 | 跟踪 |
