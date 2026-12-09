# LLM From Scratch — 学习档案

## 一、项目简介

项目名称：鸡哥 LLM From Scratch 之旅

GitHub 仓库：
https://github.com/JOSEFAzyq/llm-from-scratch

本项目以 PyTorch 为基础，从零实现 GPT Decoder-only 语言模型，使用 TinyStories 相关故事语料进行小规模预训练实验，逐步学习现代 LLM 的核心架构、训练原理、推理机制及模型后训练技术。

TinyStories 是实验场，LLM 是长期学习目标。

项目的主要目标不是训练出能够与商业大模型竞争的模型，而是深入理解大模型底层原理，最终具备独立实现、训练、分析和优化语言模型的能力。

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
- 维护 docs 目录及课程交接信息。

未经学习者明确要求，ChatGPT 不应修改模型源代码或直接替代学习者完成核心练习。

如果没有仓库写入权限，由 ChatGPT 提供文档内容，学习者负责提交。

## 五、当前学习状态

- 当前基线：model_v4_bf16
- 当前章节：RMSNorm
- 当前任务：验证手写 RMSNorm 并接入 GPT
- 下一实验：model_v5_rmsnorm
- 下一章节：RoPE

详细状态以 learning_progress.md 和实际仓库代码为准。

## 六、文档维护原则

- 源代码以 GitHub 实际提交版本为准。
- 学习进度必须区分已讲解、已实现、已验证和已完成实验。
- 不编造训练数据、实验结果或历史版本。
- 完成重要知识点、实验或课程阶段后更新相关文档。
- 切换学习会话前更新课程交接记录。
- 不将聊天中提出的建议直接视为已经完成的修改。

初始化日期：2026-12-08
