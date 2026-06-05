# 会话式音乐推荐系统 - DPO方案

## 项目结构
```
music_rec_dpo/
├── README.md               # 本文件
├── 01_data_prep.py         # 数据加载与预处理
├── 02_dpo_train.py         # DPO训练
├── 03_inference.py         # 推理生成提交结果
├── 04_run_all.sh           # 一键运行脚本
└── requirements.txt        # 依赖
```

## 整体思路

### 核心问题定义
给定对话上下文（历史消息 + 用户画像 + 会话目标），
从候选曲目池中排序出最相关的20首曲目，并生成自然语言回复。

### 架构设计

```
[输入] 对话上下文
       ↓
[Embedding检索] 用track_embedding + user_embedding做初步召回 (top-100)
       ↓
[DPO重排序] 用LLM对候选曲目打分，偏好MOVES_TOWARD_GOAL的推荐
       ↓
[输出] top-20 track_ids + 自然语言回复
```

### 为什么用DPO（而不是直接生成）

训练集中每条会话都有 goal_progress_assessments 标签：
- MOVES_TOWARD_GOAL  → chosen（正例）
- DOES_NOT_MOVE_TOWARD_GOAL → rejected（负例）

这天然构成 DPO 的偏好对 (chosen, rejected)，
训练后模型学会在推荐时优先选择更符合用户目标的曲目。
