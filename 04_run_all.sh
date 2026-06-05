#!/bin/bash
# 04_run_all.sh  一键运行全流程
# chmod +x 04_run_all.sh && ./04_run_all.sh

set -e

echo "═══════════════════════════════════════"
echo " 会话式音乐推荐 - DPO Pipeline"
echo "═══════════════════════════════════════"

# 安装依赖
echo "[0/3] Installing dependencies..."
pip install -r requirements.txt -q

# Step 1: 数据准备
echo ""
echo "[1/3] Data preparation..."
python 01_data_prep.py

# Step 2: DPO 训练（可选，如无GPU可跳过）
if [ "$1" == "--skip-train" ]; then
    echo ""
    echo "[2/3] Skipping DPO training (--skip-train flag)"
else
    echo ""
    echo "[2/3] DPO training..."
    python 02_dpo_train.py
fi

# Step 3: 推理
echo ""
if [ -d "models/dpo_checkpoint/final" ]; then
    echo "[3/3] Inference (dpo_rerank mode)..."
    python 03_inference.py --mode dpo_rerank
else
    echo "[3/3] Inference (embedding mode, no DPO model found)..."
    python 03_inference.py --mode embedding
fi

echo ""
echo "✅ Done! Results saved to submission.json"
