#!/bin/bash

# ==========================================
# ⚙️ 配置区域
# ==========================================
export OPENAI_API_KEY="sk-"
export OPENAI_BASE_URL="https://api.openai-proxy.org/v1"
BASE_CODE_DIR="/GDPO/outputs"

# 推理结果目录
INFERENCE_DATA_DIR="${BASE_CODE_DIR}/inference_time"

# 结果文件路径
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULT_FILE="${BASE_CODE_DIR}/evaluation/results_BPC_${TIMESTAMP}.txt"

# 列表配置
ALGORITHMS=("sft" "dpo" "gdpo" "btdpo")
MODELS=("gpt2-large" "pythia28" "qwen4b")
DATASETS=(
    "mmoqa_usa" "mmoqa_pk" "mmoqa_sa"
    "mmoqa_usa_large" "mmoqa_pk_large" "mmoqa_sa_large"
)

# 数据集真实路径
DATASET_ROOT="/data/datasets/Binwei01"

PYTHON_SCRIPT="evaluate_BPC.py"

# 评估范围
BEGIN=0
END=500

# ==========================================
# 🛠️ 初始化与执行
# ==========================================

mkdir -p "$INFERENCE_DATA_DIR"

echo "正在初始化结果文件: $RESULT_FILE"
echo "算法,模型,数据集,BPC" > "$RESULT_FILE"

echo "🚀 开始批量 BPC 评估任务..."

count=0
total=$((${#ALGORITHMS[@]} * ${#MODELS[@]} * ${#DATASETS[@]}))

for algo in "${ALGORITHMS[@]}"; do
    for model in "${MODELS[@]}"; do
        for data in "${DATASETS[@]}"; do

            GENERATE_DIR="${INFERENCE_DATA_DIR}/${algo}/${model}/${data}"
            DATASET_PATH="${DATASET_ROOT}/${data}"

            count=$((count + 1))
            echo "[$count/$total] 正在处理: ${algo} | ${model} | ${data}"

            if [ ! -d "$GENERATE_DIR" ]; then
                echo "  ⚠️  跳过 (目录不存在): $GENERATE_DIR"
                continue
            fi

            if [ ! -f "${GENERATE_DIR}/label.txt" ]; then
                echo "  ⚠️  跳过 (缺少 label.txt)"
                continue
            fi

            if [ ! -d "$DATASET_PATH" ] && [ ! -f "$DATASET_PATH" ]; then
                echo "  ⚠️  跳过 (数据集路径不存在): $DATASET_PATH"
                continue
            fi

            LOG_DIR="${INFERENCE_DATA_DIR}/logs"
            mkdir -p "$LOG_DIR"
            LOG_FILE="${LOG_DIR}/BPC_${algo}_${model}_${data}.log"

            python "$PYTHON_SCRIPT" \
                --src_dir "$GENERATE_DIR" \
                --save "$GENERATE_DIR" \
                --b "$BEGIN" \
                --e "$END" \
                --datasets "$DATASET_PATH" \
                --split test \
                --predict_file predict_5.txt 2>&1 | tee "$LOG_FILE"

            bpc_value=$(grep "BPC:" "$LOG_FILE" | tail -n 1 | awk '{print $NF}')

            if [ -n "$bpc_value" ]; then
                echo "${algo},${model},${data},${bpc_value}" >> "$RESULT_FILE"
            else
                echo "${algo},${model},${data},ERROR" >> "$RESULT_FILE"
            fi

            echo "----------------------------------------"
        done
    done
done

echo ""
echo "✅ 所有 BPC 评估任务执行完毕！"
echo "📊 最终结果已汇总至: $RESULT_FILE"