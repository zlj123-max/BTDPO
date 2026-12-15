#!/bin/bash

# ==========================================
# ⚙️ 配置区域
# ==========================================

set -uo pipefail

BASE_CODE_DIR="/GDPO/outputs"
# 数据目录
INFERENCE_DATA_DIR="${BASE_CODE_DIR}/inference_time"

# 结果文件路径
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULT_FILE="${BASE_CODE_DIR}/evaluation/results_RS_${TIMESTAMP}.txt"

# SentenceTransformer 模型路径
MODEL_PATH="/data/models/sentence-transformers/all-MiniLM-L6-v2"

# 列表配置
ALGORITHMS=("sft" "dpo" "gdpo" "btdpo") 
MODELS=("gpt2-large" "pythia28" "qwen4b")
DATASETS=(
    "mmoqa_usa" "mmoqa_pk" "mmoqa_sa"
    "mmoqa_usa_large" "mmoqa_pk_large" "mmoqa_sa_large"
)

# 新版 RS 脚本
PYTHON_SCRIPT="/home/zlj/code/GDPO/evaluate_RS_1.py"

# RS 聚合方式：question_macro / micro / file_macro
AGGREGATION="micro"
BATCH_SIZE=128
DEVICE="cuda:0"

# ==========================================
# 🛠️ 初始化与执行
# ==========================================

# 1. 确保目录存在
mkdir -p "$INFERENCE_DATA_DIR"
mkdir -p "$(dirname "$RESULT_FILE")"

# 2. 检查 Python 脚本
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "❌ 找不到 Python 脚本: $PYTHON_SCRIPT"
    exit 1
fi

# 3. 初始化结果文件
echo "正在初始化结果文件: $RESULT_FILE"
echo "算法,模型,数据集,平均RS" > "$RESULT_FILE"

echo "🚀 开始批量评估任务..."

count=0
total=$((${#ALGORITHMS[@]} * ${#MODELS[@]} * ${#DATASETS[@]}))

for algo in "${ALGORITHMS[@]}"; do
    for model in "${MODELS[@]}"; do
        for data in "${DATASETS[@]}"; do

            # 构建路径
            GENERATE_DIR="${INFERENCE_DATA_DIR}/${algo}/${model}/${data}"

            count=$((count + 1))
            echo "[$count/$total] 正在处理: ${algo} | ${model} | ${data}"

            # 检查目录是否存在
            if [ ! -d "$GENERATE_DIR" ]; then
                echo "  ⚠️ 跳过（目录不存在）: $GENERATE_DIR"
                continue
            fi

            # 检查是否存在任一种支持的参考答案文件
            shopt -s nullglob
            label_files=("${GENERATE_DIR}"/label_*.txt)
            shopt -u nullglob

            if [ ! -f "${GENERATE_DIR}/label.txt" ] \
                && [ ! -f "${GENERATE_DIR}/label.jsonl" ] \
                && [ ! -f "${GENERATE_DIR}/references.jsonl" ] \
                && [ ${#label_files[@]} -eq 0 ]; then
                echo "  ⚠️ 跳过（缺少参考答案文件）"
                echo "     支持: label.txt、label.jsonl、references.jsonl、label_*.txt"
                continue
            fi

            # 运行 Python 脚本并捕获输出
            output=$(python "$PYTHON_SCRIPT" \
                --generate_dir "$GENERATE_DIR" \
                --model_path "$MODEL_PATH" \
                --aggregation "$AGGREGATION" \
                --batch_size "$BATCH_SIZE" \
                --device "$DEVICE" 2>&1)
            exit_code=$?

            echo "$output"

            # 只提取最后输出的“平均 RS”，避免误取微平均/宏平均行
            rs_value=$(echo "$output" | awk \
                '/^[[:space:]]*平均 RS:[[:space:]]*/ {value=$NF} END {print value}')

            if [ "$exit_code" -eq 0 ] \
                && [[ "$rs_value" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
                echo "${algo},${model},${data},${rs_value}" >> "$RESULT_FILE"
            else
                echo "${algo},${model},${data},ERROR" >> "$RESULT_FILE"
                echo "  ❌ 评估失败，退出码: $exit_code"
            fi

            echo "----------------------------------------"
        done
    done
done

echo ""
echo "✅ 所有任务执行完毕！"
echo "📊 最终结果已汇总至: $RESULT_FILE"