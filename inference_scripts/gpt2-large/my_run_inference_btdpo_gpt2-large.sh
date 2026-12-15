#!/bin/bash

# ==========================================
# 基础配置
# ==========================================

# 使用 4 张 GPU；按你的机器实际情况修改
GPU_IDS=(0 1 2 3)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 📝 方法/实验名称
METHOD="btdpo"

# 🤖 模型名称
MODEL="gpt2-large"

# 模式
MODE="inference_time"

# 📂 输出根目录
OUTPUT_ROOT="/data/zlj/GDPO/outputs/${MODE}/${METHOD}/${MODEL}"

# 📂 数据根目录
DATA_ROOT="/data/datasets/Binwei01"

# 🔗 训练时根目录前缀
TRAINING_ROOT="/data/zlj/GDPO/outputs/training_time/${METHOD}/${MODEL}"

# ==========================================
# 推理参数配置
# ==========================================
SAMPLING_TIMES=64
MAX_SAMPLES_PER_GPU=16
TOTAL_EXAMPLES=None

# ==========================================
# 定义数据集分组
# ==========================================
GROUP_STANDARD=(
    "mmoqa_usa"
    "mmoqa_pk"
    "mmoqa_sa"
    "movie_review"
)

GROUP_LARGE=(
    "mmoqa_usa_large"
    "mmoqa_pk_large"
    "mmoqa_sa_large"
    "movie_review_large"
)

# ==========================================
# 推理函数
# ==========================================
run_inference() {
    local dataset_name=$1
    local dataset_path="$DATA_ROOT/$dataset_name"

    # 🔍 自动查找模型路径逻辑
    local model_dir="${TRAINING_ROOT}/${dataset_name}"
    local CKPT_PATH=""

    if [ -d "$model_dir" ]; then
        CKPT_PATH=$(find "$model_dir" -name "policy.pt" -type f | xargs ls -t 2>/dev/null | head -n 1)

        if [ -z "$CKPT_PATH" ]; then
            latest_step_dir=$(ls -td "$model_dir"/step-* 2>/dev/null | head -n 1)
            if [ -n "$latest_step_dir" ]; then
                CKPT_PATH="${latest_step_dir}/policy.pt"
            fi
        fi
    fi

    if [ ! -f "$CKPT_PATH" ]; then
        echo "❌ 错误: 未找到 DPO 模型文件"
        echo "   查找路径: ${model_dir}/step-*/policy.pt"
        return 1
    fi

    local step_info
    step_info=$(basename "$(dirname "$CKPT_PATH")")

    local RUN_ID=$$

    mkdir -p "$OUTPUT_ROOT/$dataset_name"
    mkdir -p "$OUTPUT_ROOT/logs"

    echo "=========================================="
    echo "🚀 [启动推理] ID: $RUN_ID"
    echo "   数据集: $dataset_name"
    echo "   CKPT: $CKPT_PATH"
    echo "   GPU: ${GPU_IDS[*]}"
    echo "   总采样数: $SAMPLING_TIMES"
    echo "   每张卡最大并发采样数: $MAX_SAMPLES_PER_GPU"
    echo "=========================================="

    # 每个 GPU 启动 16 个采样任务
    # 4 张 GPU × 16 = 64 个采样
    for gpu_idx in "${!GPU_IDS[@]}"; do
        gpu_id=${GPU_IDS[$gpu_idx]}

        for local_i in $(seq 0 $((MAX_SAMPLES_PER_GPU - 1))); do
            sample_id=$((gpu_idx * MAX_SAMPLES_PER_GPU + local_i))

            if [ "$sample_id" -ge "$SAMPLING_TIMES" ]; then
                break
            fi

            begin_idx=$sample_id
            end_idx=$((sample_id + 1))

            echo "   ▶️ GPU $gpu_id 启动 sample $sample_id: begin=$begin_idx, end=$end_idx"

            CUDA_VISIBLE_DEVICES=$gpu_id python -u inference.py \
                --begin "$begin_idx" \
                --end "$end_idx" \
                --model "$MODEL" \
                --ckpt "$CKPT_PATH" \
                --output_dir "$OUTPUT_ROOT/$dataset_name" \
                --datasets "$dataset_path" \
                --max_length 1024 \
                --max_prompt_length 1000 \
                --split test \
                > "${OUTPUT_ROOT}/logs/${MODE}_${dataset_name}_${step_info}_gpu${gpu_id}_sample${sample_id}.log" 2>&1 &
        done
    done

    wait

    echo "✅ [完成推理] 数据集: $dataset_name 的 $SAMPLING_TIMES 个采样全部结束"
}

# ==========================================
# 主流程：先跑标准组，再跑 Large 组
# ==========================================
echo "=========================================="
echo "  当前配置"
echo "  方法: $METHOD"
echo "  模型: $MODEL"
echo "  使用 GPU: ${GPU_IDS[*]}"
echo "  策略: 每个数据集 64 个采样，4 张卡并行，每卡 16 个"
echo "  顺序: 先 GROUP_STANDARD，后 GROUP_LARGE"
echo "=========================================="

echo "👉 开始运行 GROUP_STANDARD..."
for ds in "${GROUP_STANDARD[@]}"; do
    run_inference "$ds"
    sleep 3
done

echo "👉 GROUP_STANDARD 已完成，开始运行 GROUP_LARGE..."
for ds in "${GROUP_LARGE[@]}"; do
    run_inference "$ds"
    sleep 3
done

echo "=========================================="
echo "✅ 所有推理任务已完成！"
echo "💡 查看进程: ps -ef | grep inference.py | grep -v grep"
echo "💡 查看显存: watch -n 1 nvidia-smi"
echo "💡 查看日志: ls ${OUTPUT_ROOT}/logs"
echo "=========================================="