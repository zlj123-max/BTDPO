#!/bin/bash

# ==========================================
# 基础配置
# ==========================================
# 手动指定4块GPU的ID（可根据服务器实际情况修改）
GPU_IDS=(0 1 2 3)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 随机种子
SEED=42
# 📝 方法/实验名称
METHOD="sft"
# 🤖 模型名称
MODEL="gpt2-large"
# 模式
MODE="training_time"
# 📂 核心修改：自动拼接输出根目录
OUTPUT_ROOT="/data/zlj/GDPO/outputs/${MODE}/${METHOD}/${MODEL}"
# 📂 数据根目录
DATA_ROOT="/data/datasets/Binwei01"

# ==========================================
# 定义数据集分组 (按指定顺序: mmoqa_usa, mmoqa_pk, mmoqa_sa, movie_review)
# ==========================================
GROUP_1=(
    "mmoqa_usa"
    "mmoqa_usa_large"
)

GROUP_2=(
    "mmoqa_pk"
    "mmoqa_pk_large"
)

GROUP_3=(
    "mmoqa_sa"
    "mmoqa_sa_large"
)

GROUP_4=(
    "movie_review"
    "movie_review_large"
)

# ==========================================
# 训练函数
# ==========================================
run_task() {
    local gpu_id=$1
    local dataset_name=$2
    local dataset_path="$DATA_ROOT/$dataset_name"
    local output_dir="$OUTPUT_ROOT/$dataset_name"
    
    mkdir -p $output_dir

    local RUN_ID=$$

    echo "🚀 [启动任务] ID: $RUN_ID | 绑定GPU: $gpu_id | 数据集: $dataset_name | 输出: $output_dir"
    
    # 组内串行执行
    CUDA_VISIBLE_DEVICES=$gpu_id python -u train.py \
        model=$MODEL \
        datasets=[$dataset_path] \
        loss=$METHOD \
        exp_name=${METHOD}-${MODEL}-${dataset_name}-${SEED} \
        gradient_accumulation_steps=4 \
        batch_size=32 \
        eval_batch_size=16 \
        trainer=FSDPTrainer \
        sample_during_eval=false \
        model.fsdp_policy_mp=bfloat16 \
        eval_every=1000 \
        n_epochs=20 \
        output_dir=$output_dir \
        seed=$SEED \
        > "${OUTPUT_ROOT}/logs/${MODE}-${dataset_name}-${SEED}.log" 2>&1
}

# ==========================================
# 自动并行启动逻辑
# ==========================================
mkdir -p ${OUTPUT_ROOT}/logs

echo "=========================================="
echo "  模式：$MODE"
echo "  当前配置: 方法=$METHOD | 模型=$MODEL"
echo "  输出路径: $OUTPUT_ROOT"
echo "=========================================="
echo "👉 正在同时启动四组任务..."
echo "   第一组 (mmoqa_usa 系列)   -> GPU ${GPU_IDS[0]}"
echo "   第二组 (mmoqa_pk 系列)    -> GPU ${GPU_IDS[1]}"
echo "   第三组 (mmoqa_sa 系列)    -> GPU ${GPU_IDS[2]}"
echo "   第四组 (movie_review 系列)-> GPU ${GPU_IDS[3]}"
echo "=========================================="

# 4个组分别在各自的GPU上后台并行启动
for ds in "${GROUP_1[@]}"; do run_task ${GPU_IDS[0]} "$ds"; sleep 2; done &
for ds in "${GROUP_2[@]}"; do run_task ${GPU_IDS[1]} "$ds"; sleep 2; done &
for ds in "${GROUP_3[@]}"; do run_task ${GPU_IDS[2]} "$ds"; sleep 2; done &
for ds in "${GROUP_4[@]}"; do run_task ${GPU_IDS[3]} "$ds"; sleep 2; done &

echo "✅ 所有任务已下发！"
echo "💡 查看显存: nvidia-smi"
echo "💡 查看日志: tail -f ${OUTPUT_ROOT}/logs/${MODE}-*-*.log"
echo "💡 停止所有: pkill -f train.py"
echo "=========================================="

# 等待所有后台任务完成，防止主脚本提前退出
wait
echo "🎉 所有任务均已执行完毕！"