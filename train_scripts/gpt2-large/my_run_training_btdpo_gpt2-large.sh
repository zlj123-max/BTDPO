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
METHOD="btdpo" 
# 🤖 模型名称
MODEL="gpt2-large"
# 模式
MODE="training_time"
# 📂 核心修改：自动拼接输出根目录
OUTPUT_ROOT="/data/zlj/GDPO/outputs/${MODE}/${METHOD}/${MODEL}" 
# 📂 数据根目录
DATA_ROOT="/data/datasets/Binwei01"

# 🔗 SFT 根目录前缀
SFT_ROOT="/data/zlj/GDPO/outputs/${MODE}/sft/${MODEL}"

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
# 函数增加第一个参数 gpu_id
run_task() {
    local gpu_id=$1
    local dataset_name=$2
    local dataset_path="$DATA_ROOT/$dataset_name"
    local output_dir="$OUTPUT_ROOT/$dataset_name"
    

    # ==========================================
    # 🔍 自动查找 SFT 模型路径逻辑
    # ==========================================
    local sft_dataset_dir="${SFT_ROOT}/${dataset_name}"
    local SFT_MODEL_PATH=""

    if [ -d "$sft_dataset_dir" ]; then
        # 策略：查找该目录下最新的 step 文件夹中的 policy.pt
        SFT_MODEL_PATH=$(find "$sft_dataset_dir" -name "policy.pt" -type f | xargs ls -t | head -n 1)
        
        # 如果上面命令没找到，尝试直接查找最新的 step 目录
        if [ -z "$SFT_MODEL_PATH" ]; then
             # 获取最新的 step 目录名
             latest_step_dir=$(ls -td "$sft_dataset_dir"/step-* 2>/dev/null | head -n 1)
             if [ -n "$latest_step_dir" ]; then
                 SFT_MODEL_PATH="${latest_step_dir}/policy.pt"
             fi
        fi
    fi

    # 检查文件是否存在
    if [ ! -f "$SFT_MODEL_PATH" ]; then
        echo "❌ 错误: 未找到 SFT 模型文件"
        echo "   查找路径: ${sft_dataset_dir}/step-*/policy.pt"
        echo "   请确认该数据集是否已完成 SFT 训练。"
        return 1
    fi


    mkdir -p $output_dir

    local RUN_ID=$$

    echo "🚀 [启动任务] ID: $RUN_ID | 绑定GPU: $gpu_id | 数据集: $dataset_name | 输出: $output_dir"
    
    # 组内串行执行
    CUDA_VISIBLE_DEVICES=$gpu_id python -u train.py \
        model=$MODEL \
        datasets=[$dataset_path] \
        loss=$METHOD \
        loss.beta=0.1 \
        exp_name=${METHOD}-${MODEL}-${dataset_name}-${SEED} \
        gradient_accumulation_steps=8 \
        batch_size=32 \
        eval_batch_size=16 \
        trainer=FSDPTrainer \
        sample_during_eval=false \
        model.fsdp_policy_mp=bfloat16 \
        model.archive=$SFT_MODEL_PATH \
        eval_every=1000 \
        lr=1e-7 \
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