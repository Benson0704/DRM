#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
nproc_per_node=8
mkdir -p ./trainedmodels

for MODEL in models--meta-llama--Llama-3.1-8B-Instruct models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B models--Qwen--Qwen3-8B
do
    SUBSET="${DPO_SUBSET:-train_NOANS}"
    score_name="${DPO_SCORE:-0.7*coherence_score+0.2*relevance_score+0.1*confidence_score}"
    METHOD="${DPO_METHOD:-$score_name|any}"
    dataset="./train_data/${MODEL}/${SUBSET}/swift_rl_data_${METHOD}.jsonl"
    if [[ ! -s "$dataset" ]]; then
        echo "Missing or empty training file $dataset" >&2
        exit 1
    fi
    train_epoch=1
    train_method="zero2"

    if [ "$MODEL" = "models--Qwen--Qwen3-8B" ]; then
        model_type="qwen3"
    elif [ "$MODEL" = "models--meta-llama--Llama-3.1-8B-Instruct" ]; then
        model_type="llama3_1"
    else
        model_type="deepseek_r1_distill"
    fi
    echo "$MODEL" "$SUBSET" "$METHOD" "$model_type" "$train_method"

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    NPROC_PER_NODE=$nproc_per_node \
    swift rlhf \
        --rlhf_type dpo \
        --train_type full \
        --model "../../../models/${MODEL}" \
        --model_type $model_type \
        --torch_dtype bfloat16 \
        --dataset "$dataset" \
        --output_dir "./trainedmodels/${MODEL}-SWIFT-DPO-${SUBSET}-${METHOD}" \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 16 \
        --deepspeed $train_method \
        --num_train_epochs $train_epoch \
        --max_steps 100 \
        --learning_rate 1e-6 \
        --logging_steps 1 \
        --max_length 16384 \
        --warmup_ratio 0.1 \
        --save_only_model true \
        --save_strategy "epoch" \
        --dataloader_num_workers 8 \
        --dataset_num_proc 8 \
        --report_to none \
        --padding_free true \
        --attn_impl "flash_attn" \
        --add_version false \
        --rpo_alpha 1 \
        --beta 0.1 \
        --loss_scale "ignore_empty_think"
done

echo "all done"
