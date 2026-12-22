#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python reasoning_gen_data_judger.py
for model in models--meta-llama--Llama-3.1-8B-Instruct models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B models--Qwen--Qwen3-8B
do
    subset=train_NOANS
    torchrun --nproc_per_node=8 get_confidence_score.py --model=$model --subset=${subset} --method=answer --traindataset="datasets--RUC-NLPIR--FlashRAG_datasets@hotpotqa_RAG"
    torchrun --nproc_per_node=8 get_confidence_score.py --model=$model --subset=${subset} --method=answer --traindataset="datasets--allenai--reward-bench-2"
done
