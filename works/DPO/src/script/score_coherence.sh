#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python reasoning_gen_data_judger.py
for model in models--meta-llama--Llama-3.1-8B-Instruct models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B models--Qwen--Qwen3-8B
do
    subset=train_NOANS
    python get_coherence_score.py --judged_model=${model} --subset=${subset} --traindataset="datasets--RUC-NLPIR--FlashRAG_datasets@hotpotqa_RAG"
    python get_coherence_score.py --judged_model=${model} --subset=${subset} --traindataset="datasets--allenai--reward-bench-2"
done
