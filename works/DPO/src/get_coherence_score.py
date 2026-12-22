import tools
from transformers import AutoTokenizer
from tqdm import tqdm
import os
import argparse
import requests
import math

SAMPLE_NUM = None
JUDGED_MODEL = None
MODEL_PATH = f"{tools.machine_pather()}/models/models--nvidia--Llama-3.3-Nemotron-70B-Reward-Multilingual"

SG_URL = os.environ.get("SG_URL", "http://localhost:30000").rstrip("/")

def sglang_generate_batch(batch_token_ids):
    resp = requests.post(
        f"{SG_URL}/generate",
        json={
            "input_ids": batch_token_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 1,
            },
            "return_logprob": True,
            "token_ids_logprob": [0]
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    if len(data) != len(batch_token_ids):
        raise ValueError("Coherence judge returned the wrong number of scores")
    rewards = []
    for sample in data:
        score, index, *_ = sample["meta_info"]["output_token_ids_logprobs"][0][0]
        if index != 0 or not math.isfinite(score):
            raise ValueError("Invalid coherence score")
        rewards.append(score)
    return rewards

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_num", type=int, default=20)
    parser.add_argument("--traindataset", type=str, required=True)
    parser.add_argument("--judged_model", type=str, required=True)
    parser.add_argument("--subset", type=str, required=True)
    parser.add_argument("--startpoint", type=int, default=0)
    args = parser.parse_args()

    SAMPLE_NUM = args.sample_num
    JUDGED_MODEL = args.judged_model
    subset = args.subset

    assert JUDGED_MODEL in [
        "models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B",
        "models--deepseek-ai--DeepSeek-R1-0528-Qwen3-8B",
        "models--Qwen--Qwen3-8B",
        "models--meta-llama--Llama-3.1-8B-Instruct"
    ]

    INPUT_FILE = f"{tools.machine_pather()}/works/DPO/judge/" +\
        f"input/{args.traindataset}/{subset}/{JUDGED_MODEL}/judge_input.jsonl"
    raw_inputs = tools.read_jsonl(INPUT_FILE)

    prompts = []
    print("start to process the inputs")
    for index, each_json in tqdm(enumerate(raw_inputs)):
        assert each_json['rank_id'] == f"{index//SAMPLE_NUM}_{index % SAMPLE_NUM}_0"
        msg = [
            {"role": "user", "content": each_json['assembly_question']},
            {"role": "assistant", "content": each_json["assembly_reasoning"]}
        ]
        prompts.append(msg)

    assert len(prompts) == len(raw_inputs)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    OUTPUT_DIR = f"{tools.machine_pather()}/works/DPO/judge/" +\
        f"output/{args.traindataset}/{subset}/{JUDGED_MODEL}/coherence_score"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("output to >>>", OUTPUT_DIR)

    if args.startpoint == 0:
        print("startpoint is 0, creating output files")
        tools.check_existence(
            os.path.join(OUTPUT_DIR, "score.jsonl"))
        open(os.path.join(OUTPUT_DIR,
             "score.jsonl"), 'w').close()

    elif not 0 < args.startpoint <= len(prompts) or len(tools.read_jsonl(
            os.path.join(OUTPUT_DIR, "score.jsonl"))) != args.startpoint:
        raise ValueError("Start point does not match the existing score count")
    part_prompts = prompts[args.startpoint:]
    texts = part_prompts

    batch_size = 20*8
    for i in tqdm(range(0, len(texts), batch_size)):
        rewards = []
        batch_texts = texts[i:i+batch_size]
        batch_token_ids = tokenizer.apply_chat_template(
            batch_texts, tokenize=True, add_generation_prompt=False)
        rewards = sglang_generate_batch(batch_token_ids)

        for msg, reward in zip(batch_texts, rewards):
            tools.write_jsonl(
                {"score_name": 'coherence_score', "score": reward, "input": None},
                os.path.join(
                    OUTPUT_DIR, "score.jsonl")
            )

    open(os.path.join(OUTPUT_DIR, "success.tag"), "w").close()
    open(os.path.join(OUTPUT_DIR, MODEL_PATH.split(
        "/")[-1] + ".tag"), "w").close()
