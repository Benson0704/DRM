import re
import torch
import tools
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import os
import argparse

SAMPLE_NUM = None
JUDGED_MODEL = None
MODEL_PATH = None

def process_part(data, partid, partnum):

    if partnum < 1:
        raise ValueError("partnum must be >= 1")
    if not (1 <= partid <= partnum):
        raise ValueError(f"partid must be between 1 and {partnum}")

    n = len(data)
    size = n // partnum
    start = (partid - 1) * size

    end = start + size if partid < partnum else n
    return data[start:end]

def replace_last_answer(text: str, answer, method) -> str:
    if method == "gt":
        pattern = re.compile(r"<answer>.*?</answer>", re.DOTALL)
        matches = list(pattern.finditer(text))

        if not matches:
            return text

        last_match = matches[-1]
        start, end = last_match.span()

        res = text[:start] + f"<answer> {answer} </answer>" + text[end:]
        res = res.strip()
        return res
    elif method == "answer":
        return text
    else:
        raise ValueError(f"Unknown method: {method}. Use 'gt' or 'answer'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traindataset", type=str, required=True)
    parser.add_argument("--sample_num", type=int, default=20,
                        help="number of samples to process")
    parser.add_argument("--subset", type=str, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)

    args = parser.parse_args()
    SAMPLE_NUM = args.sample_num
    MODEL = args.model
    MODEL_PATH = f"{tools.machine_pather()}/models/{MODEL}"
    method = args.method

    part_id = int(os.environ.get("RANK", "0")) + 1
    part_num = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    subset = args.subset

    INPUT_FILE = f"{tools.machine_pather()}/works/DPO/judge/input" +\
        f"/{args.traindataset}/{subset}/{MODEL}/judge_input.jsonl"

    raw_inputs = tools.read_jsonl(
        INPUT_FILE)
    prompts = []
    user_msg = []
    assistant_msg = []
    print("start to process the inputs")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, use_fast=True)
    for index, each_json in tqdm(enumerate(raw_inputs)):
        assert each_json['rank_id'] == f"{index//SAMPLE_NUM}_{index % SAMPLE_NUM}_0"
        user_msg.append([{"role": "user",
                         "content": each_json['assembly_question']}])
        assistant_msg.append({
            "role": "assistant",
            "content": replace_last_answer(each_json['assembly_reasoning'], each_json['assembly_answer'], method)
        }
        )
    user_msg = tokenizer.apply_chat_template(
        user_msg, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompts = [(user_msg_i, assistant_msg_i["content"])
               for user_msg_i, assistant_msg_i in zip(user_msg, assistant_msg)]

    OUTPUT_DIR = f"{tools.machine_pather()}/works/DPO/judge/output/{args.traindataset}/{subset}/{MODEL}/logp@{method}/"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("output to >>>", OUTPUT_DIR)

    tools.check_existence(
        os.path.join(OUTPUT_DIR, f"score_part{part_id}of{part_num}.jsonl"))
    open(os.path.join(OUTPUT_DIR,
         f"score_part{part_id}of{part_num}.jsonl"), 'w').close()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, attn_implementation="flash_attention_2").cuda().eval()

    with torch.inference_mode():
        for prompt, response in tqdm(process_part(prompts, part_id, part_num)):
            msg = prompt + response
            enc = tokenizer(msg, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
            offsets = enc.pop("offset_mapping")[0].tolist()
            enc = enc.to(model.device)
            input_ids = enc["input_ids"]

            reasoning = re.match(r"<think>(.*?)</think>", response, re.DOTALL)
            answers = list(re.compile(r"<answer>(.*?)</answer>", re.DOTALL).finditer(
                response, reasoning.end())) if reasoning else []
            if not answers or not reasoning.group(1).strip() or not answers[-1].group(1).strip():
                tools.write_jsonl(
                    {"invalid_response": True},
                    os.path.join(OUTPUT_DIR, f"score_part{part_id}of{part_num}.jsonl")
                )
                continue

            spans = []
            for match in (reasoning, answers[-1]):
                content = match.group(1).strip()
                start = len(prompt) + match.start(1) + match.group(1).index(content)
                end = start + len(content)
                indices = [i for i, (a, b) in enumerate(offsets)
                           if a < b and a < end and b > start]
                if not indices or indices[0] == 0 or offsets[indices[0]][0] < len(prompt):
                    raise ValueError("Cannot isolate response tokens")
                spans.append((indices[0], indices[-1] + 1))
            (reasoning_start, reasoning_end), (answer_start, answer_end) = spans
            if reasoning_end > answer_start:
                raise ValueError("Overlapping reasoning and answer tokens")

            logits = model(**enc).logits[0]
            logp_list = [0.0]
            for i in range(1, input_ids.size(1), 128):
                target = input_ids[0, i:i+128]
                block = logits[i-1:i-1+len(target)].float()
                logp_list.extend((-torch.nn.functional.cross_entropy(
                    block, target, reduction="none")).tolist())
            del logits

            tools.write_jsonl(
                {
                    "reasoning_start": reasoning_start,
                    "reasoning_end": reasoning_end,
                    "answer_start": answer_start,
                    "answer_end": answer_end,
                    "logp_list": logp_list,
                    "input": None
                },
                os.path.join(
                    OUTPUT_DIR, f"score_part{part_id}of{part_num}.jsonl")
            )

    open(
        os.path.join(OUTPUT_DIR, f"success_part{part_id}of{part_num}.tag"), "w").close()
    open(
        os.path.join(OUTPUT_DIR, MODEL_PATH.split("/")[-1]+".tag"), "w").close()
