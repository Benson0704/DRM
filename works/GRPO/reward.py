import math
from bisect import bisect_left, bisect_right
import re
import string
from concurrent.futures import ThreadPoolExecutor

import requests
import torch


def _judge(url, batch_token_ids, token_id):
    response = requests.post(
        f"{url.rstrip('/')}/generate",
        json={
            "input_ids": batch_token_ids,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
            "return_logprob": True,
            "token_ids_logprob": [token_id],
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    if len(data) != len(batch_token_ids):
        raise ValueError("Judge response count does not match the batch")
    scores = []
    for sample in data:
        logprob, index, *_ = sample["meta_info"]["output_token_ids_logprobs"][0][0]
        if index != token_id or not math.isfinite(logprob):
            raise ValueError("Invalid judge log probability")
        scores.append(logprob)
    return scores


def get_coherent_score_sglang(prompt_strs, response_strs, coherent_tokenizer, url):
    batch_texts = []
    for p, r in zip(prompt_strs, response_strs):
        msg = [
            {"role": "user", "content": p},
            {"role": "assistant", "content": r}
        ]
        batch_texts.append(msg)

    batch_token_ids = coherent_tokenizer.apply_chat_template(
        batch_texts, tokenize=True, add_generation_prompt=False
    )
    return _judge(url, batch_token_ids, 0)


def get_relevance_score_sglang(prompt_strs, response_strs, relevance_tokenizer, url):
    token_true_id = relevance_tokenizer.convert_tokens_to_ids("yes")
    prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_tokens = relevance_tokenizer.encode(
        prefix, add_special_tokens=False)
    suffix_tokens = relevance_tokenizer.encode(
        suffix, add_special_tokens=False)
    task_relevance_all = """
    You are given a Query and a Document. The Query contains a user question and related information, and the Document contains a reasoning process that leads to a final answer. Your task is to retrieve the Document with reasoning that:
    - is relevant to the information in the Query.
    - directly helps to answer the user question.
    - is logically coherent and leads to the final answer.
    """.strip()

    def format_instruction(instruction, query, doc):
        return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"

    pairs = [
        format_instruction(task_relevance_all, q, d)
        for q, d in zip(prompt_strs, response_strs)
    ]

    batch_token_ids = []
    for text in pairs:
        encoded = relevance_tokenizer.encode(text, add_special_tokens=False)
        input_ids = prefix_tokens + encoded + suffix_tokens
        batch_token_ids.append(input_ids)
    return [math.exp(x) for x in _judge(url, batch_token_ids, token_true_id)]


def normalize_answer(text: str) -> str:

    def remove_articles(s):
        return re.sub(r'\b(a|an|the)\b', ' ', s)

    def white_space_fix(s):
        return ' '.join(s.split())

    def remove_punc(s):
        return ''.join(ch for ch in s if ch not in set(string.punctuation))

    def lower(s):
        return s.lower()
    return white_space_fix(remove_articles(remove_punc(lower(text))))


def compute_em(prediction: str, gold: str):

    return normalize_answer(prediction) == normalize_answer(gold)


def _response_spans(text, ids, tokenizer):
    answers = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if not answers:
        return "", None
    answer = answers[-1]
    value = answer.group(1).strip()
    before = text[:answer.start()]
    reasoning = re.search(r"<think>(.*?)</think>", before, re.DOTALL)
    if not reasoning and "<think>" not in before:
        reasoning = re.match(r"(.*?)</think>", before, re.DOTALL)
    if not reasoning or not reasoning.group(1).strip() or not value:
        return value, None
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded["input_ids"]) == ids:
        starts, ends = zip(*encoded["offset_mapping"])
    else:
        class PrefixLengths:
            def __len__(self):
                return len(ids) + 1

            def __getitem__(self, index):
                prefix = tokenizer.decode(ids[:index], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                return len(prefix)

        starts = None
        ends = PrefixLengths()
    spans = []
    for match in (reasoning, answer):
        content = match.group(1).strip()
        start = match.start(1) + match.group(1).index(content)
        end = start + len(content)
        if starts is None:
            left = bisect_right(ends, start) - 1
            right = bisect_left(ends, end)
        else:
            left = bisect_right(ends, start)
            right = bisect_left(starts, end)
        if not 0 <= left < right <= len(ids):
            return value, None
        spans.append(slice(left, right))
    return value, spans


def confidence_reward(token_ids, logprobs, prompt_length, tokenizer):
    ids = torch.as_tensor(token_ids).reshape(-1).tolist()
    logprobs = torch.as_tensor(logprobs, dtype=torch.float32).reshape(-1)
    if not 0 < prompt_length < len(ids) or len(logprobs) != len(ids) - 1:
        raise ValueError("Expected a nonempty prompt and one next-token log probability per prediction")
    ids = ids[prompt_length:]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    answer, spans = _response_spans(text, ids, tokenizer)
    if spans is None:
        return answer, -10.0
    response_logps = logprobs[prompt_length - 1:]
    reasoning, final = spans
    return answer, (response_logps[reasoning].mean() + response_logps[final].sum()).item()


def _normalize_group(scores):
    return (scores - scores.mean()) / (scores.std() + 1e-4)


@torch.no_grad()
def compute_rewards(rollout_batch, tokenizer, *, coherent_tokenizer, relevance_tokenizer,
                    coherent_url, relevance_url, use_ground_truth=True):
    tokens = rollout_batch["tokens"]
    n = len(tokens)
    if n < 2 or any(len(rollout_batch[key]) != n for key in
                    ("sequence_lengths", "prompt_lengths", "logprobs", "gt_label")):
        raise ValueError("Expected one group of at least two responses to the same prompt")

    prompts, responses, confidence, rule = [], [], [], []
    for i in range(n):
        length = int(rollout_batch["sequence_lengths"][i])
        start = int(rollout_batch["prompt_lengths"][i])
        ids = torch.as_tensor(tokens[i]).reshape(-1)[:length].tolist()
        logprobs = torch.as_tensor(rollout_batch["logprobs"][i]).reshape(-1)[:length - 1]
        if len(ids) != length:
            raise ValueError("Sequence length exceeds the number of tokens")
        answer, score = confidence_reward(ids, logprobs, start, tokenizer)
        confidence.append(score)
        gold = rollout_batch["gt_label"][i]
        if torch.is_tensor(gold):
            gold = gold.item()
        prompt = tokenizer.decode(ids[:start], skip_special_tokens=True)
        if use_ground_truth:
            prompt += f"\n\nWe also provide you with the correct answer to this question.\n[Correct Answer]: {gold}"
        prompts.append(prompt)
        responses.append(tokenizer.decode(ids[start:], skip_special_tokens=True))
        rule.append(float(bool(answer) and compute_em(answer, str(gold))))
    if len(set(prompts)) != 1:
        raise ValueError("Cannot normalize rewards across different prompts")

    with ThreadPoolExecutor(max_workers=2) as executor:
        coherent = executor.submit(get_coherent_score_sglang, prompts, responses, coherent_tokenizer, coherent_url)
        relevance = executor.submit(get_relevance_score_sglang, prompts, responses, relevance_tokenizer, relevance_url)
        scores = {
            "confidence_reward": confidence,
            "coherent_reward": coherent.result(),
            "relevance_reward": relevance.result(),
            "rule_reward": rule,
        }
    device = torch.as_tensor(rollout_batch["logprobs"][0]).device
    scores = {key: torch.tensor(values, dtype=torch.float32, device=device) for key, values in scores.items()}
    if not all(torch.isfinite(values).all() for values in scores.values()):
        raise ValueError("Non-finite reward")
    drm = (0.1 * _normalize_group(scores["confidence_reward"])
           + 0.7 * _normalize_group(scores["coherent_reward"])
           + 0.2 * _normalize_group(scores["relevance_reward"]))
    scores["drm_advantage"] = drm
    scores["advantages"] = 0.5 * _normalize_group(scores["rule_reward"]) + 0.5 * drm
    return scores
