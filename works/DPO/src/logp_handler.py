import os
import json
import math

METHOD = "confidence_score"

def extract_scores(root_path):

    for dirpath, dirnames, filenames in os.walk(root_path):
        if 'score.jsonl' in filenames and os.path.basename(dirpath) == 'logp@answer':
            src_file = os.path.join(dirpath, 'score.jsonl')
            target_dir = os.path.join(os.path.dirname(
                dirpath), METHOD)
            os.makedirs(target_dir, exist_ok=True)
            target_file = os.path.join(target_dir, 'score.jsonl')

            scores = []
            with open(src_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("invalid_response"):
                        scores.append({"score_name": METHOD, "score": None})
                        continue
                    logp = data["logp_list"]
                    start, end = data["reasoning_start"], data["reasoning_end"]
                    a, b = data["answer_start"], data["answer_end"]
                    if not 0 < start < end <= a < b <= len(logp):
                        raise ValueError(f"Invalid token spans in {src_file}")
                    score = sum(logp[start:end]) / (end - start) + sum(logp[a:b])
                    if not math.isfinite(score):
                        raise ValueError(f"Non-finite log probability in {src_file}")
                    scores.append({"score_name": METHOD, "score": score})

            with open(target_file, 'w', encoding='utf-8') as f:
                for item in scores:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')

            print(f"DONE {src_file} -> {target_file}")

if __name__ == '__main__':
    root_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../judge/output')
    extract_scores(root_path)
