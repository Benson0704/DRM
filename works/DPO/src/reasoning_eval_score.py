from pathlib import Path
import math
import tools
import json
import argparse
SAMPLE_NUM = 20

def score_all_result(result_jsons):
    group_size = SAMPLE_NUM
    if not result_jsons or len(result_jsons) % group_size:
        raise ValueError("Expected complete groups of 20 scores")
    scores = [row["score"] for row in result_jsons]
    if any(value is not None and not math.isfinite(value) for value in scores):
        raise ValueError("Non-finite score")
    return [scores[i::group_size] for i in range(group_size)]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--score_name", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument('--traindataset', type=str, required=True,
                        choices=["datasets--allenai--reward-bench-2",
                                 "datasets--RUC-NLPIR--FlashRAG_datasets@hotpotqa_RAG"],)
    parser.add_argument("--subset", type=str, required=True)

    args = parser.parse_args()
    score_name = args.score_name
    base = Path(tools.machine_pather()) / "works/DPO"
    run = Path(args.traindataset) / args.subset / args.model
    result = tools.read_jsonl(base / "judge/output" / run / score_name / "score.jsonl")
    all_result = score_all_result(result)
    inputs = None
    for each, scores in enumerate(all_result):
        output_file = base / "output" / run / f"output_{each}_eval.json"
        if output_file.exists():
            with output_file.open(encoding="utf-8") as f:
                dump_json = json.load(f)
        else:
            if inputs is None:
                inputs = tools.read_jsonl(base / "data" / args.traindataset / "train_NOANS.jsonl")
            responses = tools.read_jsonl(output_file.with_name(f"output_{each}.jsonl"))
            if len(inputs) != len(responses):
                raise ValueError("Prompt and response counts differ")
            correctness = []
            for question, response in zip(inputs, responses):
                answer = tools.extract_tag(response["text"], "answer", check=False)
                gold = question["answer"]
                references = gold if isinstance(gold, list) else [gold]
                correctness.append([bool(answer) and any(tools.compute_em(answer, str(ref)) for ref in references)])
            dump_json = {"correctness": correctness}
        if len(scores) != len(dump_json["correctness"]):
            raise ValueError(f"Score count mismatch in {output_file}")
        dump_json[score_name] = scores
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(dump_json, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("Scores added to output files.")
