from pathlib import Path
import json
import re

import tools

datasets = [
    {"datasets--allenai--reward-bench-2": [
        "train_NOANS", "train_ANS", "validation_NOANS"]},
    {"datasets--RUC-NLPIR--FlashRAG_datasets@hotpotqa_RAG": [
        "train_NOANS", "train_ANS", "validation_NOANS"]}
]
models = tools.BACKBONE_MODELS
for model in models:
    for dataset in datasets:
        for dataset_name, dataset_subsets in dataset.items():
            for dataset_subset in dataset_subsets:
                run = Path(dataset_name) / dataset_subset / model
                root = Path(tools.machine_pather()) / "works/DPO/judge"
                directory = root / "output" / run
                if not directory.is_dir():
                    continue
                for path in directory.iterdir():
                    if not path.is_dir() or (path / "score.jsonl").exists():
                        continue
                    counts = set()
                    for tag in path.glob("success_part*of*.tag"):
                        match = re.fullmatch(r"success_part\d+of(\d+)\.tag", tag.name)
                        if match:
                            counts.add(int(match.group(1)))
                    if not counts:
                        continue
                    if len(counts) != 1:
                        raise ValueError(f"Mixed shard counts in {path}")
                    count = counts.pop()
                    parts = []
                    for i in range(1, count + 1):
                        if not (path / f"success_part{i}of{count}.tag").is_file():
                            raise ValueError(f"Missing shard {i} of {count} in {path}")
                        parts.append(path / f"score_part{i}of{count}.jsonl")
                    with (root / "input" / run / "judge_input.jsonl").open(encoding="utf-8") as src:
                        expected = sum(bool(line.strip()) for line in src)
                    dest = path / "score.jsonl"
                    tmp = dest.with_suffix(".tmp")
                    rows = 0
                    try:
                        with tmp.open("w", encoding="utf-8") as out:
                            for part in parts:
                                with part.open(encoding="utf-8") as src:
                                    for line in src:
                                        if line.strip():
                                            json.loads(line)
                                            out.write(line.rstrip() + "\n")
                                            rows += 1
                        if rows != expected or not rows:
                            raise ValueError(f"Expected {expected} rows in {path}, found {rows}")
                        tmp.replace(dest)
                    finally:
                        tmp.unlink(missing_ok=True)
