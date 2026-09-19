import argparse
from decimal import Decimal
import json
from pathlib import Path
import random
import unicodedata

from datasets import load_dataset

SOURCES = {
    "gsm8k": ("zen-E/GSM8k-Aug", "test"),
    "gsm_hard": ("reasoning-machines/gsm-hard", "train"),
    "multiarith": ("ChilleD/MultiArith", "test"),
    "svamp": ("ChilleD/SVAMP", "test"),
}


def normalize(name, row):
    if name == "gsm8k":
        question, answer = row["question"], row["answer"]
        cot = row.get("cot", row.get("steps", ""))
        if isinstance(cot, list):
            cot = " ".join(str(step).strip() for step in cot if str(step).strip())
    elif name == "gsm_hard":
        question = row["input"]
        answer, cot = format(Decimal(str(row["target"])), "f"), ""
    elif name == "multiarith":
        question, answer, cot = row["question"], row["final_ans"], ""
    elif name == "svamp":
        question = row.get("question_concat") or f"{row['Body']} {row['Question']}"
        answer, cot = row["Answer"], row["Equation"]
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return {
        "question": str(question).strip(),
        "answer": str(answer).strip(),
        "cot": str(cot).strip(),
    }


def question_key(row):
    return " ".join(unicodedata.normalize("NFKC", row["question"]).split())


def split_id(rows, test, dev_size=5000, seed=42):
    if not 0 < dev_size < len(rows):
        raise ValueError("dev-size must be positive and smaller than the training set")
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    test_questions = {question_key(row) for row in test}
    train = [
        rows[i]
        for i in sorted(indices[dev_size:])
        if question_key(rows[i]) not in test_questions
    ]
    excluded = test_questions | {question_key(row) for row in train}
    dev = [
        rows[i]
        for i in sorted(indices[:dev_size])
        if question_key(rows[i]) not in excluded
    ]
    return train, dev


def prepare(output, dev_size=5000, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    datasets = {
        f"{name}_test": [
            normalize(name, row) for row in load_dataset(repo, split=split)
        ]
        for name, (repo, split) in SOURCES.items()
    }
    rows = [
        normalize("gsm8k", row)
        for row in load_dataset(SOURCES["gsm8k"][0], split="train")
    ]
    datasets["train"], datasets["dev"] = split_id(
        rows, datasets["gsm8k_test"], dev_size, seed
    )
    for name, rows in datasets.items():
        path = output / f"{name}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"file": str(path), "samples": len(rows)}))
    return datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/data"))
    parser.add_argument("--dev-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.output, args.dev_size, args.seed)


if __name__ == "__main__":
    main()
