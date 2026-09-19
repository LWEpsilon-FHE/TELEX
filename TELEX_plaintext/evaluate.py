import argparse
import json
from pathlib import Path

import torch

from answers import answers_equal, numeric_answer
from runtime import Branch, choose_candidate


def generate_candidates(bundle, base_model, cache, device="cpu", limit=None):
    latents = cache["teacher_latents_post_prj"]
    count = len(latents) if limit is None else min(limit, len(latents))
    predictions, features = {}, {}
    for name in ("hp", "l2c"):
        branch = Branch(bundle / name, base_model, device)
        rows = [
            branch.predict(cache["question"][i], latents[i : i + 1])
            for i in range(count)
        ]
        predictions[name], features[name] = zip(*rows)
        del branch
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return predictions, features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/predictions.json"))
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    predictions, features = generate_candidates(
        args.bundle, args.base_model, cache, args.device, args.limit
    )
    count = len(predictions["hp"])
    selector = json.loads((args.bundle / "selector.json").read_text())
    rows = []
    for i in range(count):
        chosen, name, score = choose_candidate(
            selector,
            predictions["hp"][i],
            predictions["l2c"][i],
            features["hp"][i],
            features["l2c"][i],
        )
        gold = numeric_answer(cache["answer"][i])
        rows.append(
            {
                "index": i,
                "question": cache["question"][i],
                "gold_text": cache["answer"][i],
                "gold": gold,
                "hp": predictions["hp"][i],
                "l2c": predictions["l2c"][i],
                "selected": name,
                "score": score,
                "prediction": chosen["pred"],
                "correct": answers_equal(chosen["pred"], gold),
            }
        )
    summary = {
        "n": count,
        "selector_accuracy": sum(r["correct"] for r in rows) / count,
        **{
            f"{name}_accuracy": sum(
                answers_equal(r[name]["pred"], r["gold"]) for r in rows
            )
            / count
            for name in ("hp", "l2c")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "predictions": rows}, indent=2) + "\n"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
