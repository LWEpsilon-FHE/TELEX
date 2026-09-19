import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import generate_candidates
from answers import answers_equal, numeric_answer
from selector import fit_selector, scores, tune_delta_threshold


def fit_on_development(parts, fit_size=2500, seed=17):
    count = len(parts[0])
    if not 0 < fit_size < count:
        raise ValueError(
            "Development data must have nonempty, disjoint fit and calibration subsets"
        )
    permutation = np.random.default_rng(seed).permutation(count)
    fit_indices = np.sort(permutation[:fit_size])
    calibration_indices = np.sort(permutation[fit_size:])
    fit = tuple([[rows[int(i)] for i in fit_indices] for rows in parts])
    calibration = tuple([[rows[int(i)] for i in calibration_indices] for rows in parts])
    heads, frozen = fit_selector(fit)
    threshold, accuracy = tune_delta_threshold(
        scores(heads, calibration), calibration[0], calibration[1]
    )
    return {
        "models": frozen,
        "threshold": threshold,
        "split_seed": seed,
        "num_fit": len(fit_indices),
        "num_calibration": len(calibration_indices),
        "calibration_accuracy": accuracy,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--dev-cache", type=Path, required=True)
    parser.add_argument("--fit-size", type=int, default=2500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cache = torch.load(args.dev_cache, map_location="cpu", weights_only=True)
    predictions, features = generate_candidates(
        args.bundle, args.base_model, cache, args.device
    )
    for name in ("hp", "l2c"):
        for index, row in enumerate(predictions[name]):
            gold = numeric_answer(cache["answer"][index])
            row["correct"] = answers_equal(row["pred"], gold)
    parts = (predictions["hp"], predictions["l2c"], features["hp"], features["l2c"])
    selector = fit_on_development(parts, args.fit_size)
    (args.bundle / "selector.json").write_text(json.dumps(selector, indent=2) + "\n")
    print(json.dumps({k: v for k, v in selector.items() if k != "models"}))


if __name__ == "__main__":
    main()
