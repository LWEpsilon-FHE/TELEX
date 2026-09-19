from __future__ import annotations
import ast
import math
import operator
import re
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from answers import answers_equal

RICH_KEYS = [
    "matched_avg_logp",
    "zero_avg_logp",
    "plain_avg_logp",
    "matched_sum_logp",
    "zero_sum_logp",
    "plain_sum_logp",
    "matched_length",
    "plain_length",
    "matched_hidden_norm_mean",
    "matched_hidden_norm_std",
    "plain_hidden_norm_mean",
    "plain_hidden_norm_std",
    "latent_gain_avg_logp",
    "matched_vs_zero_avg_logp",
]
STEP_RE = re.compile("<<([^<>]+)>>")
NUM_RE = re.compile("[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?")
SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
SAFE_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
BLOCK_RE = STEP_RE


def finite_float(value: Any) -> float:
    try:
        x = float(value)
    except Exception:
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def block_validity(text: str) -> Tuple[int, int]:
    valid = 0
    invalid = 0
    for raw in BLOCK_RE.findall(text or ""):
        if "=" not in raw:
            invalid += 1
            continue
        left, right = raw.rsplit("=", 1)
        try:
            lhs = safe_eval_arithmetic(left, normalize=False)
            rhs = float(right.strip().replace(",", ""))
            if math.isfinite(float(lhs)) and abs(float(lhs) - rhs) <= 0.0001 * max(
                1.0, abs(rhs)
            ):
                valid += 1
            else:
                invalid += 1
        except Exception:
            invalid += 1
    return (valid, invalid)


def item_features(item: Dict[str, Any]) -> List[float]:
    text = str(item.get("text", "") or "")
    pred = finite_float(item.get("pred"))
    valid, invalid = block_validity(text)
    nums = NUM_RE.findall(text)
    lines = [line for line in text.splitlines() if line.strip()]
    return [
        float(math.isfinite(pred)),
        0.0 if not math.isfinite(pred) else math.log1p(abs(pred)),
        float(len(text)),
        float(len(lines)),
        float(len(nums)),
        float(valid),
        float(invalid),
        float(valid - invalid),
        float("The answer is" in text),
        float(text.count("<<")),
    ]


def pair_features(base: Dict[str, Any], cand: Dict[str, Any]) -> List[float]:
    bf = item_features(base)
    cf = item_features(cand)
    bpred = finite_float(base.get("pred"))
    cpred = finite_float(cand.get("pred"))
    agree = (
        answers_equal(base.get("pred"), cand.get("pred"))
        or math.isfinite(bpred)
        and math.isfinite(cpred)
        and (abs(bpred - cpred) <= 1e-06)
    )
    return bf + cf + [c - b for (b, c) in zip(bf, cf)] + [float(agree)]


def evaluate_selection(
    base: Sequence[Dict[str, Any]],
    cand: Sequence[Dict[str, Any]],
    choose_cand: np.ndarray,
) -> Dict[str, Any]:
    correct = []
    chosen = []
    for b, c, pick_c in zip(base, cand, choose_cand):
        item = c if pick_c else b
        correct.append(bool(item.get("correct")))
        chosen.append("candidate" if pick_c else "base")
    return {
        "accuracy": float(np.mean(correct)),
        "candidate_choose_rate": float(np.mean(choose_cand)),
        "num_samples": len(correct),
        "candidate_chosen_correct": (
            float(
                np.mean([ok for (ok, ch) in zip(correct, chosen) if ch == "candidate"])
            )
            if any((ch == "candidate" for ch in chosen))
            else None
        ),
    }


def tune_delta_threshold(
    train_delta: np.ndarray,
    train_base: Sequence[Dict[str, Any]],
    train_cand: Sequence[Dict[str, Any]],
) -> Tuple[float, float]:
    candidates = np.unique(np.quantile(train_delta, np.linspace(0, 1, 201)))
    all_candidate = np.nextafter(float(np.min(train_delta)), -np.inf)
    candidates = np.concatenate([[all_candidate], candidates, [float("inf")]])
    best_acc = -1.0
    best_t = 0.0
    for t in candidates:
        acc = evaluate_selection(train_base, train_cand, train_delta > t)["accuracy"]
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return (best_t, best_acc)


def safe_eval_arithmetic(expr: str, normalize: bool = True) -> float:

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_BINOPS:
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("large exponent")
            return float(SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARYOPS:
            return float(SAFE_UNARYOPS[type(node.op)](visit(node.operand)))
        raise ValueError(f"unsafe expression: {ast.dump(node)}")

    normalized = (
        expr.replace(",", "").replace("×", "*").replace("÷", "/") if normalize else expr
    )
    return visit(ast.parse(normalized, mode="eval"))


def close_number(a: float, b: float) -> bool:
    return (
        math.isfinite(a)
        and math.isfinite(b)
        and (abs(a - b) <= 0.0001 * max(1.0, abs(a), abs(b)))
    )


def number_aliases(value: float) -> List[str]:
    aliases = {f"{value:.6g}"}
    if math.isfinite(value) and abs(value - round(value)) <= 1e-06:
        aliases.add(str(int(round(value))))
    return [x for x in aliases if x and x != "-0"]


def step_consistency_features(pred: Dict[str, Any]) -> List[float]:
    text = str(pred.get("text", "") or "")
    pred_value = finite_float(pred.get("pred"))
    blocks = STEP_RE.findall(text)
    valid = 0
    invalid = 0
    errors: List[float] = []
    lhs_texts: List[str] = []
    rhs_values: List[float] = []
    for raw in blocks:
        if "=" not in raw:
            invalid += 1
            continue
        lhs, rhs = raw.rsplit("=", 1)
        lhs_texts.append(lhs)
        try:
            lhs_value = safe_eval_arithmetic(lhs)
            rhs_value = float(rhs.strip().replace(",", ""))
            rhs_values.append(rhs_value)
            rel_err = abs(lhs_value - rhs_value) / max(1.0, abs(rhs_value))
            errors.append(min(rel_err, 1000000.0))
            if close_number(lhs_value, rhs_value):
                valid += 1
            else:
                invalid += 1
        except Exception:
            invalid += 1
            errors.append(1000000.0)
    step_count = len(blocks)
    denom = max(1, valid + invalid)
    continuity = 0
    for prev, next_lhs in zip(rhs_values, lhs_texts[1:]):
        compact_lhs = next_lhs.replace(",", "")
        if any((alias in compact_lhs for alias in number_aliases(prev))):
            continuity += 1
    continuity_den = max(1, len(rhs_values) - 1)
    final_matches_pred = bool(rhs_values) and close_number(rhs_values[-1], pred_value)
    nums = [finite_float(x) for x in NUM_RE.findall(text)]
    nums = [x for x in nums if math.isfinite(x)]
    last_number_matches_pred = bool(nums) and close_number(nums[-1], pred_value)
    mean_err = float(np.mean(errors)) if errors else 0.0
    max_err = float(np.max(errors)) if errors else 0.0
    return [
        float(step_count),
        float(valid),
        float(invalid),
        float(valid / denom),
        float(math.log1p(mean_err)),
        float(math.log1p(max_err)),
        float(continuity),
        float(continuity / continuity_den),
        float(final_matches_pred),
        float(last_number_matches_pred),
        float(
            step_count
            / max(1, len([line for line in text.splitlines() if line.strip()]))
        ),
    ]


def rich_vector(item: Dict[str, Any]) -> List[float]:
    out = []
    for key in RICH_KEYS:
        try:
            out.append(float(item.get(key, 0.0)))
        except Exception:
            out.append(0.0)
    return out


def combined_item_features(
    pred: Dict[str, Any], rich: Dict[str, Any], use_rich: bool, use_step: bool
) -> List[float]:
    base = item_features(pred)
    if use_step:
        base += step_consistency_features(pred)
    if use_rich:
        base += rich_vector(rich)
    return base


def combined_pair_features(
    base_pred: Dict[str, Any],
    cand_pred: Dict[str, Any],
    base_rich: Dict[str, Any],
    cand_rich: Dict[str, Any],
    use_rich: bool,
    use_step: bool,
) -> List[float]:
    if not use_rich and (not use_step):
        return pair_features(base_pred, cand_pred)
    bf = combined_item_features(base_pred, base_rich, use_rich, use_step)
    cf = combined_item_features(cand_pred, cand_rich, use_rich, use_step)
    return bf + cf + [c - b for (b, c) in zip(bf, cf)]


def blind_pair_matrix(parts: tuple[list[dict], ...]) -> np.ndarray:
    hp, l2c, hf, cf = parts

    def pred(row: dict) -> dict:
        return {"text": row.get("text", ""), "pred": row.get("pred")}

    def feature(row: dict) -> dict:
        return {k: row[k] for k in RICH_KEYS}

    matrix = np.asarray(
        [
            combined_pair_features(
                pred(h), pred(c), feature(a), feature(b), use_rich=True, use_step=True
            )
            for (h, c, a, b) in zip(hp, l2c, hf, cf)
        ],
        dtype=np.float32,
    )
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Nonfinite or invalid inference feature matrix")
    return matrix


def fit_head(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[Any, dict]:
    unique = np.unique(y)
    if len(unique) == 1:
        constant = float(unique[0])
        return (
            constant,
            {"constant_probability": constant, "reason": "single_class_fit_labels"},
        )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
    )
    model.fit(x, y)
    scale, lr = (model[0], model[1])
    saved = {
        "random_state": seed,
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "classes": lr.classes_.tolist(),
        "n_iter": lr.n_iter_.tolist(),
    }
    return (model, saved)


def probability(head: Any, x: np.ndarray) -> np.ndarray:
    if isinstance(head, float):
        return np.full(len(x), head)
    return head.predict_proba(x)[:, list(head[-1].classes_).index(1)]


def saved_probability(head: dict, x: np.ndarray) -> np.ndarray:
    if "constant_probability" in head:
        return np.full(len(x), head["constant_probability"])
    scaled = x.copy()
    scaled -= np.asarray(head["mean"])
    scaled /= np.asarray(head["scale"])
    return expit(scaled @ np.asarray(head["coef"]) + head["intercept"])


def fit_selector(fit: tuple[list[dict], ...]) -> tuple[tuple[Any, Any], dict]:
    x = blind_pair_matrix(fit)
    h, c = (np.asarray([row["correct"] for row in p], dtype=bool) for p in fit[:2])
    candidate, saved_c = fit_head(x, (c & ~h).astype(np.int64), 17)
    base, saved_h = fit_head(x, (h & ~c).astype(np.int64), 23)
    return (
        (candidate, base),
        {
            "candidate_rescue": saved_c,
            "hp_rescue": saved_h,
            "feature_dimension": x.shape[1],
        },
    )


def scores(heads: tuple[Any, Any], parts: tuple[list[dict], ...]) -> np.ndarray:
    x = blind_pair_matrix(parts)
    return probability(heads[0], x) - probability(heads[1], x)


def frozen_scores(saved: dict, parts: tuple[list[dict], ...]) -> np.ndarray:
    x = blind_pair_matrix(parts)
    return saved_probability(saved["candidate_rescue"], x) - saved_probability(
        saved["hp_rescue"], x
    )
