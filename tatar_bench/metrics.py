from __future__ import annotations

import statistics
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .lid import LidPrediction


def _mean(xs: list[float]) -> float | None:
    return float(statistics.mean(xs)) if xs else None


def _median(xs: list[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def _quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    if len(xs) == 1:
        return float(xs[0])
    ordered = sorted(xs)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1 - frac) + ordered[hi] * frac)


def score_lid_prediction(
    pred: "LidPrediction",
    target_label: str,
    min_confidence: float,
    min_margin: float,
) -> dict[str, Any]:
    if pred.too_short or not pred.labels:
        return {
            "top1": None,
            "p_target": 0.0,
            "target_margin": -1.0,
            "is_target_top1": False,
            "is_confident_target": False,
            "too_short": True,
        }

    probs = dict(zip(pred.labels, pred.probs))
    p_target = float(probs.get(target_label, 0.0))
    max_non_target = max([p for lang, p in probs.items() if lang != target_label] or [0.0])
    margin = p_target - max_non_target
    top1 = pred.labels[0]

    return {
        "top1": top1,
        "p_target": p_target,
        "target_margin": margin,
        "is_target_top1": top1 == target_label,
        "is_confident_target": top1 == target_label
        and p_target >= min_confidence
        and margin >= min_margin,
        "too_short": False,
    }


def aggregate_lid_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scores)
    if n == 0:
        return {
            "count": 0,
            "tat_top1_rate": None,
            "mean_tat_confidence": None,
            "median_tat_confidence": None,
            "p10_tat_confidence": None,
            "confident_tat_rate": None,
            "language_margin": None,
            "p10_language_margin": None,
            "too_short_rate": None,
            "top1_counts": {},
        }

    p_targets = [float(s["p_target"]) for s in scores]
    margins = [float(s["target_margin"]) for s in scores]
    top1_counts: dict[str, int] = {}
    for s in scores:
        top1 = s.get("top1") or "UNKNOWN"
        top1_counts[top1] = top1_counts.get(top1, 0) + 1

    return {
        "count": n,
        "tat_top1_rate": sum(bool(s["is_target_top1"]) for s in scores) / n,
        "mean_tat_confidence": _mean(p_targets),
        "median_tat_confidence": _median(p_targets),
        "p10_tat_confidence": _quantile(p_targets, 0.10),
        "confident_tat_rate": sum(bool(s["is_confident_target"]) for s in scores) / n,
        "language_margin": _mean(margins),
        "p10_language_margin": _quantile(margins, 0.10),
        "too_short_rate": sum(bool(s["too_short"]) for s in scores) / n,
        "top1_counts": dict(sorted(top1_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def corpus_chrfpp(hypotheses: list[str], references: list[str]) -> dict[str, Any]:
    import sacrebleu

    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    score = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2)
    return {
        "score": float(score.score),
        "signature": str(score),
        "count": len(hypotheses),
    }


def aggregate_translation_cleanliness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "enabled": True,
            "count": 0,
            "emoji_rate": None,
            "markdown_rate": None,
            "explanation_marker_rate": None,
            "mean_length_ratio_to_reference": None,
            "median_length_ratio_to_reference": None,
            "p10_length_ratio_to_reference": None,
            "p90_length_ratio_to_reference": None,
        }

    ratios = [
        float(row["length_ratio_to_reference"])
        for row in rows
        if row.get("length_ratio_to_reference") is not None
    ]
    return {
        "enabled": True,
        "count": n,
        "emoji_rate": sum(bool(row.get("has_emoji")) for row in rows) / n,
        "markdown_rate": sum(bool(row.get("has_markdown")) for row in rows) / n,
        "explanation_marker_rate": sum(bool(row.get("has_explanation_marker")) for row in rows)
        / n,
        "mean_length_ratio_to_reference": _mean(ratios),
        "median_length_ratio_to_reference": _median(ratios),
        "p10_length_ratio_to_reference": _quantile(ratios, 0.10),
        "p90_length_ratio_to_reference": _quantile(ratios, 0.90),
    }


def aggregate_judge_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "enabled": True,
            "count": 0,
            "judge_score_mean": None,
            "judge_score_2_rate": None,
            "judge_score_ge1_rate": None,
            "judge_score_0_rate": None,
            "strict_tatar_rate": None,
            "usable_tatar_rate": None,
            "broken_tatar_rate": None,
            "judge_parse_error_rate": None,
            "judge_api_error_rate": None,
            "judge_not_tatar_rate": None,
            "judge_mixed_language_rate": None,
            "judge_major_error_rate": None,
            "judge_repetition_fail_rate": None,
            "hard_fail_reason_counts": {},
            "openlid_confident_but_judge_zero_rate": None,
        }

    parse_errors = [row for row in rows if bool(row.get("parse_error"))]
    api_errors = [row for row in rows if row.get("api_error")]
    judged = [row for row in rows if isinstance(row.get("result"), dict)]
    scores = [int(row["result"]["score"]) for row in judged]
    zero_rows = [row for row in judged if int(row["result"]["score"]) == 0]

    reason_counts: dict[str, int] = {}
    for row in judged:
        reason = row["result"].get("hard_fail_reason") or "none"
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    openlid_confident_rows = [
        row
        for row in rows
        if bool((row.get("lid_full_score") or {}).get("is_confident_target"))
        and isinstance(row.get("result"), dict)
    ]
    openlid_confident_but_zero = [
        row for row in openlid_confident_rows if int(row["result"]["score"]) == 0
    ]

    return {
        "enabled": True,
        "count": n,
        "judged_count": len(judged),
        "judge_score_mean": _mean([float(score) for score in scores]),
        "judge_score_2_rate": sum(score == 2 for score in scores) / len(scores) if scores else None,
        "judge_score_ge1_rate": sum(score >= 1 for score in scores) / len(scores)
        if scores
        else None,
        "judge_score_0_rate": sum(score == 0 for score in scores) / len(scores) if scores else None,
        "strict_tatar_rate": sum(score == 2 for score in scores) / len(scores) if scores else None,
        "usable_tatar_rate": sum(score >= 1 for score in scores) / len(scores) if scores else None,
        "broken_tatar_rate": sum(score == 0 for score in scores) / len(scores) if scores else None,
        "judge_parse_error_rate": len(parse_errors) / n,
        "judge_api_error_rate": len(api_errors) / n,
        "judge_not_tatar_rate": sum(
            row["result"].get("hard_fail_reason") == "not_tatar" for row in zero_rows
        )
        / len(judged)
        if judged
        else None,
        "judge_mixed_language_rate": sum(
            row["result"].get("hard_fail_reason") == "mixed_language" for row in zero_rows
        )
        / len(judged)
        if judged
        else None,
        "judge_major_error_rate": sum(bool(row["result"].get("major_errors")) for row in judged)
        / len(judged)
        if judged
        else None,
        "judge_repetition_fail_rate": sum(
            row["result"].get("hard_fail_reason") == "repetition_loop" for row in zero_rows
        )
        / len(judged)
        if judged
        else None,
        "hard_fail_reason_counts": dict(
            sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "openlid_confident_count": len(openlid_confident_rows),
        "openlid_confident_but_judge_zero_rate": len(openlid_confident_but_zero)
        / len(openlid_confident_rows)
        if openlid_confident_rows
        else None,
    }


def safe_accuracy(correct_flags: list[bool]) -> float | None:
    if not correct_flags:
        return None
    return sum(correct_flags) / len(correct_flags)
