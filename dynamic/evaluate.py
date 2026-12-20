"""
Evaluation script for Dynamic ISL Gesture Recognition (DTW + Fuzzy Decision Layer).

Splits recorded `.npz` sequences into separate training templates and held-out
test recordings (never evaluating a recording against itself).
Also supports Leave-One-Out (`--loo`) when per-class sample counts are small.
Never fabricates accuracy results if no recordings exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamic.dtw_engine import DEFAULT_DTW_CONFIG_PATH, DEFAULT_DYNAMIC_DATA_DIR, DTWMatcher, DynamicTemplate
from dynamic.landmark_features import SequenceQuality, compute_sequence_quality
from src.fuzzy_engine import DYNAMIC_ACCEPT, DYNAMIC_REJECT, DYNAMIC_RETRY, DynamicFuzzyEngine


DEFAULT_DYNAMIC_RESULTS_PATH = PROJECT_ROOT / "results" / "dynamic_evaluation.json"


def _load_recording_quality(npz_path: Path, features: np.ndarray) -> SequenceQuality:
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            if "landmarks" in z and "valid_mask" in z:
                return compute_sequence_quality(z["landmarks"], z["valid_mask"])
            if "quality_score" in z:
                q = float(z["quality_score"])
                return SequenceQuality(len(features), len(features), 0.0, 0, 0.05, q)
    except Exception:
        pass
    return SequenceQuality(len(features), len(features), 0.0, 0, 0.05, 1.0)


def _split_train_test_templates(
    templates: List[DynamicTemplate],
    test_ratio: float = 0.4,
) -> Tuple[List[DynamicTemplate], List[DynamicTemplate]]:
    """
    Deterministically partition each class's recordings into disjoint
    training templates and held-out test recordings.
    """
    by_class: Dict[str, List[DynamicTemplate]] = {}
    for tmpl in templates:
        by_class.setdefault(tmpl.label, []).append(tmpl)

    train_set: List[DynamicTemplate] = []
    test_set: List[DynamicTemplate] = []

    for label in sorted(by_class):
        items = sorted(by_class[label], key=lambda t: t.filepath.name)
        n = len(items)
        if n < 2:
            # Cannot form a held-out test recording if only 1 sample exists
            train_set.extend(items)
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_test = min(n_test, n - 1)  # Always keep >= 1 training template
        train_set.extend(items[: n - n_test])
        test_set.extend(items[n - n_test :])

    return train_set, test_set


def evaluate_dynamic_system(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    config_path: Path = DEFAULT_DTW_CONFIG_PATH,
    results_path: Path = DEFAULT_DYNAMIC_RESULTS_PATH,
    use_loo: bool = False,
    calibrate: bool = True,
    save_results: bool = True,
) -> Dict[str, Any]:
    """Evaluate DTW + Fuzzy dynamic ISL recognition on genuine held-out recordings."""
    matcher = DTWMatcher(data_dir=data_dir, config_path=config_path)
    counts = matcher.template_counts()

    if not matcher.templates:
        msg = f"No dynamic ISL recordings found in '{data_dir}'. Collect sequences first using dynamic/collect_sequences.py."
        print(msg)
        return {"status": "no_data", "message": msg, "samples_per_sign": {}}

    eligible_classes = {lbl: c for lbl, c in counts.items() if c >= 2}
    if not eligible_classes:
        msg = (
            f"Found recordings {counts}, but each sign needs at least 2 recordings "
            "to separate training templates from held-out test recordings."
        )
        print(msg)
        return {"status": "insufficient_data", "message": msg, "samples_per_sign": counts}

    fuzzy = DynamicFuzzyEngine()

    if use_loo:
        eval_matcher = matcher
        if calibrate:
            cal_info = eval_matcher.calibrate_threshold(save_config=False)
        else:
            cal_info = {"rejection_threshold": eval_matcher.rejection_threshold}
        test_items = [t for t in matcher.templates if t.label in eligible_classes]
        protocol = "Leave-One-Out over recorded sequences (excluding queried file from template pool)"
    else:
        train_templates, test_items = _split_train_test_templates(matcher.templates, test_ratio=0.4)
        eval_matcher = DTWMatcher(data_dir=data_dir, config_path=config_path)
        eval_matcher.templates = train_templates
        if calibrate:
            cal_info = eval_matcher.calibrate_threshold(save_config=False)
        else:
            cal_info = {"rejection_threshold": eval_matcher.rejection_threshold}
        protocol = "Disjoint per-class train templates / held-out test recordings (~60/40 split)"

    raw_correct = 0
    raw_incorrect = 0
    raw_unknown = 0
    fuzzy_correct = 0
    fuzzy_incorrect = 0
    fuzzy_retry = 0
    fuzzy_reject = 0
    times_ms: List[float] = []
    per_sample_records: List[Dict[str, Any]] = []

    import time

    for test_tmpl in test_items:
        quality = _load_recording_quality(test_tmpl.filepath, test_tmpl.features)
        t0 = time.perf_counter()
        dtw_res = eval_matcher.match(
            test_tmpl.features,
            exclude_filepath=test_tmpl.filepath if use_loo else None,
        )
        f_eval = fuzzy.evaluate(
            dtw_distance=dtw_res.best_distance,
            threshold=dtw_res.threshold,
            margin=dtw_res.margin,
            sequence_quality=quality.quality_score,
            has_runner_up=(dtw_res.second_best_label is not None),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)

        # Raw thresholded DTW accounting
        if dtw_res.matched_label == "UNKNOWN":
            raw_unknown += 1
        elif dtw_res.matched_label == test_tmpl.label:
            raw_correct += 1
        else:
            raw_incorrect += 1

        # Fuzzy-gated accounting
        if f_eval.decision == DYNAMIC_ACCEPT and dtw_res.matched_label != "UNKNOWN":
            if dtw_res.best_label == test_tmpl.label:
                fuzzy_correct += 1
            else:
                fuzzy_incorrect += 1
        elif f_eval.decision == DYNAMIC_RETRY:
            fuzzy_retry += 1
        else:
            fuzzy_reject += 1

        per_sample_records.append(
            {
                "file": test_tmpl.filepath.name,
                "true_label": test_tmpl.label,
                "dtw_matched": dtw_res.matched_label,
                "dtw_best": dtw_res.best_label,
                "dtw_distance": round(dtw_res.best_distance, 4),
                "margin": round(dtw_res.margin, 4),
                "quality": round(quality.quality_score, 3),
                "fuzzy_decision": f_eval.decision,
                "fuzzy_score": round(f_eval.decision_score, 2),
                "time_ms": round(elapsed_ms, 3),
            }
        )

    total_test = len(test_items)
    fuzzy_accepted_total = fuzzy_correct + fuzzy_incorrect
    summary: Dict[str, Any] = {
        "status": "evaluated",
        "protocol": protocol,
        "samples_per_sign": counts,
        "held_out_test_samples": total_test,
        "calibrated_threshold": cal_info.get("rejection_threshold", eval_matcher.rejection_threshold),
        "raw_dtw": {
            "correct": raw_correct,
            "incorrect": raw_incorrect,
            "unknown_rejected": raw_unknown,
            "overall_accuracy": round(raw_correct / float(total_test), 4),
        },
        "fuzzy_dtw": {
            "correct": fuzzy_correct,
            "incorrect": fuzzy_incorrect,
            "retry": fuzzy_retry,
            "rejected": fuzzy_reject,
            "unknown_or_retry_total": fuzzy_retry + fuzzy_reject,
            "accepted_accuracy": round(fuzzy_correct / float(fuzzy_accepted_total), 4) if fuzzy_accepted_total else 0.0,
            "overall_accuracy": round(fuzzy_correct / float(total_test), 4),
        },
        "avg_recognition_time_ms": round(float(np.mean(times_ms)), 3) if times_ms else 0.0,
        "details": per_sample_records,
    }

    print("\n=== Dynamic ISL Evaluation Results ===")
    print(f"Protocol: {protocol}")
    print(f"Samples per sign: {counts} | Held-out test recordings: {total_test}")
    print(f"Threshold: {summary['calibrated_threshold']}")
    print(
        f"Raw DTW   -> Correct: {raw_correct}, Incorrect: {raw_incorrect}, "
        f"Unknown: {raw_unknown}, Accuracy: {summary['raw_dtw']['overall_accuracy'] * 100:.2f}%"
    )
    print(
        f"Fuzzy+DTW -> Correct: {fuzzy_correct}, Incorrect: {fuzzy_incorrect}, "
        f"Retry: {fuzzy_retry}, Reject: {fuzzy_reject}, "
        f"Overall Acc: {summary['fuzzy_dtw']['overall_accuracy'] * 100:.2f}%, "
        f"Accepted Acc: {summary['fuzzy_dtw']['accepted_accuracy'] * 100:.2f}%"
    )
    print(f"Average recognition time: {summary['avg_recognition_time_ms']:.3f} ms")

    if save_results:
        results_path = Path(results_path)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved dynamic evaluation report to {results_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Dynamic ISL DTW + Fuzzy Recognition.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DYNAMIC_DATA_DIR)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_DTW_CONFIG_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_DYNAMIC_RESULTS_PATH)
    parser.add_argument("--loo", action="store_true", help="Use Leave-One-Out instead of 60/40 holdout split")
    parser.add_argument("--no-calibrate", action="store_true", help="Use existing threshold without calibrating")
    args = parser.parse_args()

    evaluate_dynamic_system(
        data_dir=args.data_dir,
        config_path=args.config_path,
        results_path=args.results_path,
        use_loo=args.loo,
        calibrate=not args.no_calibrate,
    )


if __name__ == "__main__":
    main()
