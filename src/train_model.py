"""
Random Forest training script for SignBridge.

Supports configurable dataset/model paths, reproducible random seeds,
both 42-feature (base) and 66-feature (extended) modes, and session/block-aware
validation alongside traditional stratified random splitting.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

try:
    from src.dataset import (
        DEFAULT_DATA_DIR,
        DEFAULT_MODEL_PATH,
        PROJECT_ROOT,
        compute_extended_features_from_base42,
        load_data,
        mirror_base_features,
    )
    from src.fuzzy_engine import DECISION_ACCEPT, DECISION_REJECT, DECISION_WAIT, FuzzyGestureEngine, StabilityTracker
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset import (
        DEFAULT_DATA_DIR,
        DEFAULT_MODEL_PATH,
        PROJECT_ROOT,
        compute_extended_features_from_base42,
        load_data,
        mirror_base_features,
    )
    from fuzzy_engine import DECISION_ACCEPT, DECISION_REJECT, DECISION_WAIT, FuzzyGestureEngine, StabilityTracker


def _augment_with_mirrors(x_arr: np.ndarray, y_arr: np.ndarray, feature_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate training samples with horizontally mirrored coordinates for Left/Right hand invariance."""
    mirrored_base = np.asarray([mirror_base_features(row[:42]) for row in x_arr])
    if feature_mode == "extended":
        x_mir = np.asarray([compute_extended_features_from_base42(r) for r in mirrored_base])
    else:
        x_mir = mirrored_base
    return np.vstack([x_arr, x_mir]), np.concatenate([y_arr, y_arr])


def train_classifier(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    feature_mode: str = "extended",
    split_mode: str = "group",
    n_estimators: int = 300,
    min_samples_leaf: int = 1,
    random_state: int = 42,
    mirror_augment: bool = True,
    save_model: bool = True,
) -> Dict[str, Any]:
    print(f"Loading data from {data_dir} (feature_mode={feature_mode})...")
    data, labels, groups = load_data(data_dir=data_dir, feature_mode=feature_mode, return_groups=True)

    if len(data) == 0:
        raise RuntimeError(f"No samples found in {data_dir}. Run collect_data.py first.")

    if split_mode == "group":
        sgkf = StratifiedGroupKFold(n_splits=4)
        train_idx, test_idx = next(sgkf.split(data, labels, groups))
        x_train, x_test = data[train_idx], data[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
    elif split_mode == "random":
        x_train, x_test, y_train, y_test = train_test_split(
            data,
            labels,
            test_size=0.25,
            shuffle=True,
            stratify=labels,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown split_mode: {split_mode!r}. Expected 'group' or 'random'.")

    if mirror_augment:
        x_train_fit, y_train_fit = _augment_with_mirrors(x_train, y_train, feature_mode)
    else:
        x_train_fit, y_train_fit = x_train, y_train

    print(
        f"Training RandomForestClassifier (n_estimators={n_estimators}, features={data.shape[1]}, "
        f"mirror_augment={mirror_augment})..."
    )
    eval_model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    eval_model.fit(x_train_fit, y_train_fit)

    y_predict = eval_model.predict(x_test)
    score = float(accuracy_score(y_test, y_predict))
    report = classification_report(y_test, y_predict, zero_division=0)

    print(f"Validation ({split_mode} split): {score * 100:.2f}% accuracy ({len(y_test)} test samples)")
    print("\nDetailed Classification Report:")
    print(report)

    if mirror_augment:
        x_all_fit, y_all_fit = _augment_with_mirrors(data, labels, feature_mode)
    else:
        x_all_fit, y_all_fit = data, labels

    final_model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    # Fit production artifact on all validated dataset samples after holdout evaluation
    final_model.fit(x_all_fit, y_all_fit)

    if save_model:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": final_model,
            "feature_mode": feature_mode,
            "n_features": int(final_model.n_features_in_),
            "classes": list(final_model.classes_),
            "random_state": random_state,
            "mirror_trained": mirror_augment,
        }
        with open(model_path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Model saved to {model_path}")

    return {
        "accuracy": score,
        "eval_model": eval_model,
        "final_model": final_model,
        "x_test": x_test,
        "y_test": y_test,
        "y_predict": y_predict,
        "feature_mode": feature_mode,
        "split_mode": split_mode,
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "macro_precision": round(float(p_macro), 6),
        "macro_recall": round(float(r_macro), 6),
        "macro_f1": round(float(f1_macro), 6),
        "weighted_precision": round(float(p_wt), 6),
        "weighted_recall": round(float(r_wt), 6),
        "weighted_f1": round(float(f1_wt), 6),
        "confusion_matrix": cm.tolist(),
    }


def _evaluate_cv_system(
    feature_mode: str,
    data_dir: Path,
    n_estimators: int = 200,
    min_samples_leaf: int = 2,
    class_weight: str | None = None,
    mirror_augment: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run 4-fold StratifiedGroupKFold evaluation for raw RF and fuzzy-enhanced RF."""
    X, y, groups = load_data(data_dir=data_dir, feature_mode=feature_mode, return_groups=True)
    class_labels = sorted(np.unique(y).tolist())
    sgkf = StratifiedGroupKFold(n_splits=4)

    oof_true: List[str] = []
    oof_pred: List[str] = []
    oof_conf: List[float] = []
    oof_decisions: List[str] = []
    oof_scores: List[float] = []
    rf_times_ms: List[float] = []
    fuzzy_times_ms: List[float] = []

    fuzzy_engine = FuzzyGestureEngine()

    for train_idx, test_idx in sgkf.split(X, y, groups):
        x_tr_fold, y_tr_fold = (
            _augment_with_mirrors(X[train_idx], y[train_idx], feature_mode)
            if mirror_augment
            else (X[train_idx], y[train_idx])
        )
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=1,
        )
        rf.fit(x_tr_fold, y_tr_fold)

        # Process test blocks sequentially to simulate temporal frame stream per recording block
        tracker = StabilityTracker(window_size=8)
        prev_group = None
        for idx in test_idx:
            if prev_group is not None and groups[idx] != prev_group:
                # Reset temporal tracker at class/session boundary in offline stream
                tracker.reset()
            prev_group = groups[idx]

            t0 = time.perf_counter()
            probs = rf.predict_proba(X[idx].reshape(1, -1))[0]
            t_rf = (time.perf_counter() - t0) * 1000.0
            rf_times_ms.append(t_rf)

            best_i = int(np.argmax(probs))
            pred_label = str(rf.classes_[best_i])
            conf = float(probs[best_i])

            t1 = time.perf_counter()
            stab = tracker.update(pred_label)
            f_eval = fuzzy_engine.evaluate(conf, stab)
            t_fz = (time.perf_counter() - t1) * 1000.0
            fuzzy_times_ms.append(t_fz)

            oof_true.append(str(y[idx]))
            oof_pred.append(pred_label)
            oof_conf.append(conf)
            oof_decisions.append(f_eval.decision)
            oof_scores.append(f_eval.reliability_score)

    y_true_arr = np.asarray(oof_true)
    y_pred_arr = np.asarray(oof_pred)
    dec_arr = np.asarray(oof_decisions)

    raw_metrics = _compute_metrics(y_true_arr, y_pred_arr, class_labels)

    accepted_mask = dec_arr == DECISION_ACCEPT
    fuzzy_accepted_metrics = _compute_metrics(
        y_true_arr[accepted_mask], y_pred_arr[accepted_mask], class_labels
    )

    # Also measure naive shuffled split for comparison
    x_tr, x_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, shuffle=True, stratify=y, random_state=random_state
    )
    rf_rand = RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=1
    )
    rf_rand.fit(x_tr, y_tr)
    naive_acc = float(accuracy_score(y_te, rf_rand.predict(x_te)))

    # Noise robustness test on held-out fold 0: inject Gaussian landmark jitter
    train_idx0, test_idx0 = next(sgkf.split(X, y, groups))
    x_tr0, y_tr0 = (
        _augment_with_mirrors(X[train_idx0], y[train_idx0], feature_mode)
        if mirror_augment
        else (X[train_idx0], y[train_idx0])
    )
    rf0 = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=1,
    )
    rf0.fit(x_tr0, y_tr0)
    X_base, _, _ = load_data(data_dir=data_dir, feature_mode="base", return_groups=True)
    rng = np.random.default_rng(random_state)
    noisy_results = {}
    for sigma in (0.03, 0.06, 0.10):
        noisy_base = np.clip(X_base[test_idx0] + rng.normal(0.0, sigma, size=X_base[test_idx0].shape), 0.0, 1.0)
        if feature_mode == "extended":
            x_noisy = np.asarray([compute_extended_features_from_base42(row) for row in noisy_base])
        else:
            x_noisy = noisy_base
        probs_n = rf0.predict_proba(x_noisy)
        preds_n = rf0.classes_[np.argmax(probs_n, axis=1)]
        confs_n = np.max(probs_n, axis=1)

        tracker_n = StabilityTracker(window_size=8)
        decs_n = []
        for p_lbl, c_val in zip(preds_n, confs_n):
            st_val = tracker_n.update(str(p_lbl))
            decs_n.append(fuzzy_engine.evaluate(float(c_val), st_val).decision)
        decs_n_arr = np.asarray(decs_n)
        acc_mask_n = decs_n_arr == DECISION_ACCEPT
        raw_acc_n = float(accuracy_score(y[test_idx0], preds_n))
        fuzzy_acc_n = float(accuracy_score(y[test_idx0][acc_mask_n], preds_n[acc_mask_n])) if acc_mask_n.any() else None
        noisy_results[f"sigma_{sigma:.2f}"] = {
            "raw_accuracy": round(raw_acc_n, 4),
            "fuzzy_accepted_accuracy": round(fuzzy_acc_n, 4) if fuzzy_acc_n is not None else None,
            "accepted_rate": round(float(acc_mask_n.mean()), 4),
            "wait_rate": round(float((decs_n_arr == DECISION_WAIT).mean()), 4),
            "rejected_rate": round(float((decs_n_arr == DECISION_REJECT).mean()), 4),
        }

    return {
        "feature_mode": feature_mode,
        "n_features": int(X.shape[1]),
        "classes": class_labels,
        "naive_random_split_accuracy": round(naive_acc, 6),
        "raw_rf_group_cv": raw_metrics,
        "fuzzy_enhanced_group_cv": {
            **fuzzy_accepted_metrics,
            "coverage_accepted_pct": round(float(accepted_mask.mean() * 100.0), 2),
            "wait_pct": round(float((dec_arr == DECISION_WAIT).mean() * 100.0), 2),
            "reject_pct": round(float((dec_arr == DECISION_REJECT).mean() * 100.0), 2),
            "mean_reliability_accepted": round(float(np.mean(np.asarray(oof_scores)[accepted_mask])), 2),
        },
        "noise_robustness_fold0": noisy_results,
        "latency_ms": {
            "rf_mean": round(float(np.mean(rf_times_ms)), 3),
            "rf_p95": round(float(np.percentile(rf_times_ms, 95)), 3),
            "fuzzy_mean": round(float(np.mean(fuzzy_times_ms)), 3),
            "fuzzy_p95": round(float(np.percentile(fuzzy_times_ms, 95)), 3),
            "combined_mean": round(float(np.mean(np.asarray(rf_times_ms) + np.asarray(fuzzy_times_ms))), 3),
        },
    }


def _plot_confusion_matrices(
    base_cm: np.ndarray,
    ext_cm: np.ndarray,
    labels: List[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=150)

    for ax, cm, title in [
        (axes[0], base_cm, "Baseline RF (42 Features) - 4-Fold Block CV"),
        (axes[1], ext_cm, "Extended RF (70 Features) - 4-Fold Block CV"),
    ]:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Sample Count")
    fig.suptitle("SignBridge Confusion Matrices (Session/Block-Aware Out-of-Fold Evaluation)", fontsize=13, fontweight="bold")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_full_evaluation(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = PROJECT_ROOT / "results",
) -> Dict[str, Any]:
    """Generate genuine evaluation metrics and confusion matrix plot in `results/`."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Running 4-fold StratifiedGroupKFold evaluation for Baseline (42) and Extended (70) models...")
    base_res = _evaluate_cv_system("base", data_dir=data_dir)
    ext_res = _evaluate_cv_system(
        "extended",
        data_dir=data_dir,
        n_estimators=300,
        min_samples_leaf=1,
        class_weight="balanced",
        mirror_augment=True,
    )

    cm_path = results_dir / "confusion_matrix.png"
    _plot_confusion_matrices(
        np.asarray(base_res["raw_rf_group_cv"]["confusion_matrix"]),
        np.asarray(ext_res["raw_rf_group_cv"]["confusion_matrix"]),
        base_res["classes"],
        cm_path,
    )

    summary = {
        "evaluation_protocol": "4-fold StratifiedGroupKFold over contiguous intra-class recording blocks (prevents adjacent-frame data leakage)",
        "dataset_dir": str(Path(data_dir).name),
        "total_samples": base_res["raw_rf_group_cv"]["samples"],
        "num_classes": len(base_res["classes"]),
        "classes": base_res["classes"],
        "baseline_42_features": base_res,
        "extended_70_features": ext_res,
    }

    json_path = results_dir / "evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved evaluation metrics to {json_path}")
    print(f"Saved confusion matrix plot to {cm_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest gesture classifier for SignBridge.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with *.pickle files.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Output model pickle path.")
    parser.add_argument("--feature-mode", choices=["base", "extended"], default="extended")
    parser.add_argument("--split-mode", choices=["group", "random"], default="group")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--no-save", action="store_true", help="Evaluate without overwriting model file.")
    parser.add_argument("--evaluate", action="store_true", help="Run full benchmark and write results/ files.")
    args = parser.parse_args()

    try:
        if args.evaluate:
            run_full_evaluation(data_dir=args.data_dir)
            return

        train_classifier(
            data_dir=args.data_dir,
            model_path=args.model_path,
            feature_mode=args.feature_mode,
            split_mode=args.split_mode,
            n_estimators=args.n_estimators,
            save_model=not args.no_save,
        )
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
