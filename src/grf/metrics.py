"""ADD and empirical ADD-AUC without filtering failed predictions."""
from __future__ import annotations

import numpy as np


def add_errors(predicted, ground_truth):
    predicted, ground_truth = np.asarray(predicted, np.float64), np.asarray(ground_truth, np.float64)
    if predicted.shape != ground_truth.shape or predicted.ndim != 3 or predicted.shape[-1] != 3 or min(predicted.shape[:2]) == 0:
        raise ValueError("Expected matching nonempty keypoint arrays [N,K,3], in metres")
    if not np.isfinite(ground_truth).all() or np.isnan(predicted).any():
        raise ValueError("Ground truth must be finite and predictions must not contain NaN")
    return np.linalg.norm(predicted - ground_truth, axis=-1).mean(-1)


def add_auc(errors, threshold_m=.1, method="grid", step_m=.00001):
    errors = np.asarray(errors, np.float64)
    if errors.ndim != 1 or len(errors) == 0 or np.isnan(errors).any() or (errors < 0).any():
        raise ValueError("ADD errors must be a nonempty nonnegative vector without NaN")
    if threshold_m <= 0 or step_m <= 0:
        raise ValueError("Threshold and grid step must be positive")
    if method == "exact":
        return float(np.clip(1. - errors / threshold_m, 0., 1.).mean() * 100.)
    if method != "grid":
        raise ValueError("method must be 'grid' or 'exact'")
    thresholds = np.arange(0., threshold_m, step_m)
    cdf = np.searchsorted(np.sort(errors), thresholds, side="right") / len(errors)
    return float(np.trapz(cdf, dx=step_m) / threshold_m * 100.)


def summarize_errors(errors, threshold_m=.1, method="grid"):
    errors = np.asarray(errors, np.float64)
    auc = add_auc(errors, threshold_m, method)
    mean, median = float(np.mean(errors) * 1000.), float(np.median(errors) * 1000.)
    return {"frames": len(errors), "add_auc_percent": auc,
            "mean_add_mm": mean if np.isfinite(mean) else None,
            "median_add_mm": median if np.isfinite(median) else None,
            "infinite_error_frames": int(np.isinf(errors).sum()),
            "threshold_m": threshold_m, "auc_method": method}
