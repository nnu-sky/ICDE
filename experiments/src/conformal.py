"""Conformal/reference p-value helpers."""

from __future__ import annotations

import numpy as np


def conformal_p_values(calibration_scores: np.ndarray, query_scores: np.ndarray) -> np.ndarray:
    """Compute upper-tail conformal p-values.

    Scores must be oriented so larger values are more abnormal:
    p_i = (1 + #{calibration score >= query score}) / (n + 1).
    """

    calibration_scores = np.asarray(calibration_scores, dtype=np.float64)
    query_scores = np.asarray(query_scores, dtype=np.float64)
    if calibration_scores.ndim != 1 or query_scores.ndim != 1:
        raise ValueError("calibration_scores and query_scores must be one-dimensional")
    if len(calibration_scores) == 0:
        raise ValueError("calibration_scores must be non-empty")

    sorted_calibration = np.sort(calibration_scores)
    lower_count = np.searchsorted(sorted_calibration, query_scores, side="left")
    upper_tail_count = len(sorted_calibration) - lower_count
    return (1.0 + upper_tail_count) / (len(sorted_calibration) + 1.0)


def tail_flags(p_values: np.ndarray, tau: float) -> np.ndarray:
    return np.asarray(p_values) <= tau

