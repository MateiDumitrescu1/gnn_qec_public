"""Evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import average_precision_score, roc_auc_score


def normalize_observable_array(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs)
    if obs.ndim == 2:
        return obs[:, 0]
    return obs.reshape(-1)


def normalize_prediction_array(pred: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred)
    if pred.ndim == 2:
        return pred[:, 0]
    return pred.reshape(-1)


def logical_failure_probability(pred: np.ndarray, obs: np.ndarray) -> float:
    pred0 = normalize_prediction_array(pred).astype(np.uint8)
    y = normalize_observable_array(obs).astype(np.uint8)
    if pred0.shape[0] != y.shape[0]:
        raise ValueError(f"Prediction length {pred0.shape[0]} != label length {y.shape[0]}")
    return float(np.mean(pred0 != y))


def logical_fidelity(p_l: float) -> float:
    return float(1.0 - 2.0 * p_l)


def binary_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.uint8).reshape(-1)
    preds = (probs > threshold).astype(np.uint8)
    p_l = float(np.mean(preds != labels))
    metrics = {
        "p_L": p_l,
        "accuracy": float(1.0 - p_l),
        "F_L": logical_fidelity(p_l),
        "label_positive_rate": float(np.mean(labels)),
        "pred_positive_rate": float(np.mean(preds)),
        "prob_mean": float(np.mean(probs)),
        "prob_min": float(np.min(probs)),
        "prob_max": float(np.max(probs)),
    }
    if np.unique(labels).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, probs))
        metrics["pr_auc"] = float(average_precision_score(labels, probs))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    thresholds = np.unique(probs)
    if thresholds.size > 2000:
        thresholds = np.quantile(probs, np.linspace(0.0, 1.0, 2000))
    best_threshold = float(threshold)
    best_p_l = p_l
    for candidate in thresholds:
        candidate_pred = (probs > candidate).astype(np.uint8)
        candidate_p_l = float(np.mean(candidate_pred != labels))
        if candidate_p_l < best_p_l:
            best_p_l = candidate_p_l
            best_threshold = float(candidate)
    metrics["best_threshold"] = best_threshold
    metrics["best_threshold_p_L"] = best_p_l
    metrics["best_threshold_accuracy"] = float(1.0 - best_p_l)
    return metrics


def _fidelity_decay(rounds: np.ndarray, epsilon_l: float, r0: float) -> np.ndarray:
    return np.power(1.0 - 2.0 * epsilon_l, rounds - r0)


def fit_epsilon_l(rounds: np.ndarray, p_l: np.ndarray) -> dict[str, float]:
    """Fit F_L(r) = (1 - 2 epsilon_L)^(r-r0)."""
    rounds = np.asarray(rounds, dtype=float)
    fidelities = 1.0 - 2.0 * np.asarray(p_l, dtype=float)
    if rounds.size < 3:
        raise ValueError("Need at least three round counts to fit epsilon_L")
    popt, pcov = curve_fit(
        _fidelity_decay,
        rounds,
        fidelities,
        p0=(0.002, 0.0),
        bounds=([0.0, -100.0], [0.5, 100.0]),
        maxfev=10000,
    )
    err = float(np.sqrt(np.diag(pcov))[0]) if pcov.size else float("nan")
    return {"epsilon_L": float(popt[0]), "r0": float(popt[1]), "epsilon_L_std": err}
