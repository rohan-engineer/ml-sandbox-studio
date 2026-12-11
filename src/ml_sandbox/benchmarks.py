"""Reproducible numerical experiments backing the ML-Sandbox-Studio interactive browser app."""

from __future__ import annotations

import math
import numpy as np


def _ravine_loss(x: float, y: float) -> float:
    return 0.08 * (x ** 2) + 4.0 * (y ** 2)


def _ravine_grad(x: float, y: float) -> tuple[float, float]:
    return 0.16 * x, 8.0 * y


def run_optimizer_ravine(steps: int = 60) -> dict:
    """Compare SGD, Heavy-Ball Momentum, and Adam on an anisotropic narrow ravine."""
    start = (-4.5, 1.8)
    lr = 0.21

    # 1. Vanilla SGD (high curvature causes y-oscillation; step limited to < 0.25)
    x, y = start
    sgd_path = [(x, y)]
    sgd_loss = [_ravine_loss(x, y)]
    for _ in range(steps):
        gx, gy = _ravine_grad(x, y)
        x -= lr * gx
        y -= lr * gy
        sgd_path.append((x, y))
        sgd_loss.append(_ravine_loss(x, y))

    # 2. Momentum (beta = 0.85, dampened lr = 0.14)
    x, y = start
    vx, vy = 0.0, 0.0
    mom_path = [(x, y)]
    mom_loss = [_ravine_loss(x, y)]
    for _ in range(steps):
        gx, gy = _ravine_grad(x, y)
        vx = 0.85 * vx + 0.14 * gx
        vy = 0.85 * vy + 0.14 * gy
        x -= vx
        y -= vy
        mom_path.append((x, y))
        mom_loss.append(_ravine_loss(x, y))

    # 3. Adam (per-coordinate adaptive scaling)
    x, y = start
    mx, my = 0.0, 0.0
    sx, sy = 0.0, 0.0
    b1, b2, eps, adam_lr = 0.9, 0.999, 1e-8, 0.35
    adam_path = [(x, y)]
    adam_loss = [_ravine_loss(x, y)]
    for t in range(1, steps + 1):
        gx, gy = _ravine_grad(x, y)
        mx = b1 * mx + (1.0 - b1) * gx
        my = b1 * my + (1.0 - b1) * gy
        sx = b2 * sx + (1.0 - b2) * (gx ** 2)
        sy = b2 * sy + (1.0 - b2) * (gy ** 2)
        mx_hat = mx / (1.0 - b1 ** t)
        my_hat = my / (1.0 - b1 ** t)
        sx_hat = sx / (1.0 - b2 ** t)
        sy_hat = sy / (1.0 - b2 ** t)
        x -= adam_lr * mx_hat / (math.sqrt(sx_hat) + eps)
        y -= adam_lr * my_hat / (math.sqrt(sy_hat) + eps)
        adam_path.append((x, y))
        adam_loss.append(_ravine_loss(x, y))

    return {
        "steps": steps,
        "sgd_final_loss": round(sgd_loss[-1], 5),
        "momentum_final_loss": round(mom_loss[-1], 5),
        "adam_final_loss": round(adam_loss[-1], 5),
        "sgd_losses": [round(v, 5) for v in sgd_loss],
        "momentum_losses": [round(v, 5) for v in mom_loss],
        "adam_losses": [round(v, 5) for v in adam_loss],
        "sgd_path": [[round(px, 4), round(py, 4)] for px, py in sgd_path],
        "momentum_path": [[round(px, 4), round(py, 4)] for px, py in mom_path],
        "adam_path": [[round(px, 4), round(py, 4)] for px, py in adam_path],
    }


def run_imbalance_trap(n_samples: int = 1000, pos_rate: float = 0.05, seed: int = 42) -> dict:
    """Measure Accuracy vs Recall/F1 across thresholds on 5% rare-event calibrated scores."""
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_samples * pos_rate))
    n_neg = n_samples - n_pos

    neg_scores = np.clip(rng.beta(1.8, 12.0, size=n_neg), 0.01, 0.98)
    pos_scores = np.clip(rng.beta(3.2, 4.8, size=n_pos), 0.02, 0.99)
    y_true = np.concatenate([np.zeros(n_neg, dtype=int), np.ones(n_pos, dtype=int)])
    y_prob = np.concatenate([neg_scores, pos_scores])

    thresholds = [0.50, 0.35, 0.25]
    out = {}
    for th in thresholds:
        pred = (y_prob >= th).astype(int)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        acc = float(np.mean(pred == y_true))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        out[f"{th:.2f}"] = {
            "threshold": th,
            "accuracy_pct": round(100.0 * acc, 2),
            "precision_pct": round(100.0 * prec, 2),
            "recall_pct": round(100.0 * rec, 2),
            "f1": round(f1, 3),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "n_samples": n_samples,
        "positive_rate_pct": round(100.0 * pos_rate, 1),
        "baseline_majority_acc_pct": round(100.0 * (1.0 - pos_rate), 1),
        "thresholds": out,
    }


def _poly_features(x: np.ndarray, degree: int) -> np.ndarray:
    cols = [x ** p for p in range(degree + 1)]
    return np.column_stack(cols)


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    n_feat = X.shape[1]
    reg = alpha * np.eye(n_feat)
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def run_overfitting_curve(seed: int = 7) -> dict:
    """Measure Train vs Test RMSE across polynomial degrees with and without L2 Ridge."""
    rng = np.random.default_rng(seed)
    n_train, n_test = 14, 80
    x_tr = np.linspace(-1.0, 1.0, n_train)
    y_tr = np.sin(1.4 * np.pi * x_tr) + rng.normal(0.0, 0.35, size=n_train)
    x_te = np.linspace(-1.0, 1.0, n_test)
    y_te = np.sin(1.4 * np.pi * x_te) + rng.normal(0.0, 0.35, size=n_test)

    degrees = [1, 3, 5, 7, 9, 11]
    rows = []
    for deg in degrees:
        X_tr = _poly_features(x_tr, deg)
        X_te = _poly_features(x_te, deg)

        w_unreg = _fit_ridge(X_tr, y_tr, alpha=1e-10)
        tr_rmse = float(np.sqrt(np.mean((X_tr @ w_unreg - y_tr) ** 2)))
        te_rmse = float(np.sqrt(np.mean((X_te @ w_unreg - y_te) ** 2)))

        w_ridge = _fit_ridge(X_tr, y_tr, alpha=0.05)
        tr_ridge = float(np.sqrt(np.mean((X_tr @ w_ridge - y_tr) ** 2)))
        te_ridge = float(np.sqrt(np.mean((X_te @ w_ridge - y_te) ** 2)))

        rows.append(
            {
                "degree": deg,
                "unreg_train_rmse": round(tr_rmse, 4),
                "unreg_test_rmse": round(te_rmse, 4),
                "ridge_train_rmse": round(tr_ridge, 4),
                "ridge_test_rmse": round(te_ridge, 4),
            }
        )

    return {"degrees": rows}


def run_all_benchmarks() -> dict:
    return {
        "optimizer_ravine": run_optimizer_ravine(),
        "imbalance_trap": run_imbalance_trap(),
        "overfitting_curve": run_overfitting_curve(),
    }
