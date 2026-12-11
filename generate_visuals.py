"""Generate verified benchmarks JSON, multi-panel plots, and social preview for ML-Sandbox-Studio."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ml_sandbox.benchmarks import run_all_benchmarks  # noqa: E402

ASSETS = ROOT / "assets"
REPORTS = ROOT / "reports"

BG = "#0B1120"
PANEL = "#111A2E"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#22304D"
CYAN = "#38BDF8"
EMERALD = "#10B981"
ROSE = "#F43F5E"
AMBER = "#F59E0B"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9.5)
    ax.grid(color=GRID, linestyle="--", linewidth=0.8, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_three_traps(res: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.8), facecolor=BG)
    for ax in (ax1, ax2, ax3):
        _style_ax(ax)

    # Panel 1: Optimizer Ravine Trajectories
    opt = res["optimizer_ravine"]
    gx = np.linspace(-5.0, 1.0, 120)
    gy = np.linspace(-2.2, 2.2, 120)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = 0.08 * XX**2 + 4.0 * YY**2
    ax1.contour(XX, YY, ZZ, levels=[0.2, 0.8, 2.0, 4.5, 8.0, 13.0], colors=GRID, linewidths=1.0)
    for key, label, col, ls in [
        ("sgd_path", "SGD (oscillates)", ROSE, "-"),
        ("momentum_path", "Momentum", AMBER, "--"),
        ("adam_path", "Adam", EMERALD, "-"),
    ]:
        pts = np.array(opt[key])
        ax1.plot(pts[:, 0], pts[:, 1], ls, color=col, linewidth=2.1, label=label)
    ax1.scatter([0], [0], color=CYAN, s=90, marker="*", zorder=5, label="Optimum (0,0)")
    ax1.set_xlim(-5.0, 1.0)
    ax1.set_ylim(-2.1, 2.1)
    ax1.set_title("1. Narrow Ravine Optimizers", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="lower left")

    # Panel 2: Imbalance Threshold Tradeoff
    imb = res["imbalance_trap"]["thresholds"]
    th_keys = ["0.50", "0.35", "0.25"]
    x = np.arange(len(th_keys))
    w = 0.25
    acc = [imb[k]["accuracy_pct"] for k in th_keys]
    rec = [imb[k]["recall_pct"] for k in th_keys]
    prec = [imb[k]["precision_pct"] for k in th_keys]
    ax2.bar(x - w, acc, width=w, color=CYAN, label="Accuracy %")
    ax2.bar(x, rec, width=w, color=EMERALD, label="Recall %")
    ax2.bar(x + w, prec, width=w, color=AMBER, label="Precision %")
    ax2.set_xticks(x, [f"th={k}" for k in th_keys])
    ax2.set_ylim(0, 112)
    ax2.set_title("2. 5% Rare-Event Threshold Trap", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper right")

    # Panel 3: Polynomial Overfitting vs Ridge
    ov = res["overfitting_curve"]["degrees"]
    degs = [r["degree"] for r in ov]
    unreg_tr = [r["unreg_train_rmse"] for r in ov]
    unreg_te = [r["unreg_test_rmse"] for r in ov]
    ridge_te = [r["ridge_test_rmse"] for r in ov]
    ax3.plot(degs, unreg_tr, "--o", color=CYAN, linewidth=2.0, label="Train RMSE (Unreg)")
    ax3.plot(degs, unreg_te, "-o", color=ROSE, linewidth=2.4, label="Test RMSE (Unreg)")
    ax3.plot(degs, ridge_te, "-D", color=EMERALD, linewidth=2.4, label="Test RMSE (L2 Ridge)")
    ax3.set_xticks(degs)
    ax3.set_xlabel("Polynomial Degree", color=TEXT, fontsize=10)
    ax3.set_ylabel("RMSE", color=TEXT, fontsize=10)
    ax3.set_title("3. Overfitting vs L2 Regularization", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    ax3.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(ASSETS / "three_ml_traps.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_social_preview(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.4), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    opt = res["optimizer_ravine"]
    imb = res["imbalance_trap"]["thresholds"]
    deg11 = res["overfitting_curve"]["degrees"][-1]

    fig.text(0.06, 0.86, "ML-SANDBOX-STUDIO · INTERACTIVE BROWSER ML LAB", color=CYAN, fontsize=14, fontweight="bold")
    fig.text(0.06, 0.74, "Three Visual ML Traps You Can Manipulate in Your Browser", color=TEXT, fontsize=23, fontweight="bold")
    fig.text(0.06, 0.65, "Interactive HTML5 Canvas Playground + Verified Python Numerical Benchmarks", color=MUTED, fontsize=12.5)

    kpis = [
        ("Ravine Final Loss", f"SGD {opt['sgd_final_loss']:.2f} vs Adam {opt['adam_final_loss']:.2f}", ROSE),
        ("5% Rare Recall", f"{imb['0.50']['recall_pct']:.1f}% -> {imb['0.25']['recall_pct']:.1f}%", EMERALD),
        ("Deg-11 Test RMSE", f"{deg11['unreg_test_rmse']:.2f} -> {deg11['ridge_test_rmse']:.2f}", CYAN),
        ("Browser App", "Zero Setup HTML5", AMBER),
    ]
    for idx, (label, val, col) in enumerate(kpis):
        left = 0.06 + idx * 0.23
        rect = plt.Rectangle((left, 0.24), 0.20, 0.30, transform=fig.transFigure, facecolor=PANEL, edgecolor=col, linewidth=2.2)
        fig.add_artist(rect)
        fig.text(left + 0.015, 0.46, label, color=MUTED, fontsize=11, fontweight="bold")
        fig.text(left + 0.015, 0.33, val, color=col, fontsize=15.5, fontweight="bold")

    fig.text(0.06, 0.11, "github.com/rohan-engineer/ml-sandbox-studio  ·  HTML5 Canvas + Python + Pytest", color=MUTED, fontsize=11.5)
    fig.savefig(ASSETS / "social_preview.png", dpi=100, facecolor=BG)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    res = run_all_benchmarks()
    (REPORTS / "benchmarks.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_three_traps(res)
    plot_social_preview(res)
    opt = res["optimizer_ravine"]
    print(f"OPT: sgd={opt['sgd_final_loss']}, mom={opt['momentum_final_loss']}, adam={opt['adam_final_loss']}")
    for k, m in res["imbalance_trap"]["thresholds"].items():
        print(f"IMB th={k}: acc={m['accuracy_pct']}%, rec={m['recall_pct']}%, prec={m['precision_pct']}%, f1={m['f1']}")
    for r in res["overfitting_curve"]["degrees"]:
        print(f"DEG {r['degree']}: unreg_tr={r['unreg_train_rmse']}, unreg_te={r['unreg_test_rmse']}, ridge_te={r['ridge_test_rmse']}")


if __name__ == "__main__":
    main()
