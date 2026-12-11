"""Pytest suite verifying all three visual ML benchmarks in ml-sandbox-studio."""

from ml_sandbox.benchmarks import run_all_benchmarks


def test_optimizer_momentum_and_adam_beat_sgd_in_ravine() -> None:
    res = run_all_benchmarks()["optimizer_ravine"]
    assert res["adam_final_loss"] < res["sgd_final_loss"]
    assert res["momentum_final_loss"] < res["sgd_final_loss"]


def test_imbalance_threshold_tuning_boosts_recall() -> None:
    res = run_all_benchmarks()["imbalance_trap"]
    t50 = res["thresholds"]["0.50"]
    t25 = res["thresholds"]["0.25"]
    assert res["baseline_majority_acc_pct"] == 95.0
    assert t25["recall_pct"] > t50["recall_pct"]
    assert t25["f1"] >= t50["f1"]


def test_ridge_prevents_high_degree_test_error_explosion() -> None:
    rows = run_all_benchmarks()["overfitting_curve"]["degrees"]
    deg11 = next(r for r in rows if r["degree"] == 11)
    assert deg11["unreg_train_rmse"] < deg11["unreg_test_rmse"]
    assert deg11["ridge_test_rmse"] < deg11["unreg_test_rmse"]
