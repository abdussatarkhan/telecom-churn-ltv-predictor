"""Unit & CLV probabilistic tests for Telecom Churn & LTV Predictor."""

import numpy as np
import pandas as pd
from scripts.clv_modeling import BuiltinBGNBDFitter, BuiltinGammaGammaFitter
from scripts.utils import (
    calculate_cost_optimal_threshold,
    evaluate_binary_classification,
    generate_synthetic_telecom_data,
    load_config,
)


def test_synthetic_data_and_classification_metrics():
    subs, grid, cdr = generate_synthetic_telecom_data(num_subscribers=60, random_seed=42)
    assert len(subs) == 60
    assert not cdr.empty and not grid.empty

    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_probs = np.array([0.9, 0.8, 0.1, 0.2, 0.75, 0.3])
    thresh, min_loss = calculate_cost_optimal_threshold(y_true, y_probs)
    assert 0.0 < thresh < 1.0 and min_loss >= 0.0

    metrics = evaluate_binary_classification(y_true, (y_probs >= thresh).astype(int), y_probs)
    assert metrics["f1_score"] > 0.8


def test_builtin_clv_fitters_and_config():
    bg = BuiltinBGNBDFitter().fit(pd.Series([1, 3, 5]), pd.Series([10, 20, 30]), pd.Series([35, 35, 35]))
    assert "r" in bg.params_ and "alpha" in bg.params_
    gg = BuiltinGammaGammaFitter().fit(pd.Series([1, 3, 5]), pd.Series([20.0, 35.0, 50.0]))
    assert gg.params_["v"] >= 1.0
    assert isinstance(load_config(), dict)
