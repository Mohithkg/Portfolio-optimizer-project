import numpy as np
import pandas as pd

from app.services.metrics_service import MetricsService
from app.utils.calculations import covariance_matrix, sharpe_ratio


def test_sharpe_ratio_calculation_is_positive_for_positive_returns():
    returns = pd.DataFrame({
        "AAA": [0.01, 0.02, -0.005, 0.003, 0.004],
        "BBB": [0.002, 0.001, 0.003, 0.002, 0.001],
    })
    weights = np.array([0.6, 0.4])
    covariance = covariance_matrix(returns)

    value = sharpe_ratio(returns, weights, covariance)

    assert value > 0


def test_metrics_service_returns_percent_metrics():
    returns = pd.DataFrame({
        "AAA": [0.01, 0.02, -0.005, 0.003, 0.004] * 20,
        "BBB": [0.002, 0.001, 0.003, 0.002, 0.001] * 20,
    })
    metrics = MetricsService().calculate(returns, np.array([0.5, 0.5]))

    assert metrics.expected_return > 0
    assert metrics.volatility > 0
    assert metrics.max_drawdown >= 0

