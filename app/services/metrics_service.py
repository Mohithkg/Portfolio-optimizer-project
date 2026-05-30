import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.models.response_models import PortfolioMetrics
from app.utils.calculations import (
    cagr,
    calmar_ratio,
    covariance_matrix,
    max_drawdown,
    portfolio_expected_return,
    portfolio_returns,
    portfolio_volatility,
    sharpe_ratio,
    sortino_ratio,
    to_percent,
)


class MetricsService:
    def __init__(self) -> None:
        settings = get_settings()
        self.trading_days = settings.trading_days
        self.risk_free_rate = settings.risk_free_rate

    def calculate(self, returns: pd.DataFrame, weights: np.ndarray) -> PortfolioMetrics:
        covariance = covariance_matrix(returns, self.trading_days)
        series = portfolio_returns(returns, weights)
        return PortfolioMetrics(
            expected_return=to_percent(portfolio_expected_return(returns, weights, self.trading_days)),
            volatility=to_percent(portfolio_volatility(covariance, weights)),
            sharpe_ratio=round(sharpe_ratio(returns, weights, covariance, self.risk_free_rate, self.trading_days), 4),
            max_drawdown=to_percent(max_drawdown(series)),
            sortino_ratio=round(sortino_ratio(series, self.risk_free_rate, self.trading_days), 4),
            calmar_ratio=round(calmar_ratio(series, self.trading_days), 4),
            cagr=to_percent(cagr(series, self.trading_days)),
        )

    def raw(self, returns: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
        metrics = self.calculate(returns, weights)
        return metrics.model_dump()


def metric_deltas(current: PortfolioMetrics, optimized: PortfolioMetrics) -> dict[str, float]:
    return {
        key: round(float(getattr(optimized, key)) - float(getattr(current, key)), 4)
        for key in current.model_fields
    }

