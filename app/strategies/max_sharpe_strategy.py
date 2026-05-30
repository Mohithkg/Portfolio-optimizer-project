import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.models.request_models import PortfolioConstraints
from app.strategies.base_strategy import BaseOptimizationStrategy
from app.utils.calculations import covariance_matrix, sharpe_ratio


class MaxSharpeStrategy(BaseOptimizationStrategy):
    name = "maximize_sharpe_ratio"

    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        settings = get_settings()
        covariance = covariance_matrix(returns, settings.trading_days)
        return self._solve(
            lambda weights: -sharpe_ratio(returns, weights, covariance, settings.risk_free_rate, settings.trading_days),
            returns,
            constraints,
            dividend_yields,
        )

