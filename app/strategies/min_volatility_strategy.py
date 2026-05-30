import numpy as np
import pandas as pd

from app.models.request_models import PortfolioConstraints
from app.strategies.base_strategy import BaseOptimizationStrategy
from app.utils.calculations import covariance_matrix, portfolio_volatility


class MinVolatilityStrategy(BaseOptimizationStrategy):
    name = "minimize_volatility"

    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        covariance = covariance_matrix(returns)
        return self._solve(
            lambda weights: portfolio_volatility(covariance, weights),
            returns,
            constraints,
            dividend_yields,
        )

