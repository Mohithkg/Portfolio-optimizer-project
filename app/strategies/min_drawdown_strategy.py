import numpy as np
import pandas as pd

from app.models.request_models import PortfolioConstraints
from app.strategies.base_strategy import BaseOptimizationStrategy
from app.utils.calculations import max_drawdown, portfolio_returns


class MinDrawdownStrategy(BaseOptimizationStrategy):
    name = "minimize_drawdown"

    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        return self._solve(
            lambda weights: max_drawdown(portfolio_returns(returns, weights)),
            returns,
            constraints,
            dividend_yields,
            options={"maxiter": 500, "ftol": 1e-8, "disp": False},
        )

