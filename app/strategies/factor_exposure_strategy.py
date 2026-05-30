import numpy as np
import pandas as pd

from app.models.request_models import PortfolioConstraints
from app.services.factor_service import FactorService
from app.strategies.base_strategy import BaseOptimizationStrategy


class FactorExposureStrategy(BaseOptimizationStrategy):
    name = "optimize_factor_exposure"

    def __init__(self) -> None:
        super().__init__()
        self.factor_service = FactorService()

    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        factor_returns = kwargs.get("factor_returns")
        if not isinstance(factor_returns, pd.DataFrame) or factor_returns.empty:
            raise ValueError("Factor return data is required for optimize_factor_exposure")
        betas = self.factor_service.optimize_factor_exposure(returns, factor_returns)
        betas = betas.reindex(returns.columns).fillna(0.0).to_numpy()
        return self._solve(
            lambda weights: -float(weights @ betas),
            returns,
            constraints,
            dividend_yields,
        )

