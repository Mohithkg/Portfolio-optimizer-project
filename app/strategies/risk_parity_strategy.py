import numpy as np
import pandas as pd

from app.models.request_models import PortfolioConstraints
from app.services.risk_service import RiskService
from app.strategies.base_strategy import BaseOptimizationStrategy


class RiskParityStrategy(BaseOptimizationStrategy):
    name = "risk_parity"

    def __init__(self) -> None:
        super().__init__()
        self.risk_service = RiskService()

    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        covariance = self.risk_service.covariance(returns)

        def objective(weights: np.ndarray) -> float:
            contributions = self.risk_service.risk_contributions(covariance, weights)
            if float(contributions.sum()) <= 1e-12:
                return 1e6
            target = float(contributions.sum()) / len(weights)
            return float(np.sum((contributions - target) ** 2))

        return self._solve(objective, returns, constraints, dividend_yields)

