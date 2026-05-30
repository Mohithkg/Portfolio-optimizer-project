import numpy as np
import pandas as pd

from app.models.request_models import PortfolioConstraints
from app.strategies.base_strategy import BaseOptimizationStrategy
from app.utils.calculations import covariance_matrix


class EqualWeightStrategy(BaseOptimizationStrategy):
    name = "equal_weight"

    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        weights = np.full(returns.shape[1], 1.0 / returns.shape[1])
        covariance = covariance_matrix(returns)
        self.constraint_service.validate_final(weights, constraints, returns, covariance, dividend_yields)
        return weights

