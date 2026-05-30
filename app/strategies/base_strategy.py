from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from app.models.request_models import PortfolioConstraints
from app.services.constraint_service import ConstraintService
from app.utils.calculations import covariance_matrix


class BaseOptimizationStrategy(ABC):
    name: str

    def __init__(self) -> None:
        self.constraint_service = ConstraintService()

    @abstractmethod
    def optimize(
        self,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        **kwargs: object,
    ) -> np.ndarray:
        raise NotImplementedError

    def _initial_weights(self, n_assets: int, constraints: PortfolioConstraints) -> np.ndarray:
        weights = np.full(n_assets, 1.0 / n_assets)
        if np.all(weights >= constraints.min_weight) and np.all(weights <= constraints.max_weight):
            return weights

        weights = np.full(n_assets, constraints.min_weight)
        remaining = 1.0 - float(weights.sum())
        capacity = np.full(n_assets, constraints.max_weight - constraints.min_weight)
        for index in range(n_assets):
            add = min(remaining, capacity[index])
            weights[index] += add
            remaining -= add
            if remaining <= 1e-12:
                break
        if abs(float(weights.sum()) - 1.0) > 1e-8:
            raise ValueError("Constraints infeasible: unable to build an initial portfolio")
        return weights

    def _solve(
        self,
        objective,
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        dividend_yields: np.ndarray,
        options: dict[str, object] | None = None,
    ) -> np.ndarray:
        n_assets = returns.shape[1]
        covariance = covariance_matrix(returns)
        result = minimize(
            objective,
            x0=self._initial_weights(n_assets, constraints),
            method="SLSQP",
            bounds=self.constraint_service.bounds(n_assets, constraints),
            constraints=self.constraint_service.scipy_constraints(constraints, returns, covariance, dividend_yields),
            options=options or {"maxiter": 1000, "ftol": 1e-9, "disp": False},
        )
        if not result.success:
            raise ValueError(f"Constraints infeasible or optimization failed: {result.message}")
        weights = np.asarray(result.x, dtype=float)
        weights[abs(weights) < 1e-10] = 0.0
        self.constraint_service.validate_final(weights, constraints, returns, covariance, dividend_yields)
        return weights

