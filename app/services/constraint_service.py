import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.models.request_models import PortfolioConstraints, SecurityInput
from app.utils.calculations import cagr, max_drawdown, portfolio_returns, portfolio_volatility
from app.utils.validators import validate_weight_sum_percent


class ConstraintService:
    def __init__(self) -> None:
        self.trading_days = get_settings().trading_days

    def validate_request(
        self,
        securities: list[SecurityInput],
        constraints: PortfolioConstraints,
        returns: pd.DataFrame,
    ) -> None:
        validate_weight_sum_percent([security.current_weight for security in securities])
        n_assets = len(securities)
        if constraints.min_weight * n_assets > 1.0 + 1e-9:
            raise ValueError("Constraints infeasible: min_weight is too high")
        if constraints.max_weight * n_assets < 1.0 - 1e-9:
            raise ValueError("Constraints infeasible: max_weight is too low")
        if returns.shape[0] < 30:
            raise ValueError("At least 30 aligned observations are required")

    def bounds(self, n_assets: int, constraints: PortfolioConstraints) -> list[tuple[float, float]]:
        return [(constraints.min_weight, constraints.max_weight) for _ in range(n_assets)]

    def scipy_constraints(
        self,
        constraints: PortfolioConstraints,
        returns: pd.DataFrame,
        covariance: np.ndarray,
        dividend_yields: np.ndarray,
    ) -> list[dict[str, object]]:
        items: list[dict[str, object]] = [
            {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}
        ]

        if constraints.min_dividend_yield is not None:
            minimum = self._percent_to_decimal(constraints.min_dividend_yield)
            items.append({"type": "ineq", "fun": lambda weights, minimum=minimum: float(weights @ dividend_yields - minimum)})

        if constraints.min_cagr is not None:
            minimum = self._percent_to_decimal(constraints.min_cagr)
            items.append({
                "type": "ineq",
                "fun": lambda weights, minimum=minimum: cagr(portfolio_returns(returns, weights), self.trading_days) - minimum,
            })

        if constraints.volatility_range is not None:
            low, high = constraints.volatility_range
            low_decimal = self._percent_to_decimal(low)
            high_decimal = self._percent_to_decimal(high)
            items.append({"type": "ineq", "fun": lambda weights, low_decimal=low_decimal: portfolio_volatility(covariance, weights) - low_decimal})
            items.append({"type": "ineq", "fun": lambda weights, high_decimal=high_decimal: high_decimal - portfolio_volatility(covariance, weights)})

        if constraints.max_drawdown is not None:
            maximum = self._percent_to_decimal(constraints.max_drawdown)
            items.append({
                "type": "ineq",
                "fun": lambda weights, maximum=maximum: maximum - max_drawdown(portfolio_returns(returns, weights)),
            })

        return items

    def validate_final(
        self,
        weights: np.ndarray,
        constraints: PortfolioConstraints,
        returns: pd.DataFrame,
        covariance: np.ndarray,
        dividend_yields: np.ndarray,
    ) -> None:
        if np.any(weights < constraints.min_weight - 1e-5) or np.any(weights > constraints.max_weight + 1e-5):
            raise ValueError("Constraints infeasible: optimized weights violate bounds")
        if abs(float(np.sum(weights)) - 1.0) > 1e-5:
            raise ValueError("Optimizer returned weights that do not sum to 100%")
        if constraints.min_dividend_yield is not None:
            minimum = self._percent_to_decimal(constraints.min_dividend_yield)
            if float(weights @ dividend_yields) + 1e-5 < minimum:
                raise ValueError("Constraints infeasible: min_dividend_yield cannot be satisfied")

    @staticmethod
    def _percent_to_decimal(value: float) -> float:
        return value / 100.0 if abs(value) >= 1.0 else value
