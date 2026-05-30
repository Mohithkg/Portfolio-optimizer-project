import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

from app.utils.calculations import portfolio_returns

logger = logging.getLogger(__name__)


class FactorService:
    FACTOR_ALIASES = {
        "momentum": ("momentum", "mom"),
        "value": ("value", "val"),
        "size": ("size", "small", "smb"),
    }

    def calculate_betas(
        self,
        fund_returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        current_weights: np.ndarray,
        optimized_weights: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        if factor_returns.empty:
            return {"current_portfolio": {}, "optimized_portfolio": {}}

        factors = self._select_factors(factor_returns)
        return {
            "current_portfolio": self._regress(portfolio_returns(fund_returns, current_weights), factors),
            "optimized_portfolio": self._regress(portfolio_returns(fund_returns, optimized_weights), factors),
        }

    def optimize_factor_exposure(
        self,
        fund_returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        target_factor: str = "momentum",
    ) -> pd.Series:
        factors = self._select_factors(factor_returns)
        if target_factor not in factors.columns:
            raise ValueError(f"Factor '{target_factor}' is not available")
        betas = {}
        for ticker in fund_returns.columns:
            betas[ticker] = self._regress(fund_returns[ticker], factors).get(target_factor, 0.0)
        return pd.Series(betas)

    def _select_factors(self, factor_returns: pd.DataFrame) -> pd.DataFrame:
        selected: dict[str, pd.Series] = {}
        for canonical, aliases in self.FACTOR_ALIASES.items():
            for column in factor_returns.columns:
                normalized = str(column).lower()
                if any(alias in normalized for alias in aliases):
                    selected[canonical] = factor_returns[column]
                    break
        if not selected:
            selected = {str(column).lower(): factor_returns[column] for column in factor_returns.columns[:3]}
        return pd.DataFrame(selected).dropna(how="all")

    def _regress(self, returns: pd.Series, factors: pd.DataFrame) -> dict[str, float]:
        aligned = pd.concat([returns.rename("portfolio"), factors], axis=1).dropna()
        if len(aligned) < len(factors.columns) + 3:
            return {column: 0.0 for column in factors.columns}
        try:
            y = aligned["portfolio"]
            x = sm.add_constant(aligned.drop(columns=["portfolio"]), has_constant="add")
            result = sm.OLS(y, x).fit()
            return {
                column: round(float(result.params.get(column, 0.0)), 4)
                for column in factors.columns
            }
        except Exception:
            logger.exception("Factor regression failed")
            return {column: 0.0 for column in factors.columns}

