import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.utils.calculations import covariance_matrix, portfolio_volatility


class RiskService:
    def __init__(self) -> None:
        self.trading_days = get_settings().trading_days

    def covariance(self, returns: pd.DataFrame) -> np.ndarray:
        return covariance_matrix(returns, self.trading_days)

    def risk_contributions(self, covariance: np.ndarray, weights: np.ndarray) -> np.ndarray:
        portfolio_vol = portfolio_volatility(covariance, weights)
        if portfolio_vol <= 1e-12:
            return np.zeros_like(weights)
        marginal_contrib = covariance @ weights / portfolio_vol
        return weights * marginal_contrib

