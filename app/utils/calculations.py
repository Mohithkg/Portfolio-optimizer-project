import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series | pd.DataFrame, trading_days: int = 252) -> float:
    mean_daily_return = float(np.nanmean(returns))
    return mean_daily_return * trading_days


def annualized_volatility(returns: pd.Series | pd.DataFrame, trading_days: int = 252) -> float:
    return float(np.nanstd(returns, ddof=1) * np.sqrt(trading_days))


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    return returns.dot(weights)


def portfolio_expected_return(returns: pd.DataFrame, weights: np.ndarray, trading_days: int = 252) -> float:
    return annualized_return(portfolio_returns(returns, weights), trading_days)


def covariance_matrix(returns: pd.DataFrame, trading_days: int = 252) -> np.ndarray:
    return returns.cov().to_numpy() * trading_days


def portfolio_volatility(covariance: np.ndarray, weights: np.ndarray) -> float:
    variance = float(weights.T @ covariance @ weights)
    return float(np.sqrt(max(variance, 0.0)))


def sharpe_ratio(
    returns: pd.DataFrame,
    weights: np.ndarray,
    covariance: np.ndarray,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> float:
    vol = portfolio_volatility(covariance, weights)
    if vol <= 1e-12:
        return 0.0
    return (portfolio_expected_return(returns, weights, trading_days) - risk_free_rate) / vol


def cumulative_returns(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    cumulative = cumulative_returns(returns)
    running_max = cumulative.cummax()
    drawdowns = (cumulative / running_max) - 1.0
    return abs(float(drawdowns.min()))


def cagr(returns: pd.Series, trading_days: int = 252) -> float:
    clean = returns.dropna()
    if clean.empty:
        return 0.0
    total_return = float((1.0 + clean).prod())
    years = len(clean) / trading_days
    if years <= 0 or total_return <= 0:
        return 0.0
    return total_return ** (1.0 / years) - 1.0


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> float:
    downside = returns[returns < 0.0]
    downside_deviation = float(downside.std(ddof=1) * np.sqrt(trading_days))
    if downside_deviation <= 1e-12:
        return 0.0
    return (annualized_return(returns, trading_days) - risk_free_rate) / downside_deviation


def calmar_ratio(returns: pd.Series, trading_days: int = 252) -> float:
    drawdown = max_drawdown(returns)
    if drawdown <= 1e-12:
        return 0.0
    return cagr(returns, trading_days) / drawdown


def to_percent(value: float) -> float:
    return round(float(value) * 100.0, 4)

