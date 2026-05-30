import logging
import time

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.models.request_models import (
    EfficientFrontierRequest,
    MonteCarloRequest,
    OptimizationStrategy,
    OptimizeRequest,
)
from app.models.response_models import (
    AllocationChange,
    ComparisonResponse,
    EfficientFrontierResponse,
    FactorBetas,
    FrontierPoint,
    MonteCarloPortfolio,
    MonteCarloResponse,
    OptimizationResponse,
)
from app.services.constraint_service import ConstraintService
from app.services.factor_service import FactorService
from app.services.metrics_service import MetricsService, metric_deltas
from app.strategies.equal_weight_strategy import EqualWeightStrategy
from app.strategies.factor_exposure_strategy import FactorExposureStrategy
from app.strategies.max_sharpe_strategy import MaxSharpeStrategy
from app.strategies.min_drawdown_strategy import MinDrawdownStrategy
from app.strategies.min_volatility_strategy import MinVolatilityStrategy
from app.strategies.risk_parity_strategy import RiskParityStrategy
from app.utils.calculations import covariance_matrix, portfolio_expected_return, portfolio_volatility, sharpe_ratio
from app.utils.data_loader import MarketData, load_market_data
from app.utils.helpers import as_percent_dict, stable_cache_key
from app.utils.validators import validate_available_tickers

logger = logging.getLogger(__name__)


class PortfolioService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.metrics_service = MetricsService()
        self.factor_service = FactorService()
        self.constraint_service = ConstraintService()
        self._cache: dict[str, tuple[float, OptimizationResponse]] = {}
        self._strategies = {
            OptimizationStrategy.equal_weight: EqualWeightStrategy(),
            OptimizationStrategy.risk_parity: RiskParityStrategy(),
            OptimizationStrategy.minimize_drawdown: MinDrawdownStrategy(),
            OptimizationStrategy.minimize_volatility: MinVolatilityStrategy(),
            OptimizationStrategy.maximize_sharpe_ratio: MaxSharpeStrategy(),
            OptimizationStrategy.optimize_factor_exposure: FactorExposureStrategy(),
        }

    def optimize(self, request: OptimizeRequest) -> OptimizationResponse:
        cache_key = stable_cache_key(request.model_dump(mode="json"))
        cached = self._cache.get(cache_key)
        if cached and time.time() - cached[0] <= self.settings.cache_ttl_seconds:
            logger.info("Returning cached optimization response")
            return cached[1]

        data = self._load_data()
        tickers = [security.ticker for security in request.securities]
        returns = self._select_returns(data, tickers)
        current_weights = self._current_weights(request)
        dividend_yields = self._dividend_yields(data.metadata, tickers)

        self.constraint_service.validate_request(request.securities, request.constraints, returns)
        logger.info("Running %s optimization for %s", request.strategy, ",".join(tickers))
        optimized_weights = self._strategies[request.strategy].optimize(
            returns=returns,
            constraints=request.constraints,
            dividend_yields=dividend_yields,
            factor_returns=data.factor_returns,
        )

        response = OptimizationResponse(
            optimization_strategy=request.strategy.value,
            allocation_changes=self._allocation_changes(data.metadata, tickers, current_weights, optimized_weights),
            portfolio_metrics=self.metrics_service.calculate(returns, optimized_weights),
            factor_betas=FactorBetas(**self.factor_service.calculate_betas(
                returns,
                self._aligned_factors(data.factor_returns, returns),
                current_weights,
                optimized_weights,
            )),
        )
        self._cache[cache_key] = (time.time(), response)
        return response

    def efficient_frontier(self, request: EfficientFrontierRequest) -> EfficientFrontierResponse:
        data = self._load_data()
        tickers = [security.ticker for security in request.securities]
        returns = self._select_returns(data, tickers)
        mean_returns = returns.mean().to_numpy() * self.settings.trading_days
        covariance = covariance_matrix(returns, self.settings.trading_days)
        points: list[FrontierPoint] = []
        rng_targets = np.linspace(float(mean_returns.min()), float(mean_returns.max()), request.points)

        from scipy.optimize import minimize

        n_assets = len(tickers)
        bounds = [(0.0, 1.0)] * n_assets
        x0 = np.full(n_assets, 1.0 / n_assets)
        for target in rng_targets:
            result = minimize(
                lambda weights: portfolio_volatility(covariance, weights),
                x0=x0,
                method="SLSQP",
                bounds=bounds,
                constraints=[
                    {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)},
                    {"type": "eq", "fun": lambda weights, target=target: float(weights @ mean_returns - target)},
                ],
            )
            if result.success:
                weights = np.asarray(result.x)
                points.append(self._frontier_point(tickers, returns, covariance, weights))
        return EfficientFrontierResponse(points=points)

    def monte_carlo(self, request: MonteCarloRequest) -> MonteCarloResponse:
        data = self._load_data()
        tickers = [security.ticker for security in request.securities]
        returns = self._select_returns(data, tickers)
        covariance = covariance_matrix(returns, self.settings.trading_days)
        rng = np.random.default_rng(42)
        portfolios: list[MonteCarloPortfolio] = []
        for _ in range(request.simulations):
            weights = rng.dirichlet(np.ones(len(tickers)))
            point = self._frontier_point(tickers, returns, covariance, weights)
            portfolios.append(MonteCarloPortfolio(**point.model_dump()))

        max_sharpe = max(portfolios, key=lambda item: item.sharpe_ratio)
        min_vol = min(portfolios, key=lambda item: item.volatility)
        return MonteCarloResponse(portfolios=portfolios, max_sharpe=max_sharpe, min_volatility=min_vol)

    def compare(self, request: OptimizeRequest) -> ComparisonResponse:
        optimized = self.optimize(request)
        data = self._load_data()
        tickers = [security.ticker for security in request.securities]
        returns = self._select_returns(data, tickers)
        current_weights = self._current_weights(request)
        current_metrics = self.metrics_service.calculate(returns, current_weights)
        return ComparisonResponse(
            current_portfolio=current_metrics,
            optimized_portfolio=optimized.portfolio_metrics,
            deltas=metric_deltas(current_metrics, optimized.portfolio_metrics),
        )

    def allocation_chart(self, request: OptimizeRequest) -> dict[str, list[dict[str, float | str]]]:
        optimized = self.optimize(request)
        return {
            "current": [
                {"ticker": item.ticker, "weight": item.current_weight}
                for item in optimized.allocation_changes
            ],
            "optimized": [
                {"ticker": item.ticker, "weight": item.optimized_weight}
                for item in optimized.allocation_changes
            ],
        }

    def _load_data(self) -> MarketData:
        return load_market_data(str(self.settings.data_file))

    def _select_returns(self, data: MarketData, tickers: list[str]) -> pd.DataFrame:
        validate_available_tickers(tickers, list(data.fund_returns.columns))
        returns = data.fund_returns[tickers].dropna(how="any")
        if returns.empty:
            raise ValueError("No overlapping return history found for requested securities")
        return returns

    @staticmethod
    def _current_weights(request: OptimizeRequest) -> np.ndarray:
        weights = np.array([security.current_weight for security in request.securities], dtype=float) / 100.0
        return weights

    @staticmethod
    def _dividend_yields(metadata: pd.DataFrame, tickers: list[str]) -> np.ndarray:
        values = []
        for ticker in tickers:
            if ticker in metadata.index:
                values.append(float(metadata.loc[ticker, "dividend_yield"]))
            else:
                values.append(0.0)
        return np.asarray(values, dtype=float)

    @staticmethod
    def _allocation_changes(
        metadata: pd.DataFrame,
        tickers: list[str],
        current_weights: np.ndarray,
        optimized_weights: np.ndarray,
    ) -> list[AllocationChange]:
        changes = []
        for ticker, current, optimized in zip(tickers, current_weights, optimized_weights):
            security_name = ticker
            if ticker in metadata.index:
                security_name = str(metadata.loc[ticker, "security_name"])
            changes.append(AllocationChange(
                ticker=ticker,
                security_name=security_name,
                current_weight=round(float(current) * 100.0, 4),
                optimized_weight=round(float(optimized) * 100.0, 4),
                change=round(float(optimized - current) * 100.0, 4),
            ))
        return changes

    def _frontier_point(
        self,
        tickers: list[str],
        returns: pd.DataFrame,
        covariance: np.ndarray,
        weights: np.ndarray,
    ) -> FrontierPoint:
        return FrontierPoint(
            expected_return=round(portfolio_expected_return(returns, weights, self.settings.trading_days) * 100.0, 4),
            volatility=round(portfolio_volatility(covariance, weights) * 100.0, 4),
            sharpe_ratio=round(sharpe_ratio(returns, weights, covariance, self.settings.risk_free_rate, self.settings.trading_days), 4),
            weights=as_percent_dict(tickers, weights),
        )

    @staticmethod
    def _aligned_factors(factor_returns: pd.DataFrame, fund_returns: pd.DataFrame) -> pd.DataFrame:
        if factor_returns.empty:
            return factor_returns
        return factor_returns.reindex(fund_returns.index).dropna(how="all")

