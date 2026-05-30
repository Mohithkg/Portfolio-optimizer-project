from pydantic import BaseModel, Field


class AllocationChange(BaseModel):
    ticker: str
    security_name: str
    current_weight: float
    optimized_weight: float
    change: float


class PortfolioMetrics(BaseModel):
    expected_return: float
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    sortino_ratio: float
    calmar_ratio: float
    cagr: float


class FactorBetas(BaseModel):
    current_portfolio: dict[str, float] = Field(default_factory=dict)
    optimized_portfolio: dict[str, float] = Field(default_factory=dict)


class OptimizationResponse(BaseModel):
    optimization_strategy: str
    allocation_changes: list[AllocationChange]
    portfolio_metrics: PortfolioMetrics
    factor_betas: FactorBetas


class FrontierPoint(BaseModel):
    expected_return: float
    volatility: float
    sharpe_ratio: float
    weights: dict[str, float]


class EfficientFrontierResponse(BaseModel):
    points: list[FrontierPoint]


class MonteCarloPortfolio(BaseModel):
    expected_return: float
    volatility: float
    sharpe_ratio: float
    weights: dict[str, float]


class MonteCarloResponse(BaseModel):
    portfolios: list[MonteCarloPortfolio]
    max_sharpe: MonteCarloPortfolio
    min_volatility: MonteCarloPortfolio


class ComparisonResponse(BaseModel):
    current_portfolio: PortfolioMetrics
    optimized_portfolio: PortfolioMetrics
    deltas: dict[str, float]

