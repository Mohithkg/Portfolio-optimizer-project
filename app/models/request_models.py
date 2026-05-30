from enum import StrEnum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OptimizationStrategy(StrEnum):
    equal_weight = "equal_weight"
    risk_parity = "risk_parity"
    minimize_drawdown = "minimize_drawdown"
    minimize_volatility = "minimize_volatility"
    maximize_sharpe_ratio = "maximize_sharpe_ratio"
    optimize_factor_exposure = "optimize_factor_exposure"


class SecurityInput(BaseModel):
    ticker: str = Field(..., examples=["SPY"])
    current_weight: float = Field(..., ge=0, le=100, examples=[20.0])

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        ticker = value.strip().upper()
        if not ticker:
            raise ValueError("ticker cannot be empty")
        return ticker


class PortfolioConstraints(BaseModel):
    min_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    max_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    min_dividend_yield: Optional[float] = Field(default=None, ge=0.0)
    min_cagr: Optional[float] = Field(default=None)
    volatility_range: Optional[tuple[float, float]] = None
    max_drawdown: Optional[float] = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_ranges(self) -> "PortfolioConstraints":
        if self.min_weight > self.max_weight:
            raise ValueError("min_weight cannot exceed max_weight")
        if self.volatility_range is not None:
            low, high = self.volatility_range
            if low < 0 or high < 0 or low > high:
                raise ValueError("volatility_range must be [min, max] with non-negative values")
        return self


class OptimizeRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "strategy": "maximize_sharpe_ratio",
            "securities": [
                {"ticker": "SPY", "current_weight": 25},
                {"ticker": "AGG", "current_weight": 25},
                {"ticker": "GLD", "current_weight": 25},
                {"ticker": "IEFA", "current_weight": 25},
            ],
            "constraints": {
                "min_weight": 0.05,
                "max_weight": 0.40,
                "min_dividend_yield": 1.0,
                "min_cagr": None,
                "volatility_range": None,
                "max_drawdown": None,
            },
        }
    })

    strategy: OptimizationStrategy
    securities: list[SecurityInput] = Field(..., min_length=2)
    constraints: PortfolioConstraints = Field(default_factory=PortfolioConstraints)

    @model_validator(mode="after")
    def validate_unique_tickers(self) -> "OptimizeRequest":
        tickers = [security.ticker for security in self.securities]
        if len(tickers) != len(set(tickers)):
            raise ValueError("securities must contain unique tickers")
        return self


class MonteCarloRequest(BaseModel):
    securities: list[SecurityInput] = Field(..., min_length=2)
    simulations: int = Field(default=5000, ge=100, le=50000)


class EfficientFrontierRequest(BaseModel):
    securities: list[SecurityInput] = Field(..., min_length=2)
    points: int = Field(default=30, ge=5, le=100)

