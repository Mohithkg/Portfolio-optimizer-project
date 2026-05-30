import logging
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, status

from app.models.request_models import EfficientFrontierRequest, MonteCarloRequest, OptimizeRequest
from app.models.response_models import (
    ComparisonResponse,
    EfficientFrontierResponse,
    MonteCarloResponse,
    OptimizationResponse,
)
from app.services.portfolio_service import PortfolioService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Portfolio Optimizer"])


@lru_cache(maxsize=1)
def get_portfolio_service() -> PortfolioService:
    return PortfolioService()


@router.post(
    "/optimize",
    response_model=OptimizationResponse,
    summary="Optimize a portfolio",
    description="Optimizes selected securities using the requested strategy and optional portfolio constraints.",
)
def optimize_portfolio(
    request: OptimizeRequest,
    service: PortfolioService = Depends(get_portfolio_service),
) -> OptimizationResponse:
    try:
        return service.optimize(request)
    except ValueError as exc:
        logger.warning("Optimization validation failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"error": str(exc)}) from exc


@router.post(
    "/efficient-frontier",
    response_model=EfficientFrontierResponse,
    summary="Generate efficient frontier points",
    description="Builds risk-return points by minimizing volatility for a range of target returns.",
)
def efficient_frontier(
    request: EfficientFrontierRequest,
    service: PortfolioService = Depends(get_portfolio_service),
) -> EfficientFrontierResponse:
    try:
        return service.efficient_frontier(request)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"error": str(exc)}) from exc


@router.post(
    "/monte-carlo",
    response_model=MonteCarloResponse,
    summary="Run Monte Carlo portfolio simulation",
    description="Generates random long-only allocations and returns scatter-plot-ready risk-return metrics.",
)
def monte_carlo(
    request: MonteCarloRequest,
    service: PortfolioService = Depends(get_portfolio_service),
) -> MonteCarloResponse:
    try:
        return service.monte_carlo(request)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"error": str(exc)}) from exc


@router.post(
    "/compare",
    response_model=ComparisonResponse,
    summary="Compare current and optimized portfolios",
    description="Runs optimization and returns metric deltas versus the current allocation.",
)
def compare_portfolio(
    request: OptimizeRequest,
    service: PortfolioService = Depends(get_portfolio_service),
) -> ComparisonResponse:
    try:
        return service.compare(request)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"error": str(exc)}) from exc


@router.post(
    "/allocation-chart",
    summary="Generate allocation chart data",
    description="Returns pie-chart-ready current and optimized allocation series.",
)
def allocation_chart(
    request: OptimizeRequest,
    service: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, list[dict[str, float | str]]]:
    try:
        return service.allocation_chart(request)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"error": str(exc)}) from exc
