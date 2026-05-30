from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _payload(strategy: str = "maximize_sharpe_ratio") -> dict:
    return {
        "strategy": strategy,
        "securities": [
            {"ticker": "SPY", "current_weight": 25},
            {"ticker": "AGG", "current_weight": 25},
            {"ticker": "GLD", "current_weight": 25},
            {"ticker": "IEFA", "current_weight": 25},
        ],
        "constraints": {
            "min_weight": 0.05,
            "max_weight": 0.60,
            "min_dividend_yield": None,
            "min_cagr": None,
            "volatility_range": None,
            "max_drawdown": None,
        },
    }


def test_optimize_endpoint_returns_allocations_and_metrics():
    response = client.post("/optimize", json=_payload())

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["optimization_strategy"] == "maximize_sharpe_ratio"
    assert len(data["allocation_changes"]) == 4
    assert round(sum(item["optimized_weight"] for item in data["allocation_changes"]), 2) == 100.0
    assert "sharpe_ratio" in data["portfolio_metrics"]
    assert set(data["factor_betas"].keys()) == {"current_portfolio", "optimized_portfolio"}


def test_equal_weight_strategy_endpoint():
    response = client.post("/optimize", json=_payload("equal_weight"))

    assert response.status_code == 200, response.text
    weights = [item["optimized_weight"] for item in response.json()["allocation_changes"]]
    assert all(weight == 25.0 for weight in weights)


def test_invalid_request_weights_return_validation_error():
    payload = _payload()
    payload["securities"][0]["current_weight"] = 10

    response = client.post("/optimize", json=payload)

    assert response.status_code == 422
    assert "sum to 100" in response.text


def test_required_assignment_scenarios():
    scenarios = [
        {
            "strategy": "equal_weight",
            "securities": [
                {"ticker": "IEFA", "current_weight": 25},
                {"ticker": "SPY", "current_weight": 75},
            ],
            "constraints": {},
        },
        {
            "strategy": "risk_parity",
            "securities": [
                {"ticker": "VEA", "current_weight": 25},
                {"ticker": "AGG", "current_weight": 75},
            ],
            "constraints": {},
        },
        {
            "strategy": "minimize_volatility",
            "securities": [
                {"ticker": "SPY", "current_weight": 60},
                {"ticker": "AGG", "current_weight": 30},
                {"ticker": "GLD", "current_weight": 10},
            ],
            "constraints": {},
        },
        {
            "strategy": "maximize_sharpe_ratio",
            "securities": [
                {"ticker": "IEFA", "current_weight": 20},
                {"ticker": "GLD", "current_weight": 20},
                {"ticker": "AGG", "current_weight": 20},
                {"ticker": "VEA", "current_weight": 20},
                {"ticker": "SPY", "current_weight": 20},
            ],
            "constraints": {},
        },
        {
            "strategy": "maximize_sharpe_ratio",
            "securities": [
                {"ticker": "IEFA", "current_weight": 20},
                {"ticker": "GLD", "current_weight": 20},
                {"ticker": "AGG", "current_weight": 20},
                {"ticker": "VEA", "current_weight": 20},
                {"ticker": "SPY", "current_weight": 20},
            ],
            "constraints": {"min_weight": 0.05, "max_weight": 0.40, "min_dividend_yield": 2.5},
        },
        {
            "strategy": "optimize_factor_exposure",
            "securities": [
                {"ticker": "IEFA", "current_weight": 20},
                {"ticker": "GLD", "current_weight": 20},
                {"ticker": "AGG", "current_weight": 20},
                {"ticker": "VEA", "current_weight": 20},
                {"ticker": "SPY", "current_weight": 20},
            ],
            "constraints": {},
        },
    ]

    for payload in scenarios:
        response = client.post("/optimize", json=payload)

        assert response.status_code == 200, response.text
        data = response.json()
        optimized_weights = [item["optimized_weight"] for item in data["allocation_changes"]]
        assert abs(sum(optimized_weights) - 100.0) < 0.01
        assert all(weight >= 0 for weight in optimized_weights)


def test_assignment_dividend_constraint_and_momentum_bonus():
    constrained_payload = {
        "strategy": "maximize_sharpe_ratio",
        "securities": [
            {"ticker": "IEFA", "current_weight": 20},
            {"ticker": "GLD", "current_weight": 20},
            {"ticker": "AGG", "current_weight": 20},
            {"ticker": "VEA", "current_weight": 20},
            {"ticker": "SPY", "current_weight": 20},
        ],
        "constraints": {"min_weight": 0.05, "max_weight": 0.40, "min_dividend_yield": 2.5},
    }
    response = client.post("/optimize", json=constrained_payload)
    data = response.json()
    weights = {item["ticker"]: item["optimized_weight"] / 100 for item in data["allocation_changes"]}
    dividend_yields = {"IEFA": 0.03278, "GLD": 0.0, "AGG": 0.03974, "VEA": 0.02034, "SPY": 0.00987}
    portfolio_yield = sum(weights[ticker] * dividend_yields[ticker] for ticker in weights)

    assert response.status_code == 200, response.text
    assert portfolio_yield >= 0.025 - 1e-4
    assert all(0.05 - 1e-6 <= weight <= 0.40 + 1e-6 for weight in weights.values())

    factor_payload = dict(constrained_payload)
    factor_payload["strategy"] = "optimize_factor_exposure"
    factor_payload["constraints"] = {}
    factor_response = client.post("/optimize", json=factor_payload)
    factor_betas = factor_response.json()["factor_betas"]

    assert factor_response.status_code == 200, factor_response.text
    assert (
        factor_betas["optimized_portfolio"]["momentum"]
        > factor_betas["current_portfolio"]["momentum"]
    )
