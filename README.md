# Portfolio Optimization API

FastAPI backend for optimizing investment portfolios from historical Excel data. The API reads `Data.xlsx`, detects fund metadata, fund return history, and factor returns, then exposes strategy-based optimization plus analytics endpoints.

## Features

- Strategy pattern for equal weight, risk parity, minimum volatility, maximum Sharpe ratio, minimum drawdown, and factor exposure optimization
- Constraint engine for min/max weights, minimum dividend yield, minimum CAGR, volatility range, and maximum drawdown
- Portfolio metrics: expected return, volatility, Sharpe ratio, Sortino ratio, max drawdown, Calmar ratio, and CAGR
- Factor betas using statsmodels OLS regression against Momentum, Value, and Size factors
- Bonus endpoints for efficient frontier, Monte Carlo simulation, portfolio comparison, and allocation chart data
- Structured logging, environment configuration, Swagger docs, tests, and Docker support

## Architecture

```text
app/
  main.py
  api/routes/optimizer_routes.py
  core/config.py
  core/logging_config.py
  models/request_models.py
  models/response_models.py
  services/
    portfolio_service.py
    constraint_service.py
    factor_service.py
    metrics_service.py
    risk_service.py
  strategies/
    base_strategy.py
    equal_weight_strategy.py
    risk_parity_strategy.py
    min_volatility_strategy.py
    max_sharpe_strategy.py
    min_drawdown_strategy.py
    factor_exposure_strategy.py
  utils/
    data_loader.py
    calculations.py
    validators.py
    helpers.py
tests/
data/Data.xlsx
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Swagger UI is available at:

```text
http://127.0.0.1:8000/docs
```

Browser UI is available at:

```text
http://127.0.0.1:8000/
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

## Environment

Configuration is loaded from `.env`.

```text
ENVIRONMENT=development
DATA_FILE=data/Data.xlsx
RISK_FREE_RATE=0
TRADING_DAYS=252
CACHE_TTL_SECONDS=300
```

## Excel Handling

The loader reads all sheets and detects data by column patterns:

- Metadata: `ticker`, `fund_name` or `security_name`, optional `dividend_yield`
- Fund returns: `date`, `total_return`, `ticker`
- Factor returns: `date`, `total_return`, `index_ticker` or factor-like identifier

Long-form return tables are pivoted to date-indexed matrices, Excel serial dates are parsed, missing values are cleaned, and portfolio/factor dates are aligned before regression.

## Optimize API

`POST /optimize`

```json
{
  "strategy": "maximize_sharpe_ratio",
  "securities": [
    {"ticker": "SPY", "current_weight": 25},
    {"ticker": "AGG", "current_weight": 25},
    {"ticker": "GLD", "current_weight": 25},
    {"ticker": "IEFA", "current_weight": 25}
  ],
  "constraints": {
    "min_weight": 0.05,
    "max_weight": 0.40,
    "min_dividend_yield": 1.0,
    "min_cagr": null,
    "volatility_range": null,
    "max_drawdown": null
  }
}
```

Current weights must sum to `100`. Constraint weights are decimal fractions, so `0.05` means `5%`.

The browser UI includes buttons for the six required assignment scenarios and renders allocation changes, metrics, factor betas, charts, and the raw JSON response.

Sample response:

```json
{
  "optimization_strategy": "maximize_sharpe_ratio",
  "allocation_changes": [
    {
      "ticker": "SPY",
      "security_name": "State Street SPDR S&P 500 ETF Trust",
      "current_weight": 25.0,
      "optimized_weight": 35.5,
      "change": 10.5
    }
  ],
  "portfolio_metrics": {
    "expected_return": 12.5,
    "volatility": 8.4,
    "sharpe_ratio": 1.48,
    "max_drawdown": 10.1,
    "sortino_ratio": 1.91,
    "calmar_ratio": 1.22,
    "cagr": 11.3
  },
  "factor_betas": {
    "current_portfolio": {"momentum": 0.12, "value": 0.08, "size": 0.11},
    "optimized_portfolio": {"momentum": 0.18, "value": 0.14, "size": 0.09}
  }
}
```

Actual API response example:

```json
{
  "optimization_strategy": "maximize_sharpe_ratio",
  "allocation_changes": [
    {
      "ticker": "SPY",
      "security_name": "State Street SPDR S&P 500 ETF Trust",
      "current_weight": 25,
      "optimized_weight": 40,
      "change": 15
    },
    {
      "ticker": "AGG",
      "security_name": "iShares Core US Aggregate Bond ETF",
      "current_weight": 25,
      "optimized_weight": 35.1946,
      "change": 10.1946
    },
    {
      "ticker": "GLD",
      "security_name": "SPDR Gold Shares",
      "current_weight": 25,
      "optimized_weight": 19.8054,
      "change": -5.1946
    },
    {
      "ticker": "IEFA",
      "security_name": "iShares Core MSCI EAFE ETF",
      "current_weight": 25,
      "optimized_weight": 5,
      "change": -20
    }
  ]
}
```

## Strategies

- `equal_weight`: assigns `1 / N` to each asset.
- `risk_parity`: minimizes deviation of each asset's risk contribution from equal contribution.
- `minimize_volatility`: minimizes `sqrt(w.T @ covariance @ w)`.
- `maximize_sharpe_ratio`: maximizes `(return - risk_free_rate) / volatility` by minimizing negative Sharpe.
- `minimize_drawdown`: minimizes historical maximum drawdown of weighted portfolio returns.
- `optimize_factor_exposure`: estimates asset factor betas and maximizes selected factor exposure subject to constraints.

## Additional Endpoints

- `POST /efficient-frontier`: returns risk-return frontier points.
- `POST /monte-carlo`: returns random portfolio simulations for scatter visualization.
- `POST /compare`: compares current allocation metrics with optimized metrics.
- `POST /allocation-chart`: returns pie-chart-ready current and optimized allocations.

## Formulas

- Portfolio return: `R_p = w.T @ R`
- Volatility: `sigma_p = sqrt(w.T @ covariance @ w)`
- Sharpe ratio: `(annual_return - risk_free_rate) / annual_volatility`
- Sortino ratio: `(annual_return - risk_free_rate) / downside_deviation`
- CAGR: `(ending_value / starting_value) ** (1 / years) - 1`
- Drawdown: `cumulative_return / running_peak - 1`
- Factor model: `portfolio_return = alpha + beta_momentum * Momentum + beta_value * Value + beta_size * Size + error`

## Tests

```bash
pytest
```

## Docker

```bash
docker build -t portfolio-optimizer .
docker run --rm -p 8000:8000 portfolio-optimizer
```

## Screenshots

### Swagger UI Documentation

![Swagger UI](screenshots/Screenshot%20from%202026-05-30%2019-07-34.png)

### API Optimization Response

![API Optimization Response](screenshots/Screenshot%20from%202026-05-30%2019-08-06.png)

### Browser UI - Optimization Results

![Browser UI Optimization](screenshots/Screenshot%20from%202026-05-30%2019-08-21.png)

### Efficient Frontier Visualization

![Efficient Frontier](screenshots/Screenshot%20from%202026-05-30%2019-08-39.png)

## Future Improvements

- Add authentication and request-level authorization
- Persist optimization runs and audit trails
- Add target-return and target-risk optimization modes
- Add richer factor target controls in the request schema
- Export optimization reports as PDF or Excel
