import pandas as pd
import pytest

from app.models.request_models import PortfolioConstraints, SecurityInput
from app.services.constraint_service import ConstraintService


def test_weight_sum_validation_rejects_invalid_current_weights():
    securities = [
        SecurityInput(ticker="AAA", current_weight=40),
        SecurityInput(ticker="BBB", current_weight=40),
    ]
    returns = pd.DataFrame({"AAA": [0.01] * 40, "BBB": [0.02] * 40})

    with pytest.raises(ValueError, match="sum to 100"):
        ConstraintService().validate_request(securities, PortfolioConstraints(), returns)


def test_infeasible_min_weight_is_rejected():
    securities = [
        SecurityInput(ticker="AAA", current_weight=50),
        SecurityInput(ticker="BBB", current_weight=50),
    ]
    returns = pd.DataFrame({"AAA": [0.01] * 40, "BBB": [0.02] * 40})

    with pytest.raises(ValueError, match="min_weight"):
        ConstraintService().validate_request(
            securities,
            PortfolioConstraints(min_weight=0.6, max_weight=1.0),
            returns,
        )

