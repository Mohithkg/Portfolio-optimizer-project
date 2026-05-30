import hashlib
import json
from typing import Any

import numpy as np


def stable_cache_key(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    total = float(np.sum(weights))
    if total <= 0:
        raise ValueError("Weights must have a positive sum")
    return weights / total


def as_percent_dict(tickers: list[str], weights: np.ndarray) -> dict[str, float]:
    return {ticker: round(float(weight) * 100.0, 4) for ticker, weight in zip(tickers, weights)}

