import numpy as np


def validate_weight_sum_percent(weights: list[float], tolerance: float = 1e-4) -> None:
    total = float(sum(weights))
    if abs(total - 100.0) > tolerance:
        raise ValueError(f"Current weights must sum to 100%. Received {total:.4f}%")


def validate_available_tickers(requested: list[str], available: list[str]) -> None:
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"Missing return data for tickers: {', '.join(missing)}")


def validate_final_weights(weights: np.ndarray, min_weight: float, max_weight: float) -> None:
    if np.any(weights < min_weight - 1e-6) or np.any(weights > max_weight + 1e-6):
        raise ValueError("Optimized weights violate min_weight or max_weight")
    if abs(float(np.sum(weights)) - 1.0) > 1e-5:
        raise ValueError("Optimized weights do not sum to 100%")

