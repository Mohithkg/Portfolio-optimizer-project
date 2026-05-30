import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketData:
    fund_returns: pd.DataFrame
    factor_returns: pd.DataFrame
    metadata: pd.DataFrame


class ExcelDataLoader:
    """Loads and normalizes workbook data without requiring exact sheet names."""

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)

    def load(self) -> MarketData:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")

        sheets = pd.read_excel(self.file_path, sheet_name=None, engine="openpyxl")
        normalized = {
            name: self._normalize_columns(frame.dropna(how="all"))
            for name, frame in sheets.items()
            if not frame.empty
        }

        metadata = self._detect_metadata(normalized)
        fund_returns = self._detect_returns(normalized, ticker_candidates=("ticker", "symbol"))
        factor_returns = self._detect_returns(
            normalized,
            ticker_candidates=("index_ticker", "factor", "factor_name", "index", "ticker"),
            exclude=fund_returns.attrs.get("source_sheet"),
        )

        return MarketData(
            fund_returns=fund_returns.sort_index().dropna(how="all"),
            factor_returns=factor_returns.sort_index().dropna(how="all"),
            metadata=metadata,
        )

    @staticmethod
    def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame.columns = [
            str(column).strip().lower().replace(" ", "_").replace("-", "_")
            for column in frame.columns
        ]
        return frame

    def _detect_metadata(self, sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
        for sheet_name, frame in sheets.items():
            columns = set(frame.columns)
            if "ticker" in columns and any(col in columns for col in ("fund_name", "security_name", "name")):
                result = frame.copy()
                name_column = self._first_existing(result, ("security_name", "fund_name", "name"))
                result = result.rename(columns={name_column: "security_name"})
                if "dividend_yield" not in result.columns:
                    result["dividend_yield"] = 0.0
                result["ticker"] = result["ticker"].astype(str).str.upper().str.strip()
                result["security_name"] = result["security_name"].fillna(result["ticker"])
                result["dividend_yield"] = pd.to_numeric(result["dividend_yield"], errors="coerce").fillna(0.0)
                result = result[["ticker", "security_name", "dividend_yield"]].drop_duplicates("ticker")
                return result.set_index("ticker")

        raise ValueError("Unable to detect security metadata sheet")

    def _detect_returns(
        self,
        sheets: dict[str, pd.DataFrame],
        ticker_candidates: tuple[str, ...],
        exclude: str | None = None,
    ) -> pd.DataFrame:
        for sheet_name, frame in sheets.items():
            if sheet_name == exclude:
                continue

            columns = set(frame.columns)
            ticker_column = self._first_existing(frame, ticker_candidates, required=False)
            return_column = self._first_existing(
                frame,
                ("total_return", "return", "returns", "daily_return", "value"),
                required=False,
            )
            date_column = self._first_existing(frame, ("date", "as_of_date", "datetime"), required=False)
            if ticker_column and return_column and date_column:
                pivot = self._pivot_long_returns(frame, date_column, return_column, ticker_column)
                pivot.attrs["source_sheet"] = sheet_name
                return pivot

            if date_column and len(columns) >= 3:
                wide = frame.copy()
                wide[date_column] = self._parse_dates(wide[date_column])
                wide = wide.set_index(date_column)
                wide = wide.apply(pd.to_numeric, errors="coerce")
                if wide.shape[1] > 0:
                    wide.attrs["source_sheet"] = sheet_name
                    return wide.dropna(how="all")

        raise ValueError("Unable to detect return data sheet")

    def _pivot_long_returns(
        self,
        frame: pd.DataFrame,
        date_column: str,
        return_column: str,
        ticker_column: str,
    ) -> pd.DataFrame:
        clean = frame[[date_column, return_column, ticker_column]].copy()
        clean[date_column] = self._parse_dates(clean[date_column])
        clean[return_column] = pd.to_numeric(clean[return_column], errors="coerce")
        clean[ticker_column] = clean[ticker_column].astype(str).str.strip()
        clean = clean.dropna(subset=[date_column, return_column, ticker_column])
        pivot = clean.pivot_table(
            index=date_column,
            columns=ticker_column,
            values=return_column,
            aggfunc="mean",
        )
        pivot.columns = [str(column).upper().strip() for column in pivot.columns]
        return pivot

    @staticmethod
    def _parse_dates(series: pd.Series) -> pd.Series:
        if pd.api.types.is_datetime64_any_dtype(series):
            return pd.to_datetime(series, errors="coerce")
        numeric = pd.to_numeric(series, errors="coerce")
        parsed_numeric = pd.to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
        parsed_general = pd.to_datetime(series, errors="coerce")
        parsed_general.loc[numeric.notna()] = parsed_numeric.loc[numeric.notna()]
        return parsed_general

    @staticmethod
    def _first_existing(
        frame: pd.DataFrame,
        candidates: tuple[str, ...],
        required: bool = True,
    ) -> str | None:
        for candidate in candidates:
            if candidate in frame.columns:
                return candidate
        if required:
            raise ValueError(f"Missing required column. Expected one of: {candidates}")
        return None


@lru_cache(maxsize=4)
def load_market_data(file_path: str) -> MarketData:
    logger.info("Loading market data from %s", file_path)
    return ExcelDataLoader(Path(file_path)).load()
