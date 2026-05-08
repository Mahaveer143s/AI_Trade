from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import requests
import yfinance as yf

from logger import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class StockQuote:
    symbol: str
    ticker: str
    company_name: str
    price: float
    change: float
    percent_change: float
    volume: int
    day_high: float | None = None
    day_low: float | None = None
    previous_close: float | None = None
    open_price: float | None = None
    source: str = "unknown"


class MarketDataClient:
    def __init__(
        self,
        period: str = "5d",
        interval: str = "5m",
        fallback_api_base_url: str = "http://65.0.104.9",
    ) -> None:
        self.period = period
        self.interval = interval
        self.fallback_api_base_url = fallback_api_base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                ),
                "Accept": "application/json,text/plain,*/*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": "https://www.nseindia.com/get-quotes/equity",
            }
        )

    @staticmethod
    def normalize_nse_symbol(symbol: str) -> str:
        symbol = symbol.strip().upper()
        if not symbol:
            return symbol
        return symbol if symbol.endswith(".NS") else f"{symbol}.NS"

    def fetch_intraday(self, symbol: str) -> Optional[pd.DataFrame]:
        nse_symbol = self.normalize_nse_symbol(symbol)
        try:
            df = yf.download(
                tickers=nse_symbol,
                period=self.period,
                interval=self.interval,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if df is None or df.empty:
                logger.warning("No market data received for %s", nse_symbol)
                return None

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            required = {"Open", "High", "Low", "Close", "Volume"}
            missing = required.difference(df.columns)
            if missing:
                logger.warning("Market data for %s missing columns: %s", nse_symbol, missing)
                return None

            df = df.dropna(subset=["Close", "Volume"]).copy()
            return df if len(df) >= 30 else None
        except Exception as exc:
            logger.exception("Failed to fetch market data for %s: %s", nse_symbol, exc)
            return None

    def fetch_quote(self, symbol: str, prefer_fallback: bool = False) -> Optional[StockQuote]:
        nse_symbol = self.normalize_nse_symbol(symbol)
        if prefer_fallback:
            nse_quote = self._fetch_nse_quote(nse_symbol)
            if nse_quote:
                return nse_quote

            logger.warning("NSE quote failed for %s. Trying Indian Stock Market API.", nse_symbol)
            fallback_quote = self._fetch_fallback_api_quote(nse_symbol)
            if fallback_quote:
                return fallback_quote
            logger.warning("Fallback API quote failed for %s. Trying Yahoo quote.", nse_symbol)
            return self._fetch_yfinance_quote(nse_symbol)

        yahoo_quote = self._fetch_yfinance_quote(nse_symbol)
        if yahoo_quote:
            return yahoo_quote

        logger.warning("Yahoo quote failed for %s. Trying NSE India quote.", nse_symbol)
        nse_quote = self._fetch_nse_quote(nse_symbol)
        if nse_quote:
            return nse_quote

        logger.warning("NSE quote failed for %s. Trying Indian Stock Market API.", nse_symbol)
        return self._fetch_fallback_api_quote(nse_symbol)

    def fetch_live_quote(self, symbol: str) -> Optional[StockQuote]:
        nse_symbol = self.normalize_nse_symbol(symbol)
        yahoo_quote = self._fetch_yfinance_quote(nse_symbol)
        if yahoo_quote:
            return yahoo_quote

        logger.warning("Live yfinance fast_info failed for %s. Trying yfinance 1m history.", nse_symbol)
        yahoo_history_quote = self._fetch_yfinance_history_quote(nse_symbol)
        if yahoo_history_quote:
            return yahoo_history_quote

        logger.warning("Live yfinance quote failed for %s. Trying NSE India quote.", nse_symbol)
        nse_quote = self._fetch_nse_quote(nse_symbol)
        if nse_quote:
            return nse_quote

        logger.warning("NSE India live quote failed for %s. Trying fallback API.", nse_symbol)
        return self._fetch_fallback_api_quote(nse_symbol)

    def fetch_quotes(self, symbols: list[str]) -> list[StockQuote]:
        quotes: list[StockQuote] = []
        for symbol in symbols:
            quote = self.fetch_quote(symbol)
            if quote:
                quotes.append(quote)
        return quotes

    def _fetch_yfinance_quote(self, symbol: str) -> Optional[StockQuote]:
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.fast_info
            price = self._fast_info_value(info, "lastPrice", "last_price")
            previous_close = self._fast_info_value(info, "previousClose", "previous_close")
            open_price = self._fast_info_value(info, "open")
            day_high = self._fast_info_value(info, "dayHigh", "day_high")
            day_low = self._fast_info_value(info, "dayLow", "day_low")
            volume = int(self._fast_info_value(info, "lastVolume", "last_volume") or 0)

            if price is None:
                return None

            change = price - previous_close if previous_close else 0.0
            percent_change = (change / previous_close * 100) if previous_close else 0.0
            return StockQuote(
                symbol=symbol.replace(".NS", ""),
                ticker=symbol,
                company_name=symbol.replace(".NS", ""),
                price=round(price, 2),
                change=round(change, 2),
                percent_change=round(percent_change, 2),
                volume=volume,
                day_high=day_high,
                day_low=day_low,
                previous_close=previous_close,
                open_price=open_price,
                source="yfinance",
            )
        except Exception as exc:
            logger.warning("Yahoo quote error for %s: %s", symbol, exc)
            return None

    def _fetch_yfinance_history_quote(self, symbol: str) -> Optional[StockQuote]:
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="1d", interval="1m")
            if df is None or df.empty:
                return None

            latest = df.dropna().iloc[-1]
            price = self._to_float(latest.get("Close"))
            if price is None:
                return None

            open_price = self._to_float(df.iloc[0].get("Open"))
            day_high = self._to_float(df["High"].max())
            day_low = self._to_float(df["Low"].min())
            volume = int(self._to_float(latest.get("Volume")) or 0)
            change = price - open_price if open_price else 0.0
            percent_change = (change / open_price * 100) if open_price else 0.0

            return StockQuote(
                symbol=symbol.replace(".NS", ""),
                ticker=symbol,
                company_name=symbol.replace(".NS", ""),
                price=round(price, 2),
                change=round(change, 2),
                percent_change=round(percent_change, 2),
                volume=volume,
                day_high=day_high,
                day_low=day_low,
                previous_close=None,
                open_price=open_price,
                source="yfinance-1m",
            )
        except Exception as exc:
            logger.warning("Yahoo 1m history quote error for %s: %s", symbol, exc)
            return None

    def _fetch_nse_quote(self, symbol: str) -> Optional[StockQuote]:
        clean_symbol = symbol.replace(".NS", "").replace(".BO", "")
        try:
            self.session.get("https://www.nseindia.com", timeout=8)
            response = self.session.get(
                "https://www.nseindia.com/api/quote-equity",
                params={"symbol": clean_symbol},
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            price_info = payload.get("priceInfo", {})
            security_info = payload.get("info", {})
            metadata = payload.get("metadata", {})

            price = self._to_float(price_info.get("lastPrice"))
            if price is None:
                logger.warning("NSE India response missing lastPrice for %s", symbol)
                return None

            previous_close = self._to_float(price_info.get("previousClose"))
            change = self._to_float(price_info.get("change")) or (
                price - previous_close if previous_close else 0.0
            )
            percent_change = self._to_float(price_info.get("pChange")) or (
                change / previous_close * 100 if previous_close else 0.0
            )
            volume = int(self._to_float(metadata.get("totalTradedVolume")) or 0)

            return StockQuote(
                symbol=clean_symbol,
                ticker=f"{clean_symbol}.NS",
                company_name=str(security_info.get("companyName") or clean_symbol),
                price=round(price, 2),
                change=round(change, 2),
                percent_change=round(percent_change, 2),
                volume=volume,
                day_high=self._to_float(price_info.get("intraDayHighLow", {}).get("max")),
                day_low=self._to_float(price_info.get("intraDayHighLow", {}).get("min")),
                previous_close=previous_close,
                open_price=self._to_float(price_info.get("open")),
                source="nse-india",
            )
        except Exception as exc:
            logger.warning("NSE India quote failed for %s: %s", symbol, exc)
            return None

    def _fetch_fallback_api_quote(self, symbol: str) -> Optional[StockQuote]:
        clean_symbol = symbol.replace(".NS", "")
        url = f"{self.fallback_api_base_url}/stock"
        try:
            response = requests.get(
                url,
                params={"symbol": symbol, "res": "num"},
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "success":
                logger.warning("Fallback API returned error for %s: %s", symbol, payload)
                return None

            data = payload.get("data", {})
            price = self._to_float(data.get("last_price"))
            if price is None:
                logger.warning("Fallback API missing last_price for %s", symbol)
                return None

            return StockQuote(
                symbol=str(payload.get("symbol") or clean_symbol),
                ticker=str(payload.get("ticker") or symbol),
                company_name=str(data.get("company_name") or clean_symbol),
                price=round(price, 2),
                change=round(self._to_float(data.get("change")) or 0.0, 2),
                percent_change=round(self._to_float(data.get("percent_change")) or 0.0, 2),
                volume=int(self._to_float(data.get("volume")) or 0),
                day_high=self._to_float(data.get("day_high")),
                day_low=self._to_float(data.get("day_low")),
                previous_close=self._to_float(data.get("previous_close")),
                open_price=self._to_float(data.get("open")),
                source="indian-stock-market-api",
            )
        except Exception as exc:
            logger.exception("Fallback API failed for %s via %s: %s", symbol, url, exc)
            return None

    @staticmethod
    def _to_float(value: object) -> float | None:
        try:
            if value is None:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    def _fast_info_value(self, info: object, *keys: str) -> float | None:
        for key in keys:
            try:
                if hasattr(info, "__getitem__"):
                    value = info[key]
                else:
                    value = getattr(info, key)
                parsed = self._to_float(value)
                if parsed is not None:
                    return parsed
            except Exception:
                continue
        return None
