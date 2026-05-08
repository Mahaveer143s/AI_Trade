from __future__ import annotations

from typing import Iterable

import yfinance as yf

from ai_engine import GeminiAIEngine
from logger import get_logger


logger = get_logger(__name__)


class NewsLayer:
    def __init__(self, ai_engine: GeminiAIEngine, max_symbols: int) -> None:
        self.ai_engine = ai_engine
        self.max_symbols = max_symbols

    def select_symbols(self, symbols: Iterable[str]) -> list[str]:
        symbol_list = list(dict.fromkeys(symbols))
        if not self.ai_engine.enabled:
            logger.info("Gemini disabled. Using configured symbols without news filtering.")
            return symbol_list[: self.max_symbols]

        context = self._collect_market_context(symbol_list[:10])
        selected = self.ai_engine.select_trending_symbols(
            symbol_list,
            max_symbols=self.max_symbols,
            market_context=context,
        )
        return selected or symbol_list[: self.max_symbols]

    def _collect_market_context(self, symbols: list[str]) -> str:
        headlines: list[str] = []
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                for item in (ticker.news or [])[:2]:
                    title = item.get("title")
                    publisher = item.get("publisher")
                    if title:
                        headlines.append(f"{symbol}: {title} ({publisher or 'source unknown'})")
            except Exception as exc:
                logger.debug("Unable to collect news for %s: %s", symbol, exc)
        return "\n".join(headlines[:20])
