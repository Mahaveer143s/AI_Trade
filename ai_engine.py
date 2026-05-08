from __future__ import annotations

import json
import os
from typing import Iterable

import google.generativeai as genai

from logger import get_logger
from strategy import StockCandidate, TradeSignal


logger = get_logger(__name__)


class GeminiAIEngine:
    def __init__(self, model_name: str, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        self.model = None
        if self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(model_name)
            except Exception as exc:
                logger.exception("Failed to configure Gemini: %s", exc)

    @property
    def enabled(self) -> bool:
        return self.model is not None

    def select_trending_symbols(
        self,
        available_symbols: Iterable[str],
        max_symbols: int,
        market_context: str = "",
    ) -> list[str]:
        symbols = list(dict.fromkeys(available_symbols))
        if not self.enabled:
            return symbols[:max_symbols]

        prompt = (
            "You are an Indian equity market assistant. Select NSE stocks from the "
            "provided list that may be news-relevant today based on yesterday's "
            "market news, sector momentum, earnings, corporate actions, and broad "
            "market sentiment. Return strict JSON only "
            "in this format: {\"symbols\": [\"RELIANCE.NS\"]}. Do not include symbols "
            "outside the provided list. This is only a filter, not trading advice.\n\n"
            f"Symbols: {symbols}\n"
            f"Market context: {market_context or 'No external context provided.'}"
        )

        try:
            response = self.model.generate_content(prompt)
            text = (response.text or "").strip()
            payload = self._extract_json(text)
            selected = payload.get("symbols", [])
            valid = [symbol for symbol in selected if symbol in symbols]
            return valid[:max_symbols] or symbols[:max_symbols]
        except Exception as exc:
            logger.exception("Gemini stock selection failed: %s", exc)
            return symbols[:max_symbols]

    def explain_trade(self, signal: TradeSignal) -> str:
        fallback = (
            f"{signal.signal} because the rule-based EMA, RSI, and volume score is "
            f"{signal.score}. {signal.reason}."
        )
        if not self.enabled:
            return fallback

        prompt = (
            "Explain this intraday NSE options-style signal in 2 concise sentences. "
            "Do not promise profit, do not claim certainty, and clearly state that "
            "the deterministic strategy generated the signal while AI is only "
            "explaining it.\n\n"
            f"Stock: {signal.stock}\n"
            f"Signal: {signal.signal}\n"
            f"Price: {signal.price}\n"
            f"Score: {signal.score}\n"
            f"Rule reasons: {signal.reason}"
        )
        try:
            response = self.model.generate_content(prompt)
            return (response.text or fallback).strip()
        except Exception as exc:
            logger.exception("Gemini trade explanation failed: %s", exc)
            return fallback

    def explain_candidate(self, candidate: StockCandidate) -> str:
        fallback = (
            f"{candidate.signal} watchlist candidate because setup score is "
            f"{candidate.setup_score}. {candidate.reason}."
        )
        if not self.enabled:
            return fallback

        prompt = (
            "Explain this NSE intraday watchlist candidate in one short sentence. "
            "Do not promise profit, do not claim high accuracy, and say it is a "
            "data-based setup, not financial advice.\n\n"
            f"Stock: {candidate.stock}\n"
            f"Signal: {candidate.signal}\n"
            f"Price: {candidate.price}\n"
            f"Target: {candidate.target_price}\n"
            f"Stop loss: {candidate.stop_loss}\n"
            f"Setup score: {candidate.setup_score}\n"
            f"Move percent: {candidate.percent_change}\n"
            f"Candlestick pattern: {candidate.candle_pattern}\n"
            f"Volume: {candidate.volume}\n"
            f"Reason: {candidate.reason}"
        )
        try:
            response = self.model.generate_content(prompt)
            return (response.text or fallback).strip()
        except Exception as exc:
            logger.exception("Gemini candidate explanation failed: %s", exc)
            return fallback

    def validate_trade(self, signal: TradeSignal) -> bool:
        if not self.enabled:
            return True

        prompt = (
            "You are a conservative risk filter for an NSE intraday signal. The "
            "rule-based strategy has already made the decision. Reply with strict "
            "JSON only: {\"allow\": true} or {\"allow\": false}. Return false only "
            "when the signal appears clearly unsuitable because of obvious risk, "
            "contradictory context, or uncertainty in the provided facts. Do not "
            "invent market data.\n\n"
            f"Stock: {signal.stock}\n"
            f"Signal: {signal.signal}\n"
            f"Price: {signal.price}\n"
            f"Score: {signal.score}\n"
            f"Rule reasons: {signal.reason}"
        )
        try:
            response = self.model.generate_content(prompt)
            payload = self._extract_json((response.text or "").strip())
            return bool(payload.get("allow", True))
        except Exception as exc:
            logger.exception("Gemini trade validation failed: %s", exc)
            return True

    def suggest_strategy_tuning(self, reports: list[dict]) -> dict:
        fallback = {
            "status": "disabled" if not self.enabled else "fallback",
            "summary": "Gemini tuning is unavailable. Keep collecting reports and review weak symbols, low-confidence setups, and repeated wrong directions manually.",
            "suggestions": [
                "Prefer High or Medium confidence setups.",
                "Avoid low-volume stocks during the first scan.",
                "Compare accuracy by signal type before changing thresholds.",
            ],
        }
        if not self.enabled:
            return fallback

        compact_reports = []
        for report in reports[-5:]:
            compact_reports.append(
                {
                    "date": report.get("date"),
                    "total": report.get("total_recommendations"),
                    "accuracy": report.get("direction_accuracy_percent"),
                    "correct": report.get("correct_direction"),
                    "incorrect": report.get("incorrect_direction"),
                }
            )

        prompt = (
            "You are a cautious trading-system tuning assistant. Review these NSE "
            "paper-trading report summaries and suggest safe parameter or process "
            "improvements. Do not claim profit. Do not write code. Return strict "
            "JSON only with keys: summary, suggestions. suggestions must be an "
            "array of short strings.\n\n"
            f"Reports: {compact_reports}"
        )
        try:
            response = self.model.generate_content(prompt)
            payload = self._extract_json((response.text or "").strip())
            if payload.get("summary") and isinstance(payload.get("suggestions"), list):
                payload["status"] = "ok"
                return payload
            return fallback
        except Exception as exc:
            logger.exception("Gemini strategy tuning failed: %s", exc)
            return fallback

    @staticmethod
    def _extract_json(text: str) -> dict:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            return {}
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}
