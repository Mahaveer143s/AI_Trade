from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Optional

import requests

from logger import get_logger
from strategy import StockCandidate, TradeSignal


logger = get_logger(__name__)


class TelegramBot:
    def __init__(
        self,
        token: Optional[str] = None,
        chat_id: Optional[str] = None,
        cooldown_minutes: int = 15,
    ) -> None:
        self.token = token or os.getenv("TELEGRAM_TOKEN")
        self.chat_id = chat_id or os.getenv("CHAT_ID")
        self.cooldown = timedelta(minutes=cooldown_minutes)
        self.last_sent: dict[str, datetime] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send_startup_message(self) -> None:
        self.send_message("AI Trading Bot Started")

    def send_stop_message(self) -> None:
        self.send_message("AI Trading Bot Stopped")

    def send_critical_alert(self, message: str) -> None:
        self.send_message(f"Critical Bot Alert\n{message}")

    def send_report_summary(self, message: str) -> None:
        self.send_message(f"End of Day Trading Bot Report\n{message}")

    def send_trade_signal(self, signal: TradeSignal) -> bool:
        if not self.can_send(signal.stock):
            logger.info("Telegram cooldown active for %s", signal.stock)
            return False

        reason = signal.ai_reason or signal.reason
        message = (
            "Trading Signal\n"
            f"Stock: {signal.stock}\n"
            f"Signal: {signal.direction}\n"
            f"Price: {signal.price}\n"
            f"Score: {signal.score}\n"
            f"Reason: {reason}\n\n"
            "Risk note: This is a structured signal, not a profit guarantee."
        )
        sent = self.send_message(message)
        if sent:
            self.last_sent[signal.stock] = datetime.now()
        return sent

    def send_best_candidate(self, candidate: StockCandidate) -> bool:
        key = f"best:{candidate.stock}"
        if not self.can_send(key):
            logger.info("Telegram best-candidate cooldown active for %s", candidate.stock)
            return False

        message = (
            "Best Current Data Setup\n"
            f"Stock: {candidate.stock}\n"
            f"Signal: {candidate.signal}\n"
            f"Price: {candidate.price}\n"
            f"Target: {candidate.target_price}\n"
            f"Stop Loss: {candidate.stop_loss}\n"
            f"Risk/Reward: {candidate.risk_reward}\n"
            f"Setup Score: {candidate.setup_score}\n"
            f"Move: {candidate.percent_change}%\n"
            f"Pattern: {candidate.candle_pattern}\n"
            f"Data Source: {candidate.source}\n"
            f"Reason: {candidate.ai_reason or candidate.reason}\n\n"
            "Risk note: This is a data-ranked setup, not a profit guarantee."
        )
        sent = self.send_message(message)
        if sent:
            self.last_sent[key] = datetime.now()
        return sent

    def can_send(self, stock: str) -> bool:
        last = self.last_sent.get(stock)
        return last is None or datetime.now() - last >= self.cooldown

    def send_message(self, text: str) -> bool:
        if not self.enabled:
            logger.info("Telegram disabled. Message skipped: %s", text)
            return False

        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            response = requests.post(
                url,
                json={"chat_id": self.chat_id, "text": text},
                timeout=10,
            )
            response.raise_for_status()
            return True
        except Exception as exc:
            logger.exception("Telegram message failed: %s", exc)
            return False
