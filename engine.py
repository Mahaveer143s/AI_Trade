from __future__ import annotations

import json
import threading
import time
import csv
from dataclasses import asdict
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ai_engine import GeminiAIEngine
from data import MarketDataClient
from logger import get_logger
from news import NewsLayer
from strategy import EMARSIVolumeStrategy, StockCandidate, StrategyConfig, TradeSignal
from telegram_bot import TelegramBot


logger = get_logger(__name__)


def load_config(path: str = "config.json") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


class RiskController:
    def __init__(
        self,
        max_trades_per_day: int,
        max_trades_per_stock_per_day: int,
        cooldown_minutes: int,
        timezone: ZoneInfo,
    ) -> None:
        self.max_trades_per_day = max_trades_per_day
        self.max_trades_per_stock_per_day = max_trades_per_stock_per_day
        self.cooldown_seconds = cooldown_minutes * 60
        self.timezone = timezone
        self.current_day = date.today()
        self.total_trades = 0
        self.stock_trade_count: dict[str, int] = {}
        self.last_signal_time: dict[str, datetime] = {}

    def allow(self, signal: TradeSignal) -> bool:
        self._reset_if_new_day()
        if self.total_trades >= self.max_trades_per_day:
            return False
        if self.stock_trade_count.get(signal.stock, 0) >= self.max_trades_per_stock_per_day:
            return False
        last = self.last_signal_time.get(signal.stock)
        if last and (datetime.now(self.timezone) - last).total_seconds() < self.cooldown_seconds:
            return False
        return True

    def record(self, signal: TradeSignal) -> None:
        self._reset_if_new_day()
        self.total_trades += 1
        self.stock_trade_count[signal.stock] = self.stock_trade_count.get(signal.stock, 0) + 1
        self.last_signal_time[signal.stock] = datetime.now(self.timezone)

    def _reset_if_new_day(self) -> None:
        today = datetime.now(self.timezone).date()
        if today != self.current_day:
            self.current_day = today
            self.total_trades = 0
            self.stock_trade_count.clear()
            self.last_signal_time.clear()


class TradingEngine:
    def __init__(self, config_path: str = "config.json") -> None:
        self.config = load_config(config_path)
        self.timezone = ZoneInfo(self.config["market"]["timezone"])
        self.market_open = self._parse_time(self.config["market"]["open_time"])
        self.market_close = self._parse_time(self.config["market"]["close_time"])
        self.startup_time = self._parse_time(self.config["market"]["startup_message_time"])
        self.stop_message_time = self._parse_time(self.config["market"]["stop_message_time"])
        self.scan_interval = int(self.config["risk"]["scan_interval_seconds"])
        self.analysis_window_minutes = int(self.config["data"]["analysis_window_minutes"])
        self.symbols = self.config["data"]["default_symbols"]
        self.signals: list[dict[str, Any]] = []
        self.candidates: list[dict[str, Any]] = []
        self.recommendations: list[dict[str, Any]] = []
        self.price_history: dict[str, list[dict[str, Any]]] = {}
        self.last_scan_error: str = ""
        self.latest_report: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.startup_message_date: date | None = None
        self.stop_message_date: date | None = None
        self.report_date: date | None = None

        self.data_client = MarketDataClient(
            period=self.config["data"]["period"],
            interval=self.config["data"]["interval"],
            fallback_api_base_url=self.config["data"]["fallback_api_base_url"],
        )
        self.strategy = EMARSIVolumeStrategy(StrategyConfig(**self.config["strategy"]))
        self.ai_engine = GeminiAIEngine(self.config["ai"]["gemini_model"])
        self.news_layer = NewsLayer(
            self.ai_engine,
            max_symbols=int(self.config["ai"]["max_news_symbols"]),
        )
        self.telegram = TelegramBot(
            cooldown_minutes=int(self.config["risk"]["signal_cooldown_minutes"])
        )
        self.risk = RiskController(
            max_trades_per_day=int(self.config["risk"]["max_trades_per_day"]),
            max_trades_per_stock_per_day=int(self.config["risk"]["max_trades_per_stock_per_day"]),
            cooldown_minutes=int(self.config["risk"]["signal_cooldown_minutes"]),
            timezone=self.timezone,
        )

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self.run_forever, daemon=True)
        self.thread.start()
        logger.info("Trading engine thread started")

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10)

    def run_forever(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._send_startup_message_if_due()
                self._send_stop_message_if_due()
                if self.is_market_open():
                    self.scan_once()
                else:
                    logger.info("Market closed. Waiting for next scan window.")
            except Exception as exc:
                logger.exception("Engine loop error: %s", exc)
                self.last_scan_error = str(exc)
                self.telegram.send_critical_alert(f"Engine loop error: {exc}")
            self.stop_event.wait(self.scan_interval)

    def scan_once(self) -> list[TradeSignal]:
        selected_symbols = self.news_layer.select_symbols(self.symbols)
        generated: list[TradeSignal] = []
        candidates: list[StockCandidate] = []
        logger.info("Scanning symbols: %s", selected_symbols)

        for symbol in selected_symbols:
            quote = self.data_client.fetch_quote(symbol, prefer_fallback=True)
            if quote is None:
                message = f"No usable yfinance or fallback API quote data for {symbol}"
                logger.error(message)
                self.last_scan_error = message
                continue
            candidate = self.strategy.rank_from_quote(quote)
            candidates.append(candidate)

        ranked_candidates = sorted(
            candidates,
            key=lambda item: (item.setup_score, item.score, abs(item.percent_change), item.volume),
            reverse=True,
        )[:10]
        self._store_candidates(ranked_candidates)
        if ranked_candidates and ranked_candidates[0].setup_score >= self.config["strategy"]["minimum_score"]:
            self.telegram.send_best_candidate(ranked_candidates[0])
        if not ranked_candidates:
            self.telegram.send_critical_alert("No ranked stocks found in the latest scan.")

        for candidate in ranked_candidates[:5]:
            symbol = candidate.stock
            df = self.data_client.fetch_intraday(symbol)
            intraday_candidate = (
                self.strategy.rank_from_intraday(symbol, df, self.analysis_window_minutes)
                if df is not None
                else None
            )
            if intraday_candidate:
                self._merge_candidate(intraday_candidate)

            signal = self.strategy.generate_signal(symbol, df) if df is not None else None
            if signal is None:
                continue
            if not self.risk.allow(signal):
                logger.info("Risk controller blocked signal for %s", symbol)
                continue
            if not self.ai_engine.validate_trade(signal):
                logger.info("AI validation filter blocked signal for %s", symbol)
                continue

            ai_reason = self.ai_engine.explain_trade(signal)
            signal = TradeSignal(
                stock=signal.stock,
                signal=signal.signal,
                price=signal.price,
                score=signal.score,
                reason=signal.reason,
                ai_reason=ai_reason,
            )
            self.risk.record(signal)
            self.telegram.send_trade_signal(signal)
            self._store_signal(signal)
            generated.append(signal)

        return generated

    def get_signals(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(reversed(self.signals[-100:]))

    def get_candidates(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.candidates)

    def get_status(self) -> dict[str, Any]:
        now = datetime.now(self.timezone)
        return {
            "market_open": self.is_market_open(),
            "now": now.strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": str(self.timezone),
            "analysis_window_minutes": self.analysis_window_minutes,
            "last_scan_error": self.last_scan_error,
            "engine_running": bool(self.thread and self.thread.is_alive()),
            "latest_report": self.latest_report,
        }

    def get_performance(self) -> dict[str, Any]:
        reports = self._load_reports()
        if not reports:
            return {
                "status": "empty",
                "reports": [],
                "summary": {
                    "days": 0,
                    "total_recommendations": 0,
                    "average_accuracy": 0,
                    "best_day": None,
                    "worst_day": None,
                },
                "ai_tuning": self.ai_engine.suggest_strategy_tuning([]),
            }

        total_recommendations = sum(int(item.get("total_recommendations", 0)) for item in reports)
        average_accuracy = round(
            sum(float(item.get("direction_accuracy_percent", 0)) for item in reports) / len(reports),
            2,
        )
        best_day = max(reports, key=lambda item: float(item.get("direction_accuracy_percent", 0)))
        worst_day = min(reports, key=lambda item: float(item.get("direction_accuracy_percent", 0)))
        return {
            "status": "ok",
            "reports": reports,
            "summary": {
                "days": len(reports),
                "total_recommendations": total_recommendations,
                "average_accuracy": average_accuracy,
                "best_day": best_day,
                "worst_day": worst_day,
            },
            "ai_tuning": self.ai_engine.suggest_strategy_tuning(reports),
        }

    def get_intraday_focus(self) -> dict[str, Any]:
        candidate = self._best_candidate_payload()
        if not candidate:
            return {
                "status": "waiting",
                "message": "Waiting for top ranked stock setup.",
                **self.get_status(),
            }

        quote = self.data_client.fetch_live_quote(candidate["stock"])
        if quote:
            candidate["price"] = quote.price
            candidate["percent_change"] = quote.percent_change
            candidate["volume"] = quote.volume
            candidate["source"] = quote.source
            refreshed = self.strategy.rank_from_quote(quote)
            candidate["target_price"] = refreshed.target_price
            candidate["stop_loss"] = refreshed.stop_loss
            candidate["risk_reward"] = refreshed.risk_reward
            candidate["next_bias"] = refreshed.next_bias
            candidate["confidence"] = refreshed.confidence
            candidate["setup_score"] = refreshed.setup_score
            candidate["score"] = refreshed.score
            candidate["reason"] = refreshed.reason
            self._replace_live_candidate(candidate)
        else:
            self.last_scan_error = f"Live quote refresh failed for {candidate['stock']}"

        self._record_price_tick(candidate)
        candidate["history"] = self.price_history.get(candidate["stock"], [])[-60:]
        candidate["price_direction"] = self._price_direction(candidate["stock"])
        return {"status": "ok", "focus": candidate, **self.get_status()}

    def is_market_open(self) -> bool:
        now = datetime.now(self.timezone)
        if now.weekday() >= 5:
            return False
        return self.market_open <= now.time() <= self.market_close

    def _send_startup_message_if_due(self) -> None:
        now = datetime.now(self.timezone)
        if now.weekday() >= 5:
            return
        if self.startup_message_date == now.date():
            return
        if now.time() >= self.startup_time:
            self.telegram.send_startup_message()
            self.startup_message_date = now.date()

    def _send_stop_message_if_due(self) -> None:
        now = datetime.now(self.timezone)
        if now.weekday() >= 5:
            return
        if self.stop_message_date == now.date():
            return
        if now.time() >= self.stop_message_time:
            self.telegram.send_stop_message()
            report = self.generate_eod_report()
            if report:
                self.telegram.send_report_summary(
                    f"Date: {report['date']}\n"
                    f"Total recommendations: {report['total_recommendations']}\n"
                    f"Correct direction: {report['correct_direction']}\n"
                    f"Incorrect direction: {report['incorrect_direction']}\n"
                    f"Accuracy: {report['direction_accuracy_percent']}%\n"
                    f"JSON: {report['json_path']}\n"
                    f"CSV: {report['csv_path']}"
                )
            self.stop_message_date = now.date()

    def _store_signal(self, signal: TradeSignal) -> None:
        payload = asdict(signal)
        payload["direction"] = signal.direction
        payload["timestamp"] = datetime.now(self.timezone).strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            self.signals.append(payload)

    def _store_candidates(self, candidates: list[StockCandidate]) -> None:
        timestamp = datetime.now(self.timezone).strftime("%Y-%m-%d %H:%M:%S")
        payloads: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates, start=1):
            item = asdict(candidate)
            item["rank"] = index
            item["timestamp"] = timestamp
            if index <= 3:
                item["ai_reason"] = self.ai_engine.explain_candidate(candidate)
            payloads.append(item)

        with self.lock:
            self.candidates = payloads
            self._record_recommendations_locked(payloads)

    def _merge_candidate(self, candidate: StockCandidate) -> None:
        timestamp = datetime.now(self.timezone).strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            updated = [item for item in self.candidates if item["stock"] != candidate.stock]
            payload = asdict(candidate)
            payload["timestamp"] = timestamp
            updated.append(payload)
            updated.sort(
                key=lambda item: (
                    item.get("setup_score", 0),
                    item.get("score", 0),
                    abs(item.get("percent_change", 0)),
                    item.get("volume", 0),
                ),
                reverse=True,
            )
            for index, item in enumerate(updated[:10], start=1):
                item["rank"] = index
            self.candidates = updated[:10]
            self._record_recommendations_locked(self.candidates)

    def generate_eod_report(self, force: bool = False) -> dict[str, Any] | None:
        now = datetime.now(self.timezone)
        if not force and self.report_date == now.date():
            return self.latest_report

        with self.lock:
            recommendations = [dict(item) for item in self.recommendations]

        if not recommendations:
            logger.info("No recommendations available for EOD report.")
            return None

        report_rows: list[dict[str, Any]] = []
        for item in recommendations:
            quote = self.data_client.fetch_quote(item["stock"], prefer_fallback=True)
            exit_price = quote.price if quote else item.get("price")
            entry_price = float(item.get("entry_price") or item.get("price") or 0)
            signal = item.get("signal", "WATCH")
            pnl_points = round(float(exit_price) - entry_price, 2) if exit_price is not None else 0.0
            if signal == "BUY PUT":
                correct = exit_price < entry_price if exit_price is not None else False
                pnl_points = round(entry_price - float(exit_price), 2) if exit_price is not None else 0.0
            elif signal == "BUY CALL":
                correct = exit_price > entry_price if exit_price is not None else False
            else:
                correct = False

            report_rows.append(
                {
                    "timestamp": item.get("timestamp"),
                    "stock": item.get("stock"),
                    "signal": signal,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "target_price": item.get("target_price"),
                    "stop_loss": item.get("stop_loss"),
                    "setup_score": item.get("setup_score"),
                    "source": item.get("source"),
                    "correct_direction": correct,
                    "points_in_signal_direction": pnl_points,
                    "reason": item.get("reason"),
                }
            )

        total = len(report_rows)
        correct_count = sum(1 for row in report_rows if row["correct_direction"])
        incorrect_count = total - correct_count
        accuracy = round((correct_count / total * 100), 2) if total else 0.0

        report_dir = Path("reports")
        report_dir.mkdir(exist_ok=True)
        date_key = now.strftime("%Y-%m-%d")
        json_path = report_dir / f"eod_report_{date_key}.json"
        csv_path = report_dir / f"eod_report_{date_key}.csv"

        report = {
            "date": date_key,
            "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "total_recommendations": total,
            "correct_direction": correct_count,
            "incorrect_direction": incorrect_count,
            "direction_accuracy_percent": accuracy,
            "json_path": str(json_path),
            "csv_path": str(csv_path),
            "rows": report_rows,
            "note": "Correct direction means price moved in the recommended direction by report time. This is not proof of future profitability.",
        }

        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)

        self.report_date = now.date()
        self.latest_report = {key: value for key, value in report.items() if key != "rows"}
        logger.info("Generated EOD report: %s", json_path)
        return report

    def _load_reports(self) -> list[dict[str, Any]]:
        report_dir = Path("reports")
        if not report_dir.exists():
            return []
        reports: list[dict[str, Any]] = []
        for path in sorted(report_dir.glob("eod_report_*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                reports.append({key: value for key, value in payload.items() if key != "rows"})
            except Exception as exc:
                logger.warning("Unable to load report %s: %s", path, exc)
        return reports[-30:]

    def _record_recommendations_locked(self, candidates: list[dict[str, Any]]) -> None:
        seen_keys = {
            (item.get("stock"), item.get("signal"), item.get("timestamp"))
            for item in self.recommendations
        }
        for candidate in candidates:
            key = (candidate.get("stock"), candidate.get("signal"), candidate.get("timestamp"))
            if key in seen_keys:
                continue
            item = dict(candidate)
            item["entry_price"] = candidate.get("price")
            self.recommendations.append(item)
        self.recommendations = self.recommendations[-500:]

    def _best_candidate_payload(self) -> dict[str, Any] | None:
        with self.lock:
            if not self.candidates:
                return None
            return dict(self.candidates[0])

    def _record_price_tick(self, candidate: dict[str, Any]) -> None:
        symbol = candidate["stock"]
        tick = {
            "time": datetime.now(self.timezone).strftime("%H:%M:%S"),
            "price": candidate["price"],
        }
        history = self.price_history.setdefault(symbol, [])
        if not history or history[-1]["price"] != tick["price"] or history[-1]["time"] != tick["time"]:
            history.append(tick)
        self.price_history[symbol] = history[-120:]

    def _price_direction(self, symbol: str) -> str:
        history = self.price_history.get(symbol, [])
        if len(history) < 2:
            return "Waiting"
        latest = float(history[-1]["price"])
        previous = float(history[-2]["price"])
        if latest > previous:
            return "Moving up"
        if latest < previous:
            return "Moving down"
        return "Flat"

    def _replace_live_candidate(self, candidate: dict[str, Any]) -> None:
        with self.lock:
            updated = []
            replaced = False
            for item in self.candidates:
                if item.get("stock") == candidate.get("stock"):
                    merged = dict(item)
                    merged.update(candidate)
                    updated.append(merged)
                    replaced = True
                else:
                    updated.append(item)
            if not replaced:
                updated.append(candidate)
            updated.sort(
                key=lambda item: (
                    item.get("setup_score", 0),
                    item.get("score", 0),
                    abs(item.get("percent_change", 0)),
                    item.get("volume", 0),
                ),
                reverse=True,
            )
            for index, item in enumerate(updated[:10], start=1):
                item["rank"] = index
            self.candidates = updated[:10]

    @staticmethod
    def _parse_time(value: str) -> dt_time:
        return datetime.strptime(value, "%H:%M").time()


if __name__ == "__main__":
    engine = TradingEngine()
    engine.start()
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        engine.stop()
