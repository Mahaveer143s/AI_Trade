from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from data import StockQuote


@dataclass(frozen=True)
class StrategyConfig:
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 14
    rsi_bullish_min: float = 50
    rsi_bearish_max: float = 50
    volume_multiplier: float = 1.2
    minimum_score: int = 5


@dataclass(frozen=True)
class TradeSignal:
    stock: str
    signal: str
    price: float
    score: int
    reason: str
    ai_reason: str = ""

    @property
    def direction(self) -> str:
        return "CALL" if self.signal == "BUY CALL" else "PUT"


@dataclass(frozen=True)
class StockCandidate:
    stock: str
    company_name: str
    price: float
    signal: str
    score: int
    setup_score: float
    confidence: str
    target_price: float
    stop_loss: float
    risk_reward: float
    percent_change: float
    volume: int
    source: str
    reason: str
    candle_pattern: str = "Waiting for candles"
    next_bias: str = "Neutral"
    ai_reason: str = ""
    timestamp: str = ""


def calculate_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_indicators(df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    enriched = df.copy()
    enriched["EMA_FAST"] = enriched["Close"].ewm(span=config.ema_fast, adjust=False).mean()
    enriched["EMA_SLOW"] = enriched["Close"].ewm(span=config.ema_slow, adjust=False).mean()
    enriched["RSI"] = calculate_rsi(enriched["Close"], config.rsi_period)
    enriched["VOLUME_AVG"] = enriched["Volume"].rolling(window=20).mean()
    typical_price = (enriched["High"] + enriched["Low"] + enriched["Close"]) / 3
    cumulative_volume = enriched["Volume"].replace(0, np.nan).cumsum()
    enriched["VWAP"] = (typical_price * enriched["Volume"]).cumsum() / cumulative_volume
    return enriched


def detect_candlestick_pattern(df: pd.DataFrame) -> str:
    if df is None or len(df) < 2:
        return "Waiting for candles"

    latest = df.iloc[-1]
    previous = df.iloc[-2]
    open_price = float(latest["Open"])
    close = float(latest["Close"])
    high = float(latest["High"])
    low = float(latest["Low"])
    prev_open = float(previous["Open"])
    prev_close = float(previous["Close"])

    body = abs(close - open_price)
    candle_range = max(high - low, 0.01)
    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low

    if close > open_price and prev_close < prev_open and close >= prev_open and open_price <= prev_close:
        return "Bullish Engulfing"
    if close < open_price and prev_close > prev_open and close <= prev_open and open_price >= prev_close:
        return "Bearish Engulfing"
    if body <= candle_range * 0.12:
        return "Doji"
    if lower_wick >= body * 2 and upper_wick <= body:
        return "Hammer"
    if upper_wick >= body * 2 and lower_wick <= body:
        return "Shooting Star"
    if close > open_price:
        return "Bullish Candle"
    if close < open_price:
        return "Bearish Candle"
    return "Neutral Candle"


def price_plan(
    price: float,
    signal: str,
    percent_change: float,
    day_high: float | None = None,
    day_low: float | None = None,
) -> tuple[float, float, float]:
    move_pct = max(0.45, min(abs(percent_change) * 0.6, 1.8))
    stop_pct = max(0.3, min(move_pct * 0.55, 0.9))

    if day_high and day_low and day_high > day_low:
        range_pct = min(((day_high - day_low) / max(day_low, 0.01)) * 100, 2.2)
        move_pct = max(move_pct, range_pct * 0.45)
        stop_pct = max(stop_pct, range_pct * 0.25)

    if signal == "BUY PUT":
        target = price * (1 - move_pct / 100)
        stop_loss = price * (1 + stop_pct / 100)
    else:
        target = price * (1 + move_pct / 100)
        stop_loss = price * (1 - stop_pct / 100)

    risk = abs(price - stop_loss)
    reward = abs(target - price)
    risk_reward = reward / risk if risk else 0
    return round(target, 2), round(stop_loss, 2), round(risk_reward, 2)


class EMARSIVolumeStrategy:
    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> Optional[TradeSignal]:
        if df is None or df.empty or len(df) < 30:
            return None

        data = add_indicators(df, self.config).dropna()
        if len(data) < 2:
            return None

        latest = data.iloc[-1]
        previous = data.iloc[-2]

        price = float(latest["Close"])
        ema_fast = float(latest["EMA_FAST"])
        ema_slow = float(latest["EMA_SLOW"])
        vwap = float(latest["VWAP"])
        prev_fast = float(previous["EMA_FAST"])
        prev_slow = float(previous["EMA_SLOW"])
        rsi = float(latest["RSI"])
        volume = float(latest["Volume"])
        volume_avg = float(latest["VOLUME_AVG"])

        bullish_score = 0
        bearish_score = 0
        bullish_reasons: list[str] = []
        bearish_reasons: list[str] = []

        if ema_fast > ema_slow:
            bullish_score += 2
            bullish_reasons.append("fast EMA is above slow EMA")
        if ema_fast < ema_slow:
            bearish_score += 2
            bearish_reasons.append("fast EMA is below slow EMA")

        if prev_fast <= prev_slow and ema_fast > ema_slow:
            bullish_score += 1
            bullish_reasons.append("fresh bullish EMA crossover")
        if prev_fast >= prev_slow and ema_fast < ema_slow:
            bearish_score += 1
            bearish_reasons.append("fresh bearish EMA crossover")

        if rsi >= self.config.rsi_bullish_min:
            bullish_score += 2
            bullish_reasons.append(f"RSI momentum is bullish at {rsi:.1f}")
        if rsi <= self.config.rsi_bearish_max:
            bearish_score += 2
            bearish_reasons.append(f"RSI momentum is bearish at {rsi:.1f}")

        if volume_avg > 0 and volume >= volume_avg * self.config.volume_multiplier:
            bullish_score += 1
            bearish_score += 1
            bullish_reasons.append("volume confirms participation")
            bearish_reasons.append("volume confirms participation")

        if price > ema_fast:
            bullish_score += 1
            bullish_reasons.append("price is above fast EMA")
        if price < ema_fast:
            bearish_score += 1
            bearish_reasons.append("price is below fast EMA")

        if bullish_score >= self.config.minimum_score and bullish_score > bearish_score:
            return TradeSignal(
                stock=symbol,
                signal="BUY CALL",
                price=round(price, 2),
                score=bullish_score,
                reason="; ".join(bullish_reasons),
            )

        if bearish_score >= self.config.minimum_score and bearish_score > bullish_score:
            return TradeSignal(
                stock=symbol,
                signal="BUY PUT",
                price=round(price, 2),
                score=bearish_score,
                reason="; ".join(bearish_reasons),
            )

        return None

    def rank_from_intraday(
        self,
        symbol: str,
        df: pd.DataFrame,
        analysis_window_minutes: int,
    ) -> Optional[StockCandidate]:
        if df is None or df.empty or len(df) < 10:
            return None

        data = add_indicators(df, self.config).dropna()
        if data.empty:
            return None

        candles = max(2, analysis_window_minutes // 5)
        window = data.tail(candles)
        latest = data.iloc[-1]
        first = window.iloc[0]
        price = float(latest["Close"])
        start_price = float(first["Close"])
        move_pct = ((price - start_price) / start_price * 100) if start_price else 0.0
        volume = int(float(latest["Volume"]))
        volume_avg = float(latest["VOLUME_AVG"]) if latest["VOLUME_AVG"] else 0.0
        rsi = float(latest["RSI"])
        ema_fast = float(latest["EMA_FAST"])
        ema_slow = float(latest["EMA_SLOW"])

        score = 0
        reasons: list[str] = []
        signal = "WATCH"

        if ema_fast > ema_slow:
            score += 2
            signal = "BUY CALL"
            reasons.append("trend is above slow EMA")
        elif ema_fast < ema_slow:
            score += 2
            signal = "BUY PUT"
            reasons.append("trend is below slow EMA")

        if signal == "BUY CALL" and rsi >= self.config.rsi_bullish_min:
            score += 2
            reasons.append(f"RSI supports upside momentum at {rsi:.1f}")
        elif signal == "BUY PUT" and rsi <= self.config.rsi_bearish_max:
            score += 2
            reasons.append(f"RSI supports downside momentum at {rsi:.1f}")

        if volume_avg > 0 and volume >= volume_avg * self.config.volume_multiplier:
            score += 2
            reasons.append("latest volume is above average")

        if abs(move_pct) >= 0.25:
            score += 1
            reasons.append(f"{analysis_window_minutes} minute move is {move_pct:.2f}%")

        if signal == "BUY CALL" and price > ema_fast:
            score += 1
            reasons.append("price is holding above fast EMA")
        elif signal == "BUY PUT" and price < ema_fast:
            score += 1
            reasons.append("price is holding below fast EMA")

        if signal == "BUY CALL" and price > vwap:
            score += 2
            reasons.append("price is above VWAP")
        elif signal == "BUY PUT" and price < vwap:
            score += 2
            reasons.append("price is below VWAP")

        setup_score = round(score + min(abs(move_pct), 3), 2)
        target, stop_loss, risk_reward = price_plan(
            price=price,
            signal=signal,
            percent_change=move_pct,
            day_high=float(window["High"].max()),
            day_low=float(window["Low"].min()),
        )
        candle_pattern = detect_candlestick_pattern(window)
        next_bias = self._next_bias(signal, score, candle_pattern)
        return StockCandidate(
            stock=symbol,
            company_name=symbol.replace(".NS", ""),
            price=round(price, 2),
            signal=signal,
            score=score,
            setup_score=setup_score,
            confidence=self._confidence(setup_score),
            target_price=target,
            stop_loss=stop_loss,
            risk_reward=risk_reward,
            percent_change=round(move_pct, 2),
            volume=volume,
            source="yfinance-intraday",
            reason="; ".join(reasons) or "not enough confirmation yet",
            candle_pattern=candle_pattern,
            next_bias=next_bias,
        )

    def rank_from_quote(self, quote: StockQuote) -> StockCandidate:
        score = 0
        reasons: list[str] = []
        signal = "WATCH"

        if quote.percent_change > 0:
            score += 2
            signal = "BUY CALL"
            reasons.append(f"stock is positive by {quote.percent_change:.2f}%")
        elif quote.percent_change < 0:
            score += 2
            signal = "BUY PUT"
            reasons.append(f"stock is negative by {quote.percent_change:.2f}%")

        if abs(quote.percent_change) >= 0.75:
            score += 2
            reasons.append("meaningful intraday movement")
        elif abs(quote.percent_change) >= 0.35:
            score += 1
            reasons.append("moderate intraday movement")

        if quote.volume >= 1_000_000:
            score += 2
            reasons.append("strong traded volume")
        elif quote.volume >= 250_000:
            score += 1
            reasons.append("acceptable traded volume")

        if quote.day_high and quote.day_low and quote.day_high > quote.day_low:
            day_range = (quote.day_high - quote.day_low) / quote.day_low * 100
            if day_range >= 1:
                score += 1
                reasons.append("usable day range")
            range_position = (quote.price - quote.day_low) / (quote.day_high - quote.day_low)
            if signal == "BUY CALL" and range_position >= 0.65:
                score += 2
                reasons.append("price is trading near upper day range")
            elif signal == "BUY PUT" and range_position <= 0.35:
                score += 2
                reasons.append("price is trading near lower day range")

        if quote.open_price:
            open_move = (quote.price - quote.open_price) / quote.open_price * 100
            if signal == "BUY CALL" and open_move > 0:
                score += 1
                reasons.append("price is above open")
            elif signal == "BUY PUT" and open_move < 0:
                score += 1
                reasons.append("price is below open")

        target, stop_loss, risk_reward = price_plan(
            price=quote.price,
            signal=signal,
            percent_change=quote.percent_change,
            day_high=quote.day_high,
            day_low=quote.day_low,
        )
        next_bias = self._next_bias(signal, score, "Quote momentum")
        return StockCandidate(
            stock=quote.ticker,
            company_name=quote.company_name,
            price=quote.price,
            signal=signal,
            score=score,
            setup_score=round(score + min(abs(quote.percent_change), 3), 2),
            confidence=self._confidence(round(score + min(abs(quote.percent_change), 3), 2)),
            target_price=target,
            stop_loss=stop_loss,
            risk_reward=risk_reward,
            percent_change=quote.percent_change,
            volume=quote.volume,
            source=quote.source,
            reason="; ".join(reasons) or "quote available but setup is still developing",
            candle_pattern="Quote momentum",
            next_bias=next_bias,
        )

    @staticmethod
    def _next_bias(signal: str, score: int, candle_pattern: str) -> str:
        bullish_patterns = {"Bullish Engulfing", "Hammer", "Bullish Candle"}
        bearish_patterns = {"Bearish Engulfing", "Shooting Star", "Bearish Candle"}
        if signal == "BUY CALL" and (score >= 5 or candle_pattern in bullish_patterns):
            return "Upside bias"
        if signal == "BUY PUT" and (score >= 5 or candle_pattern in bearish_patterns):
            return "Downside bias"
        if candle_pattern == "Doji":
            return "Indecision"
        return "Neutral"

    @staticmethod
    def _confidence(setup_score: float) -> str:
        if setup_score >= 9:
            return "High"
        if setup_score >= 6:
            return "Medium"
        return "Low"
