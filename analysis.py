"""
Market chart analysis and signal generation.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


@dataclass
class SignalResult:
    symbol: str
    timeframe: str
    signal: str
    confidence: float
    price: float
    change_pct: float
    summary: str
    details: dict
    chart_bytes: Optional[bytes] = None


# MT5 timeframe name -> (history to download, Yahoo interval).
# Yahoo has no 4-hour candles that fit MT5, so H4 is built from 1-hour ones.
TIMEFRAMES = {
    "M1": ("5d", "1m"),
    "M5": ("1mo", "5m"),
    "M15": ("1mo", "15m"),
    "M30": ("1mo", "30m"),
    "H1": ("3mo", "1h"),
    "H4": ("1y", "1h"),
    "D1": ("1y", "1d"),
    "W1": ("5y", "1wk"),
    "MN": ("10y", "1mo"),
}
DEFAULT_TIMEFRAME = "D1"


def to_h4(df: pd.DataFrame) -> pd.DataFrame:
    how = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample("4h").agg(how).dropna()


def fetch_data(symbol: str, timeframe: str = DEFAULT_TIMEFRAME) -> pd.DataFrame:
    period, interval = TIMEFRAMES[timeframe]
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for {symbol}. Check the symbol (e.g. AAPL, BTC-USD, EURUSD=X).")
    df = df.dropna()
    return to_h4(df) if timeframe == "H4" else df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]

    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    df["BB_Mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - close.shift()).abs()
    low_close = (df["Low"] - close.shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    if "Volume" in df.columns:
        df["Vol_SMA"] = df["Volume"].rolling(20).mean()

    return df


def generate_signal(df: pd.DataFrame) -> tuple[str, float, dict]:
    if len(df) < 50:
        return "NEUTRAL", 0.0, {"error": "Not enough data for reliable analysis"}

    last = df.iloc[-1]
    prev = df.iloc[-2]

    score = 0.0
    reasons = []

    rsi = last["RSI"]
    if pd.notna(rsi):
        if rsi < 30:
            score += 2.0
            reasons.append(f"RSI oversold ({rsi:.1f})")
        elif rsi < 40:
            score += 1.0
            reasons.append(f"RSI low ({rsi:.1f})")
        elif rsi > 70:
            score -= 2.0
            reasons.append(f"RSI overbought ({rsi:.1f})")
        elif rsi > 60:
            score -= 1.0
            reasons.append(f"RSI high ({rsi:.1f})")
        else:
            reasons.append(f"RSI neutral ({rsi:.1f})")

    if pd.notna(last["MACD"]) and pd.notna(last["MACD_Signal"]):
        if last["MACD"] > last["MACD_Signal"] and prev["MACD"] <= prev["MACD_Signal"]:
            score += 2.5
            reasons.append("MACD bullish crossover")
        elif last["MACD"] < last["MACD_Signal"] and prev["MACD"] >= prev["MACD_Signal"]:
            score -= 2.5
            reasons.append("MACD bearish crossover")
        elif last["MACD_Hist"] > 0 and last["MACD_Hist"] > prev["MACD_Hist"]:
            score += 1.0
            reasons.append("MACD histogram rising (bullish)")
        elif last["MACD_Hist"] < 0 and last["MACD_Hist"] < prev["MACD_Hist"]:
            score -= 1.0
            reasons.append("MACD histogram falling (bearish)")

    if pd.notna(last["SMA_20"]) and pd.notna(last["SMA_50"]):
        if last["Close"] > last["SMA_20"] > last["SMA_50"]:
            score += 1.5
            reasons.append("Price above SMA20 > SMA50 (uptrend)")
        elif last["Close"] < last["SMA_20"] < last["SMA_50"]:
            score -= 1.5
            reasons.append("Price below SMA20 < SMA50 (downtrend)")
        elif last["SMA_20"] > last["SMA_50"]:
            score += 0.5
            reasons.append("SMA20 above SMA50")
        else:
            score -= 0.5
            reasons.append("SMA20 below SMA50")

    if pd.notna(last["BB_Lower"]) and pd.notna(last["BB_Upper"]):
        if last["Close"] <= last["BB_Lower"]:
            score += 1.5
            reasons.append("Price at/below lower Bollinger Band")
        elif last["Close"] >= last["BB_Upper"]:
            score -= 1.5
            reasons.append("Price at/above upper Bollinger Band")

    if "Volume" in df.columns and "Vol_SMA" in df.columns:
        if pd.notna(last["Vol_SMA"]) and last["Vol_SMA"] > 0:
            vol_ratio = last["Volume"] / last["Vol_SMA"]
            if vol_ratio > 1.5 and score > 0:
                score += 0.5
                reasons.append(f"High volume confirmation ({vol_ratio:.1f}x avg)")
            elif vol_ratio > 1.5 and score < 0:
                score -= 0.5
                reasons.append(f"High volume on sell side ({vol_ratio:.1f}x avg)")

    abs_score = abs(score)
    confidence = min(95.0, 40.0 + abs_score * 12.0)

    if score >= 3.0:
        signal = "BUY"
    elif score <= -3.0:
        signal = "SELL"
    elif score >= 1.5:
        signal = "BUY"
        confidence = max(50.0, confidence - 10)
    elif score <= -1.5:
        signal = "SELL"
        confidence = max(50.0, confidence - 10)
    else:
        signal = "HOLD"
        confidence = max(30.0, 60.0 - abs_score * 5)

    details = {
        "score": round(score, 2),
        "rsi": round(float(rsi), 2) if pd.notna(rsi) else None,
        "macd": round(float(last["MACD"]), 4) if pd.notna(last["MACD"]) else None,
        "macd_signal": round(float(last["MACD_Signal"]), 4) if pd.notna(last["MACD_Signal"]) else None,
        "sma20": round(float(last["SMA_20"]), 4) if pd.notna(last["SMA_20"]) else None,
        "sma50": round(float(last["SMA_50"]), 4) if pd.notna(last["SMA_50"]) else None,
        "bb_upper": round(float(last["BB_Upper"]), 4) if pd.notna(last["BB_Upper"]) else None,
        "bb_lower": round(float(last["BB_Lower"]), 4) if pd.notna(last["BB_Lower"]) else None,
        "reasons": reasons,
    }
    return signal, confidence, details


BG = "#000000"
FG = "#d0d0d0"
GRID = "#3a4652"
UP = "#00c853"
DOWN = "#ff3d3d"


def plot_chart(df: pd.DataFrame, symbol: str, signal: str, timeframe: str) -> bytes:
    """Draw an MT5-style candlestick chart with RSI and MACD panes."""
    df = df.tail(100)
    # Plot by bar number so nights and weekends leave no gaps, as in MT5.
    x = np.arange(len(df))
    colors = np.where(df["Close"] >= df["Open"], UP, DOWN)

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9), sharex=True, facecolor=BG,
        gridspec_kw={"height_ratios": [3.4, 1, 1], "hspace": 0.04},
    )
    ax1, ax2, ax3 = axes
    for ax in axes:
        ax.set_facecolor(BG)
        ax.grid(True, color=GRID, linestyle=":", linewidth=0.8)
        ax.tick_params(colors=FG, labelsize=9, length=0)
        ax.yaxis.tick_right()
        for spine in ax.spines.values():
            spine.set_color(GRID)

    ax1.set_title(f"{symbol}, {timeframe}   {signal}", loc="left", color=FG, fontsize=13, fontweight="bold")
    ax1.vlines(x, df["Low"], df["High"], colors=colors, linewidth=1)
    # A doji has no body height; give it a sliver so it still shows.
    min_body = (df["High"].max() - df["Low"].min()) * 0.003
    body = (df["Close"] - df["Open"]).abs().clip(lower=min_body)
    ax1.bar(x, body, bottom=df[["Open", "Close"]].min(axis=1), color=colors, width=0.65)
    ax1.plot(x, df["SMA_20"], label="SMA 20", color="#ffb300", linewidth=1)
    ax1.plot(x, df["SMA_50"], label="SMA 50", color="#29b6f6", linewidth=1)
    ax1.plot(x, df["BB_Upper"], label="Bollinger", color="#78909c", linewidth=0.8)
    ax1.plot(x, df["BB_Lower"], color="#78909c", linewidth=0.8)
    ax1.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG)

    # Current price line and tag on the right-hand scale.
    price = float(df["Close"].iloc[-1])
    ax1.axhline(price, color="#9e9e9e", linewidth=0.7, zorder=0.8)
    ax1.annotate(
        f"{price:,.5f}" if price < 10 else f"{price:,.2f}",
        xy=(1, price), xycoords=("axes fraction", "data"), xytext=(3, 0),
        textcoords="offset points", va="center", fontsize=9, color=BG,
        bbox={"boxstyle": "square,pad=0.2", "fc": colors[-1], "ec": "none"},
    )

    ax2.plot(x, df["RSI"], color="#29b6f6", linewidth=1)
    for level in (30, 70):
        ax2.axhline(level, color="#78909c", linestyle="--", linewidth=0.8)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([30, 70])
    ax2.text(0.008, 0.82, "RSI(14)", transform=ax2.transAxes, color=FG, fontsize=8)

    ax3.bar(x, df["MACD_Hist"].fillna(0), color="#b0bec5", width=0.5)
    ax3.plot(x, df["MACD"], color="#29b6f6", linewidth=1)
    ax3.plot(x, df["MACD_Signal"], color=DOWN, linestyle="--", linewidth=1)
    ax3.text(0.008, 0.82, "MACD(12,26,9)", transform=ax3.transAxes, color=FG, fontsize=8)

    if timeframe in ("D1", "W1"):
        fmt = "%d %b %y"
    elif timeframe == "MN":
        fmt = "%b %Y"
    else:
        fmt = "%d %b %H:%M"
    ticks = np.linspace(0, len(df) - 1, min(6, len(df))).astype(int)
    ax3.set_xticks(ticks, [df.index[i].strftime(fmt) for i in ticks])
    ax3.set_xlim(-1, len(df) + 1)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def analyze(
    symbol: str,
    timeframe: str = DEFAULT_TIMEFRAME,
    include_chart: bool = True,
) -> SignalResult:
    symbol = symbol.upper().strip()
    df = fetch_data(symbol, timeframe)
    df = add_indicators(df)

    signal, confidence, details = generate_signal(df)

    last = df.iloc[-1]
    prev_close = df.iloc[-2]["Close"] if len(df) > 1 else last["Close"]
    price = float(last["Close"])
    change_pct = ((price - float(prev_close)) / float(prev_close)) * 100

    reasons_text = "\n".join(f"• {r}" for r in details.get("reasons", []))
    summary = (
        f"**{symbol}** @ ${price:,.4f} ({change_pct:+.2f}%)\n"
        f"Signal: **{signal}** (confidence {confidence:.0f}%)\n\n"
        f"{reasons_text}"
    )

    chart_bytes = None
    if include_chart:
        try:
            chart_bytes = plot_chart(df, symbol, signal, timeframe)
        except Exception:
            logger.exception("Chart failed for %s %s", symbol, timeframe)
            chart_bytes = None

    return SignalResult(
        symbol=symbol,
        timeframe=timeframe,
        signal=signal,
        confidence=confidence,
        price=price,
        change_pct=change_pct,
        summary=summary,
        details=details,
        chart_bytes=chart_bytes,
    )
