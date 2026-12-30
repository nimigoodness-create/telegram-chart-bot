"""
Market chart analysis and signal generation.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

try:
    import pandas_ta as ta
except ImportError:
    ta = None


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


def fetch_data(symbol: str, period: str = "3mo", interval: str = "1d") -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for {symbol}. Check the symbol (e.g. AAPL, BTC-USD, EURUSD=X).")
    df = df.dropna()
    return df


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


def plot_chart(df: pd.DataFrame, symbol: str, signal: str) -> bytes:
    df = df.tail(90).copy()

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [3, 1, 1]}, sharex=True)
    fig.suptitle(f"{symbol} — Signal: {signal}", fontsize=14, fontweight="bold")

    ax1, ax2, ax3 = axes

    ax1.plot(df.index, df["Close"], label="Close", color="#1f77b4", linewidth=1.5)
    if "SMA_20" in df.columns:
        ax1.plot(df.index, df["SMA_20"], label="SMA 20", color="orange", alpha=0.8, linewidth=1)
    if "SMA_50" in df.columns:
        ax1.plot(df.index, df["SMA_50"], label="SMA 50", color="purple", alpha=0.8, linewidth=1)
    if "BB_Upper" in df.columns:
        ax1.fill_between(df.index, df["BB_Lower"], df["BB_Upper"], color="gray", alpha=0.15, label="Bollinger")
        ax1.plot(df.index, df["BB_Upper"], color="gray", alpha=0.4, linewidth=0.8)
        ax1.plot(df.index, df["BB_Lower"], color="gray", alpha=0.4, linewidth=0.8)
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(df.index, df["RSI"], color="#2ca02c", linewidth=1.2)
    ax2.axhline(70, color="red", linestyle="--", alpha=0.6, linewidth=0.8)
    ax2.axhline(30, color="green", linestyle="--", alpha=0.6, linewidth=0.8)
    ax2.axhline(50, color="gray", linestyle=":", alpha=0.4)
    ax2.set_ylabel("RSI")
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)

    ax3.plot(df.index, df["MACD"], label="MACD", color="#1f77b4", linewidth=1)
    ax3.plot(df.index, df["MACD_Signal"], label="Signal", color="orange", linewidth=1)
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in df["MACD_Hist"].fillna(0)]
    ax3.bar(df.index, df["MACD_Hist"], color=colors, alpha=0.6, width=0.8)
    ax3.axhline(0, color="black", linewidth=0.5)
    ax3.set_ylabel("MACD")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def analyze(
    symbol: str,
    period: str = "3mo",
    interval: str = "1d",
    include_chart: bool = True,
) -> SignalResult:
    symbol = symbol.upper().strip()
    df = fetch_data(symbol, period=period, interval=interval)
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
            chart_bytes = plot_chart(df, symbol, signal)
        except Exception:
            chart_bytes = None

    return SignalResult(
        symbol=symbol,
        timeframe=f"{period}/{interval}",
        signal=signal,
        confidence=confidence,
        price=price,
        change_pct=change_pct,
        summary=summary,
        details=details,
        chart_bytes=chart_bytes,
    )
