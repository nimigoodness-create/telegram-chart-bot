"""
Market data, CRT signals and MT5-style charts.
"""

from __future__ import annotations

import io
import json
import logging
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from strategies import find_ict, find_slp, liquidity

logger = logging.getLogger(__name__)


# MT5 timeframe name -> (history to download, Yahoo interval).
# Yahoo has no 4-hour candles that fit MT5, so H4 is built from 1-hour ones.
TIMEFRAMES = {
    "M1": ("7d", "1m"),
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
STRATEGIES = ("CRT", "SLP", "ICT")


# Names as MT5 shows them -> Yahoo names. Gold and silver use futures
# prices, which sit a little away from the spot price in MT5.
METALS = {"XAUUSD": "GC=F", "XAGUSD": "SI=F"}
CURRENCIES = {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"}
CRYPTO = {"BTC", "ETH", "SOL", "XRP", "BNB", "DOGE"}


def yahoo_symbol(symbol: str) -> str:
    if symbol in METALS:
        return METALS[symbol]
    base, quote = symbol[:-3], symbol[-3:]
    if base in CRYPTO and quote == "USD":
        return f"{base}-USD"
    if base in CURRENCIES and quote in CURRENCIES:
        return f"{symbol}=X"
    return symbol


def to_h4(df: pd.DataFrame) -> pd.DataFrame:
    how = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample("4h").agg(how).dropna()


TWELVE_DATA_INTERVALS = {
    "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h",
    "H4": "4h", "D1": "1day", "W1": "1week", "MN": "1month",
}


def spot_pair(symbol: str) -> Optional[str]:
    """XAUUSD -> XAU/USD for metals and forex, None for everything else."""
    base, quote = symbol[:-3], symbol[-3:]
    if symbol in METALS or (base in CURRENCIES and quote in CURRENCIES):
        return f"{base}/{quote}"
    return None


def fetch_spot(pair: str, timeframe: str, api_key: str) -> pd.DataFrame:
    """Live spot candles from Twelve Data, including the one still forming."""
    params = urllib.parse.urlencode({
        "symbol": pair, "interval": TWELVE_DATA_INTERVALS[timeframe],
        "outputsize": 200, "order": "asc", "timezone": "UTC",
    })
    request = urllib.request.Request(
        f"https://api.twelvedata.com/time_series?{params}",
        headers={"Authorization": f"apikey {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        payload = json.load(response)
    # Errors such as a rate limit come back as JSON with no candles.
    if not payload.get("values"):
        raise ValueError(payload.get("message", "no candles returned"))
    df = pd.DataFrame(payload["values"])
    df.index = pd.DatetimeIndex(pd.to_datetime(df["datetime"])).tz_localize("UTC")
    df = df.rename(columns=str.title)
    return df[["Open", "High", "Low", "Close"]].astype(float)


def fetch_data(symbol: str, timeframe: str = DEFAULT_TIMEFRAME) -> pd.DataFrame:
    """Download candles now; nothing is cached between requests."""
    pair = spot_pair(symbol)
    api_key = os.getenv("TWELVE_DATA_API_KEY")
    if pair and api_key:
        try:
            df = fetch_spot(pair, timeframe, api_key)
            df.attrs["source"] = "live spot"
            return df
        except Exception as e:
            logger.warning("Spot feed failed for %s %s, using Yahoo: %s", symbol, timeframe, e)
    period, interval = TIMEFRAMES[timeframe]
    ticker = yf.Ticker(yahoo_symbol(symbol))
    df = ticker.history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for {symbol}. Check the symbol (e.g. AAPL, BTC-USD, EURUSD=X).")
    df = df.dropna()
    # Yahoo sometimes sends a placeholder candle of zeros.
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df = to_h4(df) if timeframe == "H4" else df
    if symbol in METALS:
        df.attrs["source"] = "delayed futures, may not match your chart"
    else:
        df.attrs["source"] = "Yahoo, may be delayed"
    return df


@dataclass
class SignalResult:
    symbol: str
    timeframe: str
    signal: str  # BUY, SELL or WAIT
    price: float
    change_pct: float
    details: dict
    as_of: str
    strategy: str = "CRT"
    offset: float = 0.0  # added to the feed's prices to match the user's broker
    chart_bytes: Optional[bytes] = None


CANDLE_LENGTH = {
    "M1": pd.DateOffset(minutes=1),
    "M5": pd.DateOffset(minutes=5),
    "M15": pd.DateOffset(minutes=15),
    "M30": pd.DateOffset(minutes=30),
    "H1": pd.DateOffset(hours=1),
    "H4": pd.DateOffset(hours=4),
    "D1": pd.DateOffset(days=1),
    "W1": pd.DateOffset(weeks=1),
    "MN": pd.DateOffset(months=1),
}
# How many closed candles back a sweep still counts as a fresh setup.
SETUP_MAX_AGE = 3


def closed_count(df: pd.DataFrame, timeframe: str, now: Optional[pd.Timestamp] = None) -> int:
    """Number of finished candles. Only the newest one can still be forming."""
    now = now or pd.Timestamp.now(tz=df.index.tz)
    forming = df.index[-1] + CANDLE_LENGTH[timeframe] > now
    return len(df) - int(forming)


def find_crt(df: pd.DataFrame, closed: int) -> Optional[dict]:
    """Find the newest live Candle Range Theory setup.

    Candle 1 sets a range. Candle 2 takes out one side of it and closes back
    inside. That is a BUY after a sweep of the low and a SELL after a sweep of
    the high. The stop is the sweep wick, TP1 the middle of the range and TP2
    the other side. A setup is dropped once price reaches the stop or TP2.
    """
    for i in range(closed - 1, max(closed - 1 - SETUP_MAX_AGE, 0), -1):
        c1, c2 = df.iloc[i - 1], df.iloc[i]
        high, low = float(c1["High"]), float(c1["Low"])
        swept_high, swept_low = c2["High"] > high, c2["Low"] < low
        if swept_high == swept_low or not low < c2["Close"] < high:
            continue

        side = "BUY" if swept_low else "SELL"
        stop = float(c2["Low"] if swept_low else c2["High"])
        target = high if swept_low else low
        after = df.iloc[i + 1:]
        if side == "BUY":
            finished = (after["Low"] <= stop).any() or (after["High"] >= target).any()
        else:
            finished = (after["High"] >= stop).any() or (after["Low"] <= target).any()
        if finished:
            continue

        mid = (high + low) / 2
        reached_mid = (after["High"] >= mid).any() if side == "BUY" else (after["Low"] <= mid).any()
        return {
            "side": side, "range_index": i - 1, "range_high": high, "range_low": low,
            "stop": stop, "tp1": mid, "tp2": target, "tp1_reached": bool(reached_mid),
        }
    return None


def fmt_price(value: float) -> str:
    return f"{value:,.5f}" if abs(value) < 10 else f"{value:,.2f}"


BG = "#000000"
FG = "#d0d0d0"
GRID = "#3a4652"
UP = "#00c853"
DOWN = "#ff3d3d"


BLUE = "#29b6f6"


def crt_drawing(signal: str, details: dict):
    """The candle 1 range, its target and stop, as (zone, levels, marks)."""
    start = details["range_index"]
    low, high = details["range_low"], details["range_high"]
    levels = [("Range high", high, BLUE, "-", start), ("Range low", low, BLUE, "-", start)]
    if signal != "WAIT":
        # TP2 is the opposite side of the range, so label that line as the target.
        target = 0 if signal == "BUY" else 1
        levels[target] = ("TP2", details["tp2"], UP, "-", start)
        levels += [("TP1", details["tp1"], UP, "--", start), ("SL", details["stop"], DOWN, "--", start)]
    # "Sweep" goes on the swept side and "C1" on the other, so they never collide.
    marks = [(start, "C1", signal == "SELL")]
    if signal != "WAIT":
        marks.append((start + 1, "Sweep", signal == "BUY"))
    return (low, high, start), levels, marks


def zone_drawing(signal: str, details: dict):
    """An SLP or ICT entry zone and its levels, or the liquidity to watch."""
    if signal == "WAIT":
        first = details["range_index"]
        return None, [
            ("Liquidity", details["range_high"], BLUE, "--", first),
            ("Liquidity", details["range_low"], BLUE, "--", first),
        ], []
    low, high = details["zone"]
    first = details["zone_index"]
    levels = [
        ("Entry", high if signal == "BUY" else low, BLUE, "-", first),
        ("SL", details["stop"], DOWN, "--", first),
        ("TP1", details["tp1"], UP, "--", first),
        ("TP2", details["tp2"], UP, "-", first),
    ]
    marks = [(first, "OB" if details["zone_name"] == "Order block" else "FVG", signal == "BUY")]
    if details["sweep_index"] is not None:
        marks.append((details["sweep_index"], "Sweep", signal == "BUY"))
    return (low, high, first), levels, marks


def plot_chart(
    df: pd.DataFrame, symbol: str, signal: str, timeframe: str, details: dict, strategy: str = "CRT"
) -> bytes:
    """Draw MT5-style candles with the strategy's zone and trade levels."""
    offset = max(len(df) - 60, 0)
    df = df.iloc[offset:]
    # Plot by bar number so nights and weekends leave no gaps, as in MT5.
    x = np.arange(len(df))
    colors = np.where(df["Close"] >= df["Open"], UP, DOWN)

    fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG)
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linestyle=":", linewidth=0.8)
    ax.tick_params(colors=FG, labelsize=9, length=0)
    ax.yaxis.tick_right()
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_title(f"{symbol}, {timeframe}   {strategy}: {signal}", loc="left", color=FG, fontsize=13, fontweight="bold")

    ax.vlines(x, df["Low"], df["High"], colors=colors, linewidth=1)
    # A doji has no body height; give it a sliver so it still shows.
    min_body = (df["High"].max() - df["Low"].min()) * 0.003
    body = (df["Close"] - df["Open"]).abs().clip(lower=min_body)
    ax.bar(x, body, bottom=df[["Open", "Close"]].min(axis=1), color=colors, width=0.65)

    end = len(df) + 13  # room for the level labels
    if strategy == "CRT":
        zone, levels, marks = crt_drawing(signal, details)
    else:
        zone, levels, marks = zone_drawing(signal, details)

    if zone:
        low, high, first = zone
        first = max(first - offset, 0)
        ax.fill_between([first - 0.5, len(df)], low, high, color="#29b6f6", alpha=0.15, zorder=0)
    # Labels sit in empty space right of the candles, pushed apart when levels are close.
    values = [level[1] for level in levels]
    span = max(df["High"].max(), *values) - min(df["Low"].min(), *values)
    label_y = None
    for name, value, color, style, first in sorted(levels, key=lambda level: level[1]):
        ax.hlines(value, max(first - offset, 0) - 0.5, len(df), colors=color, linestyles=style, linewidth=1)
        label_y = value if label_y is None else max(value, label_y + span * 0.035)
        ax.text(len(df) + 0.5, label_y, f"{name} {fmt_price(value)}", va="center", fontsize=8, color=color)

    for index, label, below in marks:
        bar = index - offset
        if bar < 0:
            continue
        ax.annotate(
            label, xy=(bar, df["Low"].iloc[bar] if below else df["High"].iloc[bar]),
            xytext=(0, -14 if below else 8), textcoords="offset points",
            ha="center", fontsize=8, color=FG, fontweight="bold",
        )

    if timeframe in ("D1", "W1"):
        fmt = "%d %b %y"
    elif timeframe == "MN":
        fmt = "%b %Y"
    else:
        fmt = "%d %b %H:%M"
    ticks = np.linspace(0, len(df) - 1, min(6, len(df))).astype(int)
    ax.set_xticks(ticks, [df.index[i].strftime(fmt) for i in ticks])
    ax.set_xlim(-1, end)
    ax.margins(y=0.08)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


# A typed price further than this from the feed is a typo or the wrong symbol.
MAX_PRICE_GAP = 0.02


def analyze(
    symbol: str,
    timeframe: str = DEFAULT_TIMEFRAME,
    include_chart: bool = True,
    my_price: Optional[float] = None,
    offset: float = 0.0,
    strategy: str = "CRT",
) -> SignalResult:
    """Pass my_price to line prices up with the user's chart, or a saved offset."""
    symbol = symbol.upper().strip().lstrip("$")
    df = fetch_data(symbol, timeframe)
    if my_price is not None:
        latest = float(df["Close"].iloc[-1])
        if abs(my_price - latest) > latest * MAX_PRICE_GAP:
            raise ValueError(
                f"{fmt_price(my_price)} is too far from the latest {symbol} price "
                f"({fmt_price(latest)}). Check the number and symbol."
            )
        offset = my_price - latest
    if offset:
        # Every candle moves by the same amount, so the setup itself is unchanged.
        df[["Open", "High", "Low", "Close"]] += offset
    closed = closed_count(df, timeframe)
    if closed < 2:
        raise ValueError(f"Not enough candles for {symbol} on {timeframe}.")

    finder = {"CRT": find_crt, "SLP": find_slp, "ICT": find_ict}[strategy]
    setup = finder(df, closed)
    if setup:
        signal, details = setup["side"], setup
    else:
        # Nothing to trade yet: report the range to watch.
        last = df.iloc[closed - 1]
        signal = "WAIT"
        details = {
            "range_index": closed - 1,
            "range_high": float(last["High"]),
            "range_low": float(last["Low"]),
        }
        if strategy != "CRT":
            details["range_high"], details["range_low"] = liquidity(df, closed)
            details["range_index"] = max(len(df) - 40, 0)

    # Start time of the newest candle, so old data is visible in the reply.
    fmt = "%d %b %Y" if timeframe in ("D1", "W1", "MN") else "%d %b %H:%M %Z"
    as_of = f"{df.index[-1].strftime(fmt)} candle · {df.attrs['source']}"

    price = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])

    chart_bytes = None
    if include_chart:
        try:
            chart_bytes = plot_chart(df, symbol, signal, timeframe, details, strategy)
        except Exception:
            logger.exception("Chart failed for %s %s", symbol, timeframe)

    return SignalResult(
        symbol=symbol,
        timeframe=timeframe,
        signal=signal,
        price=price,
        change_pct=(price - prev_close) / prev_close * 100,
        details=details,
        as_of=as_of,
        offset=offset,
        strategy=strategy,
        chart_bytes=chart_bytes,
    )
