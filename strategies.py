"""
SLP (structure, liquidity, point of interest) and ICT setups.

Both return the same kind of dict as the CRT finder, or None. Entries are
zones: price may still have to come back to them.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

# A swing high or low needs this many lower or higher candles on each side.
SWING = 2
# A break older than this many candles is no longer a setup.
MAX_AGE = 40
# How many candles after a liquidity sweep structure may take to shift.
SHIFT_WINDOW = 12


def swings(df: pd.DataFrame, closed: int) -> tuple[list[int], list[int]]:
    """Positions of confirmed swing highs and swing lows among closed candles."""
    high, low = df["High"].to_numpy(), df["Low"].to_numpy()
    highs, lows = [], []
    for i in range(SWING, closed - SWING):
        around = slice(i - SWING, i + SWING + 1)
        if high[i] == high[around].max() and high[i] > high[i - SWING:i].max():
            highs.append(i)
        if low[i] == low[around].min() and low[i] < low[i - SWING:i].min():
            lows.append(i)
    return highs, lows


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Flip prices upside down, so one set of BUY rules also finds SELLs."""
    return pd.DataFrame(
        {"Open": -df["Open"], "High": -df["Low"], "Low": -df["High"], "Close": -df["Close"]},
        index=df.index,
    )


def unmirror(setup: dict) -> dict:
    low, high = setup["zone"]
    setup.update(side="SELL", zone=(-high, -low))
    for key in ("stop", "tp1", "tp2", "swept", "broken"):
        if setup.get(key) is not None:
            setup[key] = -setup[key]
    return setup


def follow(df: pd.DataFrame, zone: tuple[float, float], stop: float, formed: int) -> Optional[dict]:
    """Track a BUY zone from the candle after it formed. None once it is dead.

    TP1 is the high of the move away from the zone, TP2 the next swing high
    above it, or three times the risk when there is none.
    """
    low, top = zone
    risk = top - stop
    if risk <= 0:
        return None
    peak = float(df["High"].iloc[:formed + 1].iloc[-SHIFT_WINDOW:].max())
    filled = tp1_reached = False
    target = None
    highs, _ = swings(df, len(df))

    def next_target(first: float) -> float:
        above = [float(df["High"].iloc[i]) for i in highs if df["High"].iloc[i] > first]
        return above[-1] if above else max(top + 3 * risk, first + risk)

    for i in range(formed + 1, len(df)):
        candle = df.iloc[i]
        if candle["Low"] <= stop:
            return None
        if not filled and candle["Low"] <= top:
            filled, target = True, next_target(peak)
        elif filled:
            tp1_reached = tp1_reached or candle["High"] >= peak
            if candle["High"] >= target:
                return None
        else:
            peak = max(peak, float(candle["High"]))
    if peak <= top:
        return None

    price = float(df["Close"].iloc[-1])
    if not filled:
        status = "pending"
    elif price < low:
        status = "through zone"
    elif price <= top:
        status = "in zone"
    else:
        status = "left zone"
    return {
        "side": "BUY", "zone": (low, top), "stop": stop, "tp1": peak,
        "tp2": target if filled else next_target(peak),
        "tp1_reached": bool(tp1_reached), "status": status,
    }


def structure_breaks(df: pd.DataFrame, closed: int) -> list[tuple[str, int, int]]:
    """Every close beyond a swing point, as (direction, candle, swing) positions."""
    highs, lows = swings(df, closed)
    close = df["Close"].to_numpy()
    breaks, high, low = [], None, None
    for i in range(closed):
        # A swing is only known once the candles after it have closed.
        known = i - SWING - 1
        if known in highs:
            high = known
        if known in lows:
            low = known
        if high is not None and close[i] > df["High"].iloc[high]:
            breaks.append(("up", i, high))
            high = None
        if low is not None and close[i] < df["Low"].iloc[low]:
            breaks.append(("down", i, low))
            low = None
    return breaks


def slp_buy(df: pd.DataFrame, closed: int, broke: int, level: int) -> Optional[dict]:
    """Demand order block behind a bullish break of structure."""
    origin = level + int(df["Low"].iloc[level:broke + 1].to_numpy().argmin())
    block = next(
        (i for i in range(min(origin + 1, broke - 1), max(origin - 4, -1), -1)
         if df["Close"].iloc[i] < df["Open"].iloc[i]),
        origin,
    )
    zone = (float(df["Low"].iloc[block]), float(df["High"].iloc[block]))
    stop = min(zone[0], float(df["Low"].iloc[origin]))
    stop -= (zone[1] - stop) * 0.1  # a little room under the zone
    setup = follow(df, zone, stop, broke)
    if not setup:
        return None
    _, lows = swings(df, closed)
    earlier = [i for i in lows if i < origin]
    swept = None
    if earlier and df["Low"].iloc[origin] < df["Low"].iloc[earlier[-1]]:
        swept = float(df["Low"].iloc[earlier[-1]])
    setup.update(
        zone_name="Order block", zone_index=block, broken=float(df["High"].iloc[level]),
        swept=swept, sweep_index=origin if swept is not None else None,
    )
    return setup


def find_slp(df: pd.DataFrame, closed: int) -> Optional[dict]:
    """Trade with market structure, from the order block behind its latest break."""
    breaks = structure_breaks(df, closed)
    if not breaks:
        return None
    trend = breaks[-1][0]
    for direction, broke, level in reversed(breaks):
        # Stop at the last change of character: older zones are against the trend.
        if direction != trend or closed - broke > MAX_AGE:
            return None
        if direction == "up":
            setup = slp_buy(df, closed, broke, level)
        else:
            setup = slp_buy(mirror(df), closed, broke, level)
            setup = setup and unmirror(setup)
        if setup:
            return setup
    return None


def ict_buys(df: pd.DataFrame, closed: int) -> list[dict]:
    """Sweep of a swing low, then a structure shift that leaves a fair value gap."""
    highs, lows = swings(df, closed)
    high, low, close = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    found = []
    for swing in lows:
        sweep = next((i for i in range(swing + SWING + 1, closed) if low[i] < low[swing]), None)
        if sweep is None or closed - sweep > MAX_AGE:
            continue
        before = [i for i in highs if i < sweep]
        if not before:
            continue
        level = high[before[-1]]
        shift = next(
            (i for i in range(sweep + 1, min(sweep + SHIFT_WINDOW + 1, closed)) if close[i] > level), None
        )
        if shift is None:
            continue
        bottom = sweep + int(low[sweep:shift].argmin())
        # A gap: this candle's low stays above the high from two candles back.
        gaps = [i for i in range(bottom + 2, min(shift + 2, closed)) if low[i] > high[i - 2]]
        if not gaps:
            continue
        gap = gaps[0]
        setup = follow(df, (float(high[gap - 2]), float(low[gap])), float(low[bottom]), max(shift, gap))
        if not setup:
            continue
        setup.update(
            zone_name="Fair value gap", zone_index=gap - 1, broken=float(level),
            swept=float(low[swing]), sweep_index=bottom, shift=shift,
        )
        found.append(setup)
    return found


def find_ict(df: pd.DataFrame, closed: int) -> Optional[dict]:
    """The setup with the most recent structure shift, in either direction."""
    found = ict_buys(df, closed) + [unmirror(s) for s in ict_buys(mirror(df), closed)]
    return max(found, key=lambda s: s["shift"], default=None)


def liquidity(df: pd.DataFrame, closed: int) -> tuple[float, float]:
    """The nearest untouched swing high and low around price, to watch."""
    highs, lows = swings(df, closed)
    price = df["Close"].iloc[-1]
    above = [df["High"].iloc[i] for i in highs if df["High"].iloc[i] >= df["High"].iloc[i:].max() and df["High"].iloc[i] > price]
    below = [df["Low"].iloc[i] for i in lows if df["Low"].iloc[i] <= df["Low"].iloc[i:].min() and df["Low"].iloc[i] < price]
    recent = df.iloc[-20:]
    return (
        float(above[-1] if above else recent["High"].max()),
        float(below[-1] if below else recent["Low"].min()),
    )
