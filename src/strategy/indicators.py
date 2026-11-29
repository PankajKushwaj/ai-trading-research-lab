from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.timeframe_manager import compute_previous_period_levels, tag_trading_sessions


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    return result.fillna(100.0).where(avg_loss == 0, result)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(series, fast) - ema(series, slow)
    sig_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - sig_line
    return macd_line, sig_line, hist


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std(ddof=0)
    return mid + std_mult * std, mid, mid - std_mult * std


def compute_causal_swings_and_structure(
    df: pd.DataFrame,
    left: int = 3,
    right: int = 3,
) -> pd.DataFrame:
    """Detect swing highs/lows and BOS/CHOCH with ZERO look-ahead bias.

    A pivot at index `k = i - right` is ONLY confirmed when bar `i` closes.
    """
    n = len(df)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()

    last_swing_high = np.full(n, np.nan)
    last_swing_low = np.full(n, np.nan)
    bos_bull = np.zeros(n, dtype=bool)
    bos_bear = np.zeros(n, dtype=bool)
    choch_bull = np.zeros(n, dtype=bool)
    choch_bear = np.zeros(n, dtype=bool)
    trend_dir = np.zeros(n, dtype=int)  # 1 = bullish, -1 = bearish, 0 = neutral

    cur_sh = np.nan
    cur_sl = np.nan
    sh_broken = False
    sl_broken = False
    cur_trend = 0

    for i in range(left + right, n):
        k = i - right
        win_h = highs[k - left : k + right + 1]
        win_l = lows[k - left : k + right + 1]

        if highs[k] == np.max(win_h) and np.sum(win_h == highs[k]) == 1:
            cur_sh = highs[k]
            sh_broken = False
        if lows[k] == np.min(win_l) and np.sum(win_l == lows[k]) == 1:
            cur_sl = lows[k]
            sl_broken = False

        last_swing_high[i] = cur_sh
        last_swing_low[i] = cur_sl

        # Break of structure / Change of character evaluated strictly at bar i close
        if not np.isnan(cur_sh) and not sh_broken and closes[i] > cur_sh:
            sh_broken = True
            if cur_trend == -1:
                choch_bull[i] = True
            else:
                bos_bull[i] = True
            cur_trend = 1
        elif not np.isnan(cur_sl) and not sl_broken and closes[i] < cur_sl:
            sl_broken = True
            if cur_trend == 1:
                choch_bear[i] = True
            else:
                bos_bear[i] = True
            cur_trend = -1

        trend_dir[i] = cur_trend

    return pd.DataFrame(
        {
            "swing_high": last_swing_high,
            "swing_low": last_swing_low,
            "bos_bull": bos_bull,
            "bos_bear": bos_bear,
            "choch_bull": choch_bull,
            "choch_bear": choch_bear,
            "structure_trend": trend_dir,
        },
        index=df.index,
    )


def compute_candlestick_and_fvg_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal candlestick patterns and 3-bar Fair Value Gaps."""
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]

    prev_o = o.shift(1)
    prev_c = c.shift(1)
    body = (c - o).abs()
    rng = (h - l).replace(0.0, np.nan)
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l

    bull_engulf = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
    bear_engulf = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
    bull_pinbar = (lower_wick >= 2.0 * body) & (upper_wick <= 0.3 * rng) & (c >= o)
    bear_pinbar = (upper_wick >= 2.0 * body) & (lower_wick <= 0.3 * rng) & (c <= o)

    # 3-candle FVG confirmed at candle i close (gap between bar i-2 and bar i)
    fvg_bull = l > h.shift(2)
    fvg_bear = h < l.shift(2)

    return pd.DataFrame(
        {
            "bullish_engulfing": bull_engulf.fillna(False),
            "bearish_engulfing": bear_engulf.fillna(False),
            "bullish_pinbar": bull_pinbar.fillna(False),
            "bearish_pinbar": bear_pinbar.fillna(False),
            "fvg_bull": fvg_bull.fillna(False),
            "fvg_bear": fvg_bear.fillna(False),
        },
        index=df.index,
    )


def enrich_market_data(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    ema_trend: int = 200,
    rsi_period: int = 14,
    atr_period: int = 14,
    swing_left: int = 3,
    swing_right: int = 3,
    rollover: str = "ny_close",
) -> pd.DataFrame:
    """Add causal technical, session, PDH/PDL, and market-structure columns."""
    out = compute_previous_period_levels(df, rollover=rollover)
    sessions = tag_trading_sessions(out["timestamp"])
    for col in sessions.columns:
        out[col] = sessions[col].to_numpy()

    out[f"ema_{ema_fast}"] = ema(out["close"], ema_fast)
    out[f"ema_{ema_slow}"] = ema(out["close"], ema_slow)
    out[f"ema_{ema_trend}"] = ema(out["close"], ema_trend)
    out["ema_fast"] = out[f"ema_{ema_fast}"]
    out["ema_slow"] = out[f"ema_{ema_slow}"]
    out["ema_trend"] = out[f"ema_{ema_trend}"]
    out["sma_20"] = sma(out["close"], 20)
    out["sma_50"] = sma(out["close"], 50)
    out["sma_200"] = sma(out["close"], 200)
    out["rsi"] = rsi(out["close"], rsi_period)
    out["atr"] = atr(out, atr_period)

    m_line, m_sig, m_hist = macd(out["close"])
    out["macd"] = m_line
    out["macd_signal"] = m_sig
    out["macd_hist"] = m_hist

    bb_u, bb_m, bb_l = bollinger_bands(out["close"])
    out["bb_upper"] = bb_u
    out["bb_mid"] = bb_m
    out["bb_lower"] = bb_l

    swings = compute_causal_swings_and_structure(out, left=swing_left, right=swing_right)
    for col in swings.columns:
        out[col] = swings[col].to_numpy()

    patterns = compute_candlestick_and_fvg_features(out)
    for col in patterns.columns:
        out[col] = patterns[col].to_numpy()

    # Causal PDH/PDL liquidity sweep flags on bar i close
    out["sweep_pdl_bull"] = (
        out["pdl"].notna()
        & (out["low"] < out["pdl"])
        & (out["close"] > out["pdl"])
    )
    out["sweep_pdh_bear"] = (
        out["pdh"].notna()
        & (out["high"] > out["pdh"])
        & (out["close"] < out["pdh"])
    )

    # Causal swing sweeps (compare current bar against prior confirmed swing)
    prev_sw_low = out["swing_low"].shift(1)
    prev_sw_high = out["swing_high"].shift(1)
    out["sweep_swing_low_bull"] = prev_sw_low.notna() & (out["low"] < prev_sw_low) & (out["close"] > prev_sw_low)
    out["sweep_swing_high_bear"] = prev_sw_high.notna() & (out["high"] > prev_sw_high) & (out["close"] < prev_sw_high)

    # Causal Order Blocks & active FVG zones (strictly forward-propagated from confirmation bar)
    n = len(out)
    bull_ob_lo = np.full(n, np.nan)
    bull_ob_hi = np.full(n, np.nan)
    bear_ob_lo = np.full(n, np.nan)
    bear_ob_hi = np.full(n, np.nan)
    bull_fvg_lo = np.full(n, np.nan)
    bull_fvg_hi = np.full(n, np.nan)
    bear_fvg_lo = np.full(n, np.nan)
    bear_fvg_hi = np.full(n, np.nan)

    o_arr = out["open"].to_numpy()
    h_arr = out["high"].to_numpy()
    l_arr = out["low"].to_numpy()
    c_arr = out["close"].to_numpy()
    bos_b = out["bos_bull"].to_numpy() | out["choch_bull"].to_numpy()
    bos_s = out["bos_bear"].to_numpy() | out["choch_bear"].to_numpy()
    fvg_b = out["fvg_bull"].to_numpy()
    fvg_s = out["fvg_bear"].to_numpy()

    cur_bob_l = cur_bob_h = cur_sob_l = cur_sob_h = np.nan
    cur_bfvg_l = cur_bfvg_h = cur_sfvg_l = cur_sfvg_h = np.nan
    for i in range(2, n):
        # Record active zones entering bar i (from <= i-1)
        bull_ob_lo[i], bull_ob_hi[i] = cur_bob_l, cur_bob_h
        bear_ob_lo[i], bear_ob_hi[i] = cur_sob_l, cur_sob_h
        bull_fvg_lo[i], bull_fvg_hi[i] = cur_bfvg_l, cur_bfvg_h
        bear_fvg_lo[i], bear_fvg_hi[i] = cur_sfvg_l, cur_sfvg_h

        # Update zones at bar i close for bars > i
        if bos_b[i]:
            for j in range(i - 1, max(-1, i - 12), -1):
                if c_arr[j] < o_arr[j]:
                    cur_bob_l, cur_bob_h = l_arr[j], h_arr[j]
                    break
        if bos_s[i]:
            for j in range(i - 1, max(-1, i - 12), -1):
                if c_arr[j] > o_arr[j]:
                    cur_sob_l, cur_sob_h = l_arr[j], h_arr[j]
                    break
        if fvg_b[i]:
            cur_bfvg_l, cur_bfvg_h = h_arr[i - 2], l_arr[i]
        if fvg_s[i]:
            cur_sfvg_l, cur_sfvg_h = h_arr[i], l_arr[i - 2]

    out["bull_ob_low"] = bull_ob_lo
    out["bull_ob_high"] = bull_ob_hi
    out["bear_ob_low"] = bear_ob_lo
    out["bear_ob_high"] = bear_ob_hi
    out["in_bull_ob"] = out["bull_ob_high"].notna() & (out["low"] <= out["bull_ob_high"]) & (out["close"] >= out["bull_ob_low"])
    out["in_bear_ob"] = out["bear_ob_low"].notna() & (out["high"] >= out["bear_ob_low"]) & (out["close"] <= out["bear_ob_high"])

    out["bull_fvg_low"] = bull_fvg_lo
    out["bull_fvg_high"] = bull_fvg_hi
    out["bear_fvg_low"] = bear_fvg_lo
    out["bear_fvg_high"] = bear_fvg_hi
    out["in_bull_fvg"] = out["bull_fvg_high"].notna() & (out["low"] <= out["bull_fvg_high"]) & (out["close"] >= out["bull_fvg_low"])
    out["in_bear_fvg"] = out["bear_fvg_low"].notna() & (out["high"] >= out["bear_fvg_low"]) & (out["close"] <= out["bear_fvg_high"])

    # Causal Support / Resistance levels from rolling confirmed pivots
    out["sr_support"] = out["swing_low"]
    out["sr_resistance"] = out["swing_high"]
    tol = out["atr"].fillna(0.0) * 0.5
    out["near_support"] = out["sr_support"].notna() & ((out["low"] - out["sr_support"]).abs() <= tol) & (out["close"] >= out["sr_support"])
    out["near_resistance"] = out["sr_resistance"].notna() & ((out["high"] - out["sr_resistance"]).abs() <= tol) & (out["close"] <= out["sr_resistance"])

    return out
