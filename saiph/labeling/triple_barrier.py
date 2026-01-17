"""Triple Barrier Labeler implementation."""

import numpy as np
import pandas as pd
from typing import Literal
from saiph.config import TripleBarrierLabelerConfig, EntryRef


def _compute_true_range(df: pd.DataFrame) -> pd.Series:
    """
    Compute True Range (TR) for each bar.
    
    TR[t] = max(high[t]-low[t], abs(high[t]-close[t-1]), abs(low[t]-close[t-1]))
    """
    high_low = df['high'] - df['low']
    high_close_prev = abs(df['high'] - df['close'].shift(1))
    low_close_prev = abs(df['low'] - df['close'].shift(1))
    
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    return tr


def _compute_atr_wilder(tr: pd.Series, period: int) -> pd.Series:
    """
    Compute ATR using Wilder's smoothing (RMA - Rolling Moving Average).
    
    True Range (TR) is already computed with shift(1) for previous close.
    TR[0] will be NaN or invalid since close[-1] doesn't exist.
    
    Initialization:
    - atr[0:period-1] = NaN (warmup period, no ATR available)
    - atr[period-1] = SMA(TR[1:period+1]) = mean of first `period` valid TR values
      (excludes TR[0] which depends on missing prev close)
    - For i >= period:
        atr[i] = (atr[i-1] * (period - 1) + TR[i]) / period
    
    Args:
        tr: True Range series (may have NaN at index 0)
        period: ATR period (e.g., 14)
    
    Returns:
        ATR series with NaN for indices < period-1
    """
    atr = pd.Series(index=tr.index, dtype=float)
    
    if len(tr) < period:
        # Not enough data for ATR
        return atr
    
    # Initialize: use first `period` valid TR values (TR[1] through TR[period])
    # This gives us exactly `period` values for the initial SMA
    # TR[0] is excluded because it depends on close[-1] which doesn't exist
    initial_atr = tr.iloc[1:period + 1].mean()
    atr.iloc[period - 1] = initial_atr
    
    # Compute subsequent ATR values using Wilder's smoothing formula
    for i in range(period, len(tr)):
        atr.iloc[i] = (atr.iloc[i - 1] * (period - 1) + tr.iloc[i]) / period
    
    return atr


def _get_entry_price(df: pd.DataFrame, entry_ref: EntryRef, idx: int) -> float:
    """
    Get entry price for a given index based on entry_ref.
    
    For MARK: treat as CLOSE (with warning in comment - MARK not available offline).
    """
    if entry_ref == EntryRef.CLOSE:
        return df.iloc[idx]['close']
    elif entry_ref == EntryRef.MARK:
        # NOTE: MARK is not available in offline data, so we use CLOSE
        # In a real system, MARK would require external market price fetching
        return df.iloc[idx]['close']
    else:
        raise ValueError(f"Unknown entry_ref: {entry_ref}")


def _compute_barriers(
    entry_price: float,
    atr: float,
    side: int,
    cfg: TripleBarrierLabelerConfig
) -> tuple[float, float, float]:
    """
    Compute barrier prices (sl, tp1, tp2) for a given entry.
    
    LONG (side=+1):
    - sl = entry - sl_atr_mult*atr
    - tp1 = entry + tp1_atr_mult*atr
    - tp2 = entry + tp2_atr_mult*atr
    
    SHORT (side=-1):
    - sl = entry + sl_atr_mult*atr
    - tp1 = entry - tp1_atr_mult*atr
    - tp2 = entry - tp2_atr_mult*atr
    """
    if side == 1:  # LONG
        sl = entry_price - cfg.sl_atr_mult * atr
        tp1 = entry_price + cfg.tp1_atr_mult * atr
        tp2 = entry_price + cfg.tp2_atr_mult * atr
    elif side == -1:  # SHORT
        sl = entry_price + cfg.sl_atr_mult * atr
        tp1 = entry_price - cfg.tp1_atr_mult * atr
        tp2 = entry_price - cfg.tp2_atr_mult * atr
    else:
        raise ValueError(f"Invalid side: {side}. Must be +1 (LONG) or -1 (SHORT)")
    
    return sl, tp1, tp2


def _check_barrier_hits(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    side: int,
    sl: float,
    tp1: float,
    tp2: float
) -> tuple[bool, bool, bool, int | None]:
    """
    Check which barriers are hit in the forward scan range.
    
    Returns: (sl_hit, tp1_hit, tp2_hit, hit_index)
    hit_index is the first index where any barrier is hit, or None if none hit.
    
    LONG:
    - sl_hit if low[i] <= sl
    - tp1_hit if high[i] >= tp1
    - tp2_hit if high[i] >= tp2
    
    SHORT:
    - sl_hit if high[i] >= sl
    - tp1_hit if low[i] <= tp1
    - tp2_hit if low[i] <= tp2
    """
    for i in range(start_idx + 1, min(end_idx + 1, len(df))):
        row = df.iloc[i]
        
        # Check which barriers are hit in this candle
        if side == 1:  # LONG
            candle_sl_hit = row['low'] <= sl
            candle_tp1_hit = row['high'] >= tp1
            candle_tp2_hit = row['high'] >= tp2
        else:  # SHORT
            candle_sl_hit = row['high'] >= sl
            candle_tp1_hit = row['low'] <= tp1
            candle_tp2_hit = row['low'] <= tp2
        
        # If any barrier is hit in this candle, apply tie-breaking
        if candle_sl_hit or candle_tp1_hit or candle_tp2_hit:
            # Tie-breaking: if SL and TP hit in same candle, SL wins (conservative)
            if candle_sl_hit and (candle_tp1_hit or candle_tp2_hit):
                # Return only SL hit to ensure SL wins in tie-breaking
                return True, False, False, i
            # If TP2 hit (and no SL tie), it wins over TP1
            if candle_tp2_hit:
                return candle_sl_hit, candle_tp1_hit, True, i
            # If TP1 hit (and not TP2, and no SL tie), return it
            if candle_tp1_hit:
                return candle_sl_hit, True, False, i
            # If only SL hit
            if candle_sl_hit:
                return True, False, False, i
    
    return False, False, False, None


def _determine_event(
    sl_hit: bool,
    tp1_hit: bool,
    tp2_hit: bool,
    hit_index: int | None
) -> Literal["NO_LABEL", "SL", "TP1", "TP2", "TIMEOUT"]:
    """
    Determine the event type based on barrier hits.
    
    Priority:
    1. If SL and TP hit in same candle -> SL (handled in _check_barrier_hits)
    2. If TP2 hit -> TP2
    3. If TP1 hit -> TP1
    4. If SL hit -> SL
    5. If none hit -> TIMEOUT
    """
    if hit_index is None:
        return "TIMEOUT"
    
    # These cases should already be resolved by tie-breaking in _check_barrier_hits
    if tp2_hit:
        return "TP2"
    if tp1_hit:
        return "TP1"
    if sl_hit:
        return "SL"
    
    return "TIMEOUT"


def label_triple_barrier(
    df: pd.DataFrame,
    cfg: TripleBarrierLabelerConfig
) -> pd.DataFrame:
    """
    Label a DataFrame using Triple Barrier method.
    
    Args:
        df: DataFrame with columns: ts, open, high, low, close
            Optional: side (+1 for LONG, -1 for SHORT, default +1)
        cfg: TripleBarrierLabelerConfig
    
    Returns:
        DataFrame with same length as input and columns:
        - event: {NO_LABEL, SL, TP1, TP2, TIMEOUT}
        - entry_price, atr
        - sl_price, tp1_price, tp2_price
        - hit_index: index where event happened (or null)
        - hit_ts: ts value at hit_index (or null)
    """
    # Validate required columns
    required_cols = ['ts', 'open', 'high', 'low', 'close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Validate ts: no nulls, strictly increasing, no duplicates
    if df['ts'].isna().any():
        first_null_idx = df['ts'].isna().idxmax()
        raise ValueError(f"ts column contains null values at index {first_null_idx}")
    
    if not df['ts'].is_monotonic_increasing:
        # Find first violation
        for i in range(1, len(df)):
            if df.iloc[i]['ts'] <= df.iloc[i-1]['ts']:
                raise ValueError(
                    f"ts column must be strictly increasing. "
                    f"Violation at index {i}: {df.iloc[i]['ts']} <= {df.iloc[i-1]['ts']}"
                )
    
    if df['ts'].duplicated().any():
        first_dup_idx = df['ts'].duplicated().idxmax()
        dup_value = df.iloc[first_dup_idx]['ts']
        raise ValueError(f"ts column contains duplicate value {dup_value} at index {first_dup_idx}")
    
    # Validate OHLC: high >= low, high >= max(open, close), low <= min(open, close)
    for i in range(len(df)):
        row = df.iloc[i]
        high = row['high']
        low = row['low']
        open_price = row['open']
        close = row['close']
        
        if high < low:
            raise ValueError(f"Invalid OHLC at index {i}: high ({high}) < low ({low})")
        
        if high < max(open_price, close):
            raise ValueError(
                f"Invalid OHLC at index {i}: high ({high}) < max(open, close) ({max(open_price, close)})"
            )
        
        if low > min(open_price, close):
            raise ValueError(
                f"Invalid OHLC at index {i}: low ({low}) > min(open, close) ({min(open_price, close)})"
            )
    
    # Get side column (default to +1 if missing)
    if 'side' not in df.columns:
        side_col = pd.Series(1, index=df.index)
    else:
        side_col = df['side']
        if not side_col.isin([1, -1]).all():
            raise ValueError("side column must contain only +1 (LONG) or -1 (SHORT)")
    
    # Compute True Range
    tr = _compute_true_range(df)
    
    # Compute ATR (Wilder/RMA)
    atr = _compute_atr_wilder(tr, cfg.atr_period)
    
    # Initialize output columns
    n = len(df)
    result = pd.DataFrame(index=df.index)
    result['event'] = 'NO_LABEL'
    result['entry_price'] = np.nan
    result['atr'] = atr
    result['sl_price'] = np.nan
    result['tp1_price'] = np.nan
    result['tp2_price'] = np.nan
    
    # Use nullable integer dtype for hit_index
    result['hit_index'] = pd.Series(dtype='Int64', index=df.index)
    
    # Use appropriate dtype for hit_ts based on input ts dtype
    if pd.api.types.is_integer_dtype(df['ts']):
        result['hit_ts'] = pd.Series(dtype='Int64', index=df.index)
    elif pd.api.types.is_datetime64_any_dtype(df['ts']):
        result['hit_ts'] = pd.Series(dtype='datetime64[ns]', index=df.index)
    else:
        # Fallback: use object dtype but we'll try to infer
        result['hit_ts'] = pd.Series(dtype=df['ts'].dtype, index=df.index)
    
    # Process each bar
    for t in range(n):
        # Check if ATR is available (warmup period)
        if pd.isna(atr.iloc[t]):
            result.iloc[t, result.columns.get_loc('event')] = 'NO_LABEL'
            continue
        
        # Get entry price
        entry_price = _get_entry_price(df, cfg.entry_ref, t)
        result.iloc[t, result.columns.get_loc('entry_price')] = entry_price
        
        # Get side for this bar
        side = int(side_col.iloc[t])
        
        # Compute barriers
        sl, tp1, tp2 = _compute_barriers(entry_price, atr.iloc[t], side, cfg)
        result.iloc[t, result.columns.get_loc('sl_price')] = sl
        result.iloc[t, result.columns.get_loc('tp1_price')] = tp1
        result.iloc[t, result.columns.get_loc('tp2_price')] = tp2
        
        # Forward scan
        end_idx = min(t + cfg.horizon_bars, n - 1)
        sl_hit, tp1_hit, tp2_hit, hit_index = _check_barrier_hits(
            df, t, end_idx, side, sl, tp1, tp2
        )
        
        # Determine event
        event = _determine_event(sl_hit, tp1_hit, tp2_hit, hit_index)
        result.iloc[t, result.columns.get_loc('event')] = event
        
        if hit_index is not None:
            result.iloc[t, result.columns.get_loc('hit_index')] = hit_index
            hit_ts_value = df.iloc[hit_index]['ts']
            result.iloc[t, result.columns.get_loc('hit_ts')] = hit_ts_value
    
    return result

