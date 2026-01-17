"""Tests for Triple Barrier Labeler."""

import pytest
import pandas as pd
import numpy as np
from saiph.labeling.triple_barrier import (
    label_triple_barrier,
    _compute_true_range,
    _compute_atr_wilder,
)
from saiph.config import TripleBarrierLabelerConfig, EntryRef


def create_test_config() -> TripleBarrierLabelerConfig:
    """Create a test configuration."""
    return TripleBarrierLabelerConfig(
        horizon_bars=10,
        atr_period=5,
        sl_atr_mult=1.0,
        tp1_atr_mult=1.0,
        tp2_atr_mult=2.0,
        entry_ref=EntryRef.CLOSE,
        tp1_fraction=0.5,
        tp2_fraction=0.5,
    )


def test_uptrend_tp1_hit():
    """Test uptrend where TP1 is hit before SL -> event TP1."""
    # Create uptrend data
    n = 20
    base_price = 100.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price + i * 0.5 for i in range(n)],
        'high': [base_price + i * 0.5 + 1.0 for i in range(n)],
        'low': [base_price + i * 0.5 - 0.5 for i in range(n)],
        'close': [base_price + i * 0.5 + 0.3 for i in range(n)],
    })
    
    cfg = create_test_config()
    cfg.horizon_bars = 10
    cfg.atr_period = 5
    
    result = label_triple_barrier(df, cfg)
    
    # Check that we have labels (not all NO_LABEL)
    assert (result['event'] != 'NO_LABEL').any()
    
    # Check that TP1 events exist
    tp1_events = result[result['event'] == 'TP1']
    assert len(tp1_events) > 0, "Expected at least one TP1 event in uptrend"


def test_strong_up_move_tp2_hit():
    """Test strong up move where TP2 is hit -> event TP2."""
    n = 20
    base_price = 100.0
    # Create data with consistent range to get stable ATR
    # Use a range of 3.0 (high-low) to get ATR around 3.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 3.0] * n,  # Consistent high
        'low': [base_price - 0.5] * n,   # Consistent low
        'close': [base_price + 1.0] * n,  # Consistent close
    })
    
    # At index 10, create a strong up move that definitely hits TP2
    # For entry at base_price=100, with ATR ~3.0:
    # TP1 = 100 + 1*3 = 103, TP2 = 100 + 2*3 = 106
    df.loc[10, 'high'] = base_price + 10.0  # Well above TP2 (106)
    df.loc[10, 'low'] = base_price - 0.5
    df.loc[10, 'close'] = base_price + 8.0
    
    cfg = create_test_config()
    cfg.horizon_bars = 10
    cfg.atr_period = 5
    cfg.tp1_atr_mult = 1.0
    cfg.tp2_atr_mult = 2.0  # TP2 is 2x ATR
    
    result = label_triple_barrier(df, cfg)
    
    # Check that TP2 events exist (entries at indices 4-9 should see TP2 hit at index 10)
    # Entry at index 4 (first after warmup): can see indices 5-14, will see TP2 at index 10
    tp2_events = result[result['event'] == 'TP2']
    assert len(tp2_events) > 0, f"Expected at least one TP2 event, got events: {result['event'].value_counts().to_dict()}"


def test_down_move_sl_hit():
    """Test down move hitting SL -> event SL."""
    n = 20
    base_price = 100.0
    # Create downtrend
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price - i * 0.3 for i in range(n)],
        'high': [base_price - i * 0.3 + 0.2 for i in range(n)],
        'low': [base_price - i * 0.3 - 1.5 for i in range(n)],  # Low moves down
        'close': [base_price - i * 0.3 - 0.5 for i in range(n)],
    })
    
    cfg = create_test_config()
    cfg.horizon_bars = 10
    cfg.atr_period = 5
    
    result = label_triple_barrier(df, cfg)
    
    # Check that SL events exist
    sl_events = result[result['event'] == 'SL']
    assert len(sl_events) > 0, "Expected at least one SL event in downtrend"


def test_timeout_no_barrier_hit():
    """Test no barrier hit within horizon -> TIMEOUT."""
    n = 20
    base_price = 100.0
    # Create sideways movement (small range)
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price + 0.1 * np.sin(i) for i in range(n)],
        'high': [base_price + 0.1 * np.sin(i) + 0.2 for i in range(n)],
        'low': [base_price + 0.1 * np.sin(i) - 0.2 for i in range(n)],
        'close': [base_price + 0.1 * np.sin(i) + 0.05 for i in range(n)],
    })
    
    cfg = create_test_config()
    cfg.horizon_bars = 5
    cfg.atr_period = 5
    cfg.sl_atr_mult = 2.0  # Large SL so it's hard to hit
    cfg.tp1_atr_mult = 2.0  # Large TP so it's hard to hit
    
    result = label_triple_barrier(df, cfg)
    
    # Check that TIMEOUT events exist
    timeout_events = result[result['event'] == 'TIMEOUT']
    assert len(timeout_events) > 0, "Expected at least one TIMEOUT event"


def test_tie_case_sl_wins():
    """Test tie case in same candle (both SL and TP hit) -> event SL."""
    n = 15
    base_price = 100.0
    
    # Create data with consistent range to get stable ATR
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 1.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price] * n,
    })
    
    # At index 10, make both SL and TP1 hit in the same candle
    # For LONG at base_price=100, with ATR ~1.0:
    # SL = 100 - 1*1.0 = 99, TP1 = 100 + 1*1.0 = 101
    df.loc[10, 'low'] = 98.0   # Below SL (99)
    df.loc[10, 'high'] = 102.0  # Above TP1 (101)
    df.loc[10, 'close'] = base_price
    
    cfg = create_test_config()
    cfg.horizon_bars = 5
    cfg.atr_period = 5
    cfg.sl_atr_mult = 1.0
    cfg.tp1_atr_mult = 1.0
    
    result = label_triple_barrier(df, cfg)
    
    # Check entries that can see index 10 (entries at indices 5-9 with horizon 5)
    # Entry at index 5: can see indices 6-10, so will see the tie at index 10
    # Entry at index 6: can see indices 7-11, so will see the tie at index 10
    # etc.
    # All should label as SL due to tie-breaking
    events_seeing_tie = result.iloc[5:10]['event']
    # All should be SL (conservative tie-breaking)
    assert (events_seeing_tie == 'SL').all(), f"Expected all SL events when both SL and TP hit in same candle, got: {events_seeing_tie.values}"


def test_no_label_warmup():
    """Test NO_LABEL for rows before ATR warmup."""
    n = 20
    base_price = 100.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 1.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price] * n,
    })
    
    cfg = create_test_config()
    cfg.atr_period = 10  # Large warmup period
    
    result = label_triple_barrier(df, cfg)
    
    # First atr_period-1 rows should be NO_LABEL (ATR starts at index period-1)
    # But TR[0] uses close[-1] which doesn't exist, so ATR starts later
    # Actually, with our implementation, ATR[period-1] is the first valid ATR
    # So rows 0 to period-2 should be NO_LABEL
    no_label_rows = result.iloc[:cfg.atr_period - 1]
    assert (no_label_rows['event'] == 'NO_LABEL').all(), "Expected NO_LABEL for warmup period"
    
    # After warmup, should have some labels
    after_warmup = result.iloc[cfg.atr_period - 1:]
    assert (after_warmup['event'] != 'NO_LABEL').any(), "Expected labels after warmup period"


def test_no_lookahead():
    """Test no-lookahead: modify future bars and ensure atr[t] does not change."""
    n = 20
    base_price = 100.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price + i * 0.1 for i in range(n)],
        'high': [base_price + i * 0.1 + 1.0 for i in range(n)],
        'low': [base_price + i * 0.1 - 0.5 for i in range(n)],
        'close': [base_price + i * 0.1 + 0.3 for i in range(n)],
    })
    
    cfg = create_test_config()
    cfg.atr_period = 5
    
    # Compute labels/ATR on original df
    result1 = label_triple_barrier(df.copy(), cfg)
    
    # Modify future bars (after index 5)
    df_modified = df.copy()
    df_modified.loc[6:, 'high'] = df_modified.loc[6:, 'high'] * 10  # Large change
    df_modified.loc[6:, 'low'] = df_modified.loc[6:, 'low'] * 0.1  # Large change
    
    # Compute labels/ATR on modified df
    result2 = label_triple_barrier(df_modified, cfg)
    
    # ATR at index 5 should be the same (no lookahead)
    atr1_at_5 = result1.iloc[5]['atr']
    atr2_at_5 = result2.iloc[5]['atr']
    
    assert pd.notna(atr1_at_5), "ATR at index 5 should be available"
    assert pd.notna(atr2_at_5), "ATR at index 5 should be available in modified df"
    assert abs(atr1_at_5 - atr2_at_5) < 1e-9, f"ATR at index 5 should not change: {atr1_at_5} vs {atr2_at_5}"
    
    # ATR at index 4 should also be the same
    atr1_at_4 = result1.iloc[4]['atr']
    atr2_at_4 = result2.iloc[4]['atr']
    if pd.notna(atr1_at_4) and pd.notna(atr2_at_4):
        assert abs(atr1_at_4 - atr2_at_4) < 1e-9, f"ATR at index 4 should not change: {atr1_at_4} vs {atr2_at_4}"


def test_short_side():
    """Test SHORT side labeling."""
    n = 20
    base_price = 100.0
    # Create uptrend (bad for SHORT, should hit SL)
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price + i * 0.5 for i in range(n)],
        'high': [base_price + i * 0.5 + 2.0 for i in range(n)],  # High moves up
        'low': [base_price + i * 0.5 - 0.2 for i in range(n)],
        'close': [base_price + i * 0.5 + 0.3 for i in range(n)],
        'side': [-1] * n,  # SHORT
    })
    
    cfg = create_test_config()
    cfg.horizon_bars = 10
    cfg.atr_period = 5
    
    result = label_triple_barrier(df, cfg)
    
    # For SHORT in uptrend, should hit SL (high >= sl)
    sl_events = result[result['event'] == 'SL']
    assert len(sl_events) > 0, "Expected SL events for SHORT in uptrend"


def test_missing_side_defaults_to_long():
    """Test that missing side column defaults to +1 (LONG)."""
    n = 15
    base_price = 100.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 2.0] * n,
        'low': [base_price - 0.5] * n,
        'close': [base_price + 1.0] * n,
        # No 'side' column
    })
    
    cfg = create_test_config()
    cfg.horizon_bars = 5
    cfg.atr_period = 5
    
    result = label_triple_barrier(df, cfg)
    
    # Should work without errors and produce labels
    assert len(result) == len(df)
    assert 'event' in result.columns


def test_missing_required_columns():
    """Test that missing required columns raise ValueError."""
    df = pd.DataFrame({
        'ts': range(10),
        'open': [100.0] * 10,
        # Missing high, low, close
    })
    
    cfg = create_test_config()
    
    with pytest.raises(ValueError, match="Missing required columns"):
        label_triple_barrier(df, cfg)


def test_output_columns():
    """Test that output has all required columns."""
    n = 15
    base_price = 100.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 1.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price] * n,
    })
    
    cfg = create_test_config()
    cfg.atr_period = 5
    
    result = label_triple_barrier(df, cfg)
    
    required_cols = ['event', 'entry_price', 'atr', 'sl_price', 'tp1_price', 'tp2_price', 'hit_index', 'hit_ts']
    for col in required_cols:
        assert col in result.columns, f"Missing required column: {col}"
    
    # Check event values are valid
    valid_events = {'NO_LABEL', 'SL', 'TP1', 'TP2', 'TIMEOUT'}
    assert result['event'].isin(valid_events).all(), "All events must be valid"


def test_atr_initialization_hand_computable():
    """Test ATR initialization against hand-computable values."""
    # Create minimal deterministic data
    # period = 3, so we need at least 4 rows for ATR[2] to be computed
    df = pd.DataFrame({
        'ts': range(5),
        'open': [100.0, 101.0, 102.0, 103.0, 104.0],
        'high': [101.0, 102.0, 103.0, 104.0, 105.0],
        'low': [99.0, 100.0, 101.0, 102.0, 103.0],
        'close': [100.5, 101.5, 102.5, 103.5, 104.5],
    })
    
    period = 3
    tr = _compute_true_range(df)
    
    # TR[0] = max(high[0]-low[0], abs(high[0]-close[-1]), abs(low[0]-close[-1]))
    # close[-1] doesn't exist, so TR[0] will be high[0]-low[0] = 2.0
    # Actually, shift(1) makes close[-1] = NaN, so TR[0] = high[0]-low[0] = 2.0
    
    # TR[1] = max(high[1]-low[1], abs(high[1]-close[0]), abs(low[1]-close[0]))
    # = max(2.0, abs(102.0-100.5), abs(100.0-100.5)) = max(2.0, 1.5, 0.5) = 2.0
    
    # TR[2] = max(high[2]-low[2], abs(high[2]-close[1]), abs(low[2]-close[1]))
    # = max(2.0, abs(103.0-101.5), abs(101.0-101.5)) = max(2.0, 1.5, 0.5) = 2.0
    
    # TR[3] = max(2.0, abs(104.0-102.5), abs(102.0-102.5)) = max(2.0, 1.5, 0.5) = 2.0
    
    # Initial ATR at index period-1 = 2 (index 2)
    # Should be SMA(TR[1:period+1]) = SMA(TR[1:4]) = mean(TR[1], TR[2], TR[3])
    # = mean(2.0, 2.0, 2.0) = 2.0
    
    atr = _compute_atr_wilder(tr, period)
    
    # Check warmup period
    assert pd.isna(atr.iloc[0]), "ATR[0] should be NaN"
    assert pd.isna(atr.iloc[1]), "ATR[1] should be NaN"
    
    # Check initial ATR value
    assert abs(atr.iloc[2] - 2.0) < 1e-9, f"Initial ATR should be 2.0, got {atr.iloc[2]}"
    
    # Check subsequent ATR using Wilder's formula
    # atr[3] = (atr[2] * (period-1) + TR[3]) / period
    # = (2.0 * 2 + 2.0) / 3 = 6.0 / 3 = 2.0
    expected_atr_3 = (atr.iloc[2] * (period - 1) + tr.iloc[3]) / period
    assert abs(atr.iloc[3] - expected_atr_3) < 1e-9, f"ATR[3] should be {expected_atr_3}, got {atr.iloc[3]}"


def test_hit_index_dtype_is_nullable_int():
    """Test that hit_index has nullable Int64 dtype."""
    n = 15
    base_price = 100.0
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 2.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price + 1.0] * n,
    })
    
    cfg = create_test_config()
    cfg.atr_period = 5
    
    result = label_triple_barrier(df, cfg)
    
    # Check dtype
    assert result['hit_index'].dtype == 'Int64', f"Expected Int64 dtype, got {result['hit_index'].dtype}"
    
    # Check that missing values are pd.NA (not None or NaN)
    no_label_mask = result['event'] == 'NO_LABEL'
    if no_label_mask.any():
        assert result.loc[no_label_mask, 'hit_index'].isna().all(), "NO_LABEL rows should have pd.NA for hit_index"
    
    # Check that non-missing values are integers
    has_hit_mask = result['hit_index'].notna()
    if has_hit_mask.any():
        hit_indices = result.loc[has_hit_mask, 'hit_index']
        assert hit_indices.dtype == 'Int64', "hit_index should remain Int64 for non-null values"


def test_hit_ts_dtype_matches_input_ts_type():
    """Test that hit_ts dtype matches input ts dtype."""
    # Test with integer ts
    n = 15
    base_price = 100.0
    df_int = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 2.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price + 1.0] * n,
    })
    
    cfg = create_test_config()
    cfg.atr_period = 5
    
    result_int = label_triple_barrier(df_int, cfg)
    
    # For integer ts, hit_ts should be Int64
    assert result_int['hit_ts'].dtype == 'Int64', f"Expected Int64 for integer ts, got {result_int['hit_ts'].dtype}"
    
    # Test with datetime ts
    df_dt = pd.DataFrame({
        'ts': pd.date_range('2024-01-01', periods=n, freq='h'),
        'open': [base_price] * n,
        'high': [base_price + 2.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price + 1.0] * n,
    })
    
    result_dt = label_triple_barrier(df_dt, cfg)
    
    # For datetime ts, hit_ts should be datetime64[ns]
    assert pd.api.types.is_datetime64_any_dtype(result_dt['hit_ts']), f"Expected datetime64 for datetime ts, got {result_dt['hit_ts'].dtype}"


def test_explicit_sl_tie_break_same_candle():
    """Test explicit SL tie-break: both SL and TP hit in same candle -> SL wins."""
    n = 12
    base_price = 100.0
    
    # Create stable data for consistent ATR
    df = pd.DataFrame({
        'ts': range(n),
        'open': [base_price] * n,
        'high': [base_price + 1.0] * n,
        'low': [base_price - 1.0] * n,
        'close': [base_price] * n,
    })
    
    cfg = create_test_config()
    cfg.horizon_bars = 5
    cfg.atr_period = 5
    cfg.sl_atr_mult = 1.0
    cfg.tp1_atr_mult = 1.0
    
    # Compute ATR to know the actual value
    from saiph.labeling.triple_barrier import _compute_true_range, _compute_atr_wilder
    tr = _compute_true_range(df)
    atr = _compute_atr_wilder(tr, cfg.atr_period)
    
    # Entry at index 4 (first after warmup)
    entry_idx = 4
    entry_price = base_price
    atr_value = atr.iloc[entry_idx]
    
    # Calculate actual barrier prices
    sl = entry_price - cfg.sl_atr_mult * atr_value
    tp1 = entry_price + cfg.tp1_atr_mult * atr_value
    
    # At index 8, create a candle where both SL and TP1 are hit
    # Make sure both are clearly hit
    df.loc[8, 'low'] = sl - 0.5   # Clearly below SL
    df.loc[8, 'high'] = tp1 + 0.5  # Clearly above TP1
    df.loc[8, 'close'] = base_price
    
    result = label_triple_barrier(df, cfg)
    
    # It should label as SL due to tie-breaking
    event = result.iloc[entry_idx]['event']
    assert event == 'SL', f"Expected SL event due to tie-break, got {event}. SL={sl:.2f}, TP1={tp1:.2f}, low[8]={df.loc[8, 'low']:.2f}, high[8]={df.loc[8, 'high']:.2f}"
    
    # Verify both barriers were hit in the same candle
    hit_index = result.iloc[entry_idx]['hit_index']
    assert hit_index == 8, f"Expected hit at index 8, got {hit_index}"


def test_explicit_atr_no_lookahead():
    """Test explicit ATR no-lookahead: modify future data and verify ATR doesn't change."""
    n = 20
    base_price = 100.0
    
    # Create deterministic OHLC series
    df1 = pd.DataFrame({
        'ts': range(n),
        'open': [base_price + i * 0.1 for i in range(n)],
        'high': [base_price + i * 0.1 + 1.0 for i in range(n)],
        'low': [base_price + i * 0.1 - 0.5 for i in range(n)],
        'close': [base_price + i * 0.1 + 0.3 for i in range(n)],
    })
    
    period = 5
    tr1 = _compute_true_range(df1)
    atr1 = _compute_atr_wilder(tr1, period)
    
    # Cutoff point: after index 10, modify future data
    k = 10
    df2 = df1.copy()
    # Modify only future rows (after k)
    df2.loc[k+1:, 'high'] = df2.loc[k+1:, 'high'] * 10  # Large change
    df2.loc[k+1:, 'low'] = df2.loc[k+1:, 'low'] * 0.1    # Large change
    df2.loc[k+1:, 'close'] = df2.loc[k+1:, 'close'] * 5   # Large change
    
    tr2 = _compute_true_range(df2)
    atr2 = _compute_atr_wilder(tr2, period)
    
    # ATR values up to index k should be identical (within tolerance)
    # Note: ATR at index k depends on TR[k] which depends on close[k-1], so it's still valid
    # We check up to and including index k
    comparison_range = range(min(k + 1, len(atr1)))
    for i in comparison_range:
        if pd.notna(atr1.iloc[i]) and pd.notna(atr2.iloc[i]):
            assert abs(atr1.iloc[i] - atr2.iloc[i]) < 1e-9, (
                f"ATR[{i}] differs: {atr1.iloc[i]} vs {atr2.iloc[i]} "
                f"(future data modification should not affect past ATR)"
            )
    
    # ATR values after k+1 may differ (and should, since we modified the data)
    # This confirms the test is working correctly
    if k + 2 < len(atr1):
        assert abs(atr1.iloc[k + 2] - atr2.iloc[k + 2]) > 1e-6, (
            "ATR after modification point should differ (test verification)"
        )


def test_ts_not_monotonic_raises():
    """Test that non-monotonic ts raises ValueError."""
    df = pd.DataFrame({
        'ts': [0, 1, 3, 2, 4],  # Not monotonic: 3 > 2
        'open': [100.0] * 5,
        'high': [102.0] * 5,
        'low': [98.0] * 5,
        'close': [100.0] * 5,
    })
    
    cfg = create_test_config()
    
    with pytest.raises(ValueError, match="ts column must be strictly increasing"):
        label_triple_barrier(df, cfg)


def test_ts_duplicates_raises():
    """Test that duplicate ts values raise ValueError."""
    df = pd.DataFrame({
        'ts': [0, 1, 2, 2, 3],  # Duplicate at index 3
        'open': [100.0] * 5,
        'high': [102.0] * 5,
        'low': [98.0] * 5,
        'close': [100.0] * 5,
    })
    
    cfg = create_test_config()
    
    with pytest.raises(ValueError, match="ts column contains duplicate value"):
        label_triple_barrier(df, cfg)


def test_invalid_ohlc_raises():
    """Test that invalid OHLC raises ValueError."""
    cfg = create_test_config()
    
    # Test high < low
    df1 = pd.DataFrame({
        'ts': range(5),
        'open': [100.0] * 5,
        'high': [98.0] * 5,  # High < low
        'low': [99.0] * 5,
        'close': [100.0] * 5,
    })
    
    with pytest.raises(ValueError, match="high.*< low"):
        label_triple_barrier(df1, cfg)
    
    # Test high < max(open, close)
    df2 = pd.DataFrame({
        'ts': range(5),
        'open': [100.0] * 5,
        'high': [99.0] * 5,  # High < close
        'low': [98.0] * 5,
        'close': [101.0] * 5,
    })
    
    with pytest.raises(ValueError, match="high.*< max\\(open, close\\)"):
        label_triple_barrier(df2, cfg)
    
    # Test low > min(open, close)
    df3 = pd.DataFrame({
        'ts': range(5),
        'open': [100.0] * 5,
        'high': [102.0] * 5,
        'low': [99.0] * 5,  # Low > open
        'close': [98.0] * 5,
    })
    
    with pytest.raises(ValueError, match="low.*> min\\(open, close\\)"):
        label_triple_barrier(df3, cfg)

