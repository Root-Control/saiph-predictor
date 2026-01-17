"""Tests for Triple Barrier Labeler configuration validation."""

import pytest
import yaml
from pathlib import Path
import tempfile
from saiph.config import (
    TripleBarrierLabelerConfig,
    LabelerConfig,
    LabConfig,
    load_config,
    EntryRef,
)


def test_valid_config_passes():
    """Test that a valid config passes validation."""
    config = TripleBarrierLabelerConfig(
        horizon_bars=16,
        atr_period=14,
        sl_atr_mult=1.0,
        tp1_atr_mult=1.0,
        tp2_atr_mult=2.0,
        entry_ref=EntryRef.CLOSE,
        tp1_fraction=0.5,
        tp2_fraction=0.5,
    )
    assert config.horizon_bars == 16
    assert config.tp2_atr_mult > config.tp1_atr_mult


def test_tp2_atr_mult_less_than_or_equal_tp1_fails():
    """Test that tp2_atr_mult <= tp1_atr_mult fails."""
    with pytest.raises(ValueError, match="tp2_atr_mult.*must be greater than"):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=2.0,
            tp2_atr_mult=2.0,  # Equal to tp1, should fail
        )
    
    with pytest.raises(ValueError, match="tp2_atr_mult.*must be greater than"):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=2.0,
            tp2_atr_mult=1.5,  # Less than tp1, should fail
        )


def test_horizon_bars_zero_fails():
    """Test that horizon_bars = 0 fails."""
    with pytest.raises(ValueError):
        TripleBarrierLabelerConfig(
            horizon_bars=0,  # Should fail
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=1.0,
            tp2_atr_mult=2.0,
        )


def test_atr_period_zero_fails():
    """Test that atr_period = 0 fails."""
    with pytest.raises(ValueError):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=0,  # Should fail
            sl_atr_mult=1.0,
            tp1_atr_mult=1.0,
            tp2_atr_mult=2.0,
        )


def test_multiplier_zero_fails():
    """Test that any multiplier <= 0 fails."""
    # Test sl_atr_mult = 0
    with pytest.raises(ValueError):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=0.0,  # Should fail
            tp1_atr_mult=1.0,
            tp2_atr_mult=2.0,
        )
    
    # Test tp1_atr_mult = 0
    with pytest.raises(ValueError):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=0.0,  # Should fail
            tp2_atr_mult=2.0,
        )
    
    # Test tp2_atr_mult = 0
    with pytest.raises(ValueError):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=1.0,
            tp2_atr_mult=0.0,  # Should fail
        )
    
    # Test negative multiplier
    with pytest.raises(ValueError):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=-1.0,  # Should fail
            tp1_atr_mult=1.0,
            tp2_atr_mult=2.0,
        )


def test_fractions_not_summing_to_one_fails():
    """Test that fractions not summing to 1.0 fails."""
    with pytest.raises(ValueError, match="must sum to 1.0"):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=1.0,
            tp2_atr_mult=2.0,
            tp1_fraction=0.3,
            tp2_fraction=0.5,  # Sums to 0.8, should fail
        )
    
    with pytest.raises(ValueError, match="must sum to 1.0"):
        TripleBarrierLabelerConfig(
            horizon_bars=16,
            atr_period=14,
            sl_atr_mult=1.0,
            tp1_atr_mult=1.0,
            tp2_atr_mult=2.0,
            tp1_fraction=0.6,
            tp2_fraction=0.5,  # Sums to 1.1, should fail
        )


def test_load_valid_config_from_file():
    """Test loading a valid config from YAML file."""
    config_data = {
        "lab_id": "lab001_triple_barrier",
        "symbol": "BTCUSDT",
        "tf": "15m",
        "labeler": {
            "kind": "triple_barrier",
            "config": {
                "horizon_bars": 16,
                "atr_period": 14,
                "sl_atr_mult": 1.0,
                "tp1_atr_mult": 1.0,
                "tp2_atr_mult": 2.0,
                "entry_ref": "CLOSE",
                "tp1_fraction": 0.5,
                "tp2_fraction": 0.5,
            }
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as f:
        yaml.dump(config_data, f)
        temp_path = f.name
    
    try:
        config = load_config(temp_path)
        assert config.lab_id == "lab001_triple_barrier"
        assert config.labeler.kind == "triple_barrier"
        assert config.labeler.config.horizon_bars == 16
    finally:
        Path(temp_path).unlink()


def test_load_config_file_not_found():
    """Test that loading a non-existent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yml")


def test_load_config_invalid_yaml():
    """Test that loading invalid YAML raises ValueError."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as f:
        f.write("invalid: yaml: content: [unclosed")
        temp_path = f.name
    
    try:
        with pytest.raises(ValueError, match="Failed to parse YAML"):
            load_config(temp_path)
    finally:
        Path(temp_path).unlink()


def test_labeler_kind_not_triple_barrier_fails():
    """Test that labeler.kind != triple_barrier fails."""
    config_data = {
        "lab_id": "lab001",
        "symbol": "BTCUSDT",
        "tf": "15m",
        "labeler": {
            "kind": "other_kind",  # Should fail
            "config": {
                "horizon_bars": 16,
                "atr_period": 14,
                "sl_atr_mult": 1.0,
                "tp1_atr_mult": 1.0,
                "tp2_atr_mult": 2.0,
            }
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as f:
        yaml.dump(config_data, f)
        temp_path = f.name
    
    try:
        with pytest.raises(ValueError, match="labeler.kind must be 'triple_barrier'"):
            load_config(temp_path)
    finally:
        Path(temp_path).unlink()


def test_default_values():
    """Test that default values are applied correctly."""
    config = TripleBarrierLabelerConfig(
        horizon_bars=16,
        atr_period=14,
        sl_atr_mult=1.0,
        tp1_atr_mult=1.0,
        tp2_atr_mult=2.0,
    )
    assert config.entry_ref == EntryRef.CLOSE
    assert config.tp1_fraction == 0.5
    assert config.tp2_fraction == 0.5

