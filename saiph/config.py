"""Configuration models for Triple Barrier Labeler."""

from enum import Enum
from typing import Optional
import yaml
from pathlib import Path
from pydantic import BaseModel, Field, field_validator, model_validator


class EntryRef(str, Enum):
    """Entry reference point."""
    CLOSE = "CLOSE"
    MARK = "MARK"


class TripleBarrierLabelerConfig(BaseModel):
    """Configuration for Triple Barrier Labeler."""
    
    horizon_bars: int = Field(..., ge=1, description="Number of bars for horizon")
    atr_period: int = Field(..., ge=1, description="ATR period")
    sl_atr_mult: float = Field(..., gt=0, description="Stop loss ATR multiplier")
    tp1_atr_mult: float = Field(..., gt=0, description="Take profit 1 ATR multiplier")
    tp2_atr_mult: float = Field(..., gt=0, description="Take profit 2 ATR multiplier")
    entry_ref: EntryRef = Field(default=EntryRef.CLOSE, description="Entry reference point")
    tp1_fraction: float = Field(default=0.5, gt=0, lt=1, description="Take profit 1 fraction")
    tp2_fraction: float = Field(default=0.5, gt=0, lt=1, description="Take profit 2 fraction")
    
    @model_validator(mode='after')
    def validate_tp2_greater_than_tp1(self):
        """Validate that tp2_atr_mult > tp1_atr_mult."""
        if self.tp2_atr_mult <= self.tp1_atr_mult:
            raise ValueError(
                f"tp2_atr_mult ({self.tp2_atr_mult}) must be greater than "
                f"tp1_atr_mult ({self.tp1_atr_mult})"
            )
        return self
    
    @model_validator(mode='after')
    def validate_fractions_sum_to_one(self):
        """Validate that tp1_fraction + tp2_fraction = 1.0."""
        total = self.tp1_fraction + self.tp2_fraction
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"tp1_fraction ({self.tp1_fraction}) + tp2_fraction ({self.tp2_fraction}) "
                f"must sum to 1.0, got {total}"
            )
        return self


class LabelerConfig(BaseModel):
    """Labeler configuration wrapper."""
    
    kind: str = Field(..., description="Labeler kind")
    config: TripleBarrierLabelerConfig = Field(..., description="Labeler config")
    
    @field_validator('kind')
    @classmethod
    def validate_kind(cls, v):
        """Validate that kind is triple_barrier."""
        if v != "triple_barrier":
            raise ValueError(f"labeler.kind must be 'triple_barrier', got '{v}'")
        return v


class LabConfig(BaseModel):
    """Lab configuration."""
    
    lab_id: str = Field(..., description="Lab identifier")
    symbol: str = Field(..., description="Symbol")
    tf: str = Field(..., description="Timeframe (informational)")
    labeler: LabelerConfig = Field(..., description="Labeler configuration")


def load_config(config_path: str | Path) -> LabConfig:
    """Load and validate lab configuration from YAML file."""
    path = Path(config_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    try:
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse YAML: {e}")
    
    try:
        return LabConfig(**data)
    except Exception as e:
        raise ValueError(f"Config validation failed: {e}")

