# CONTRACT_0001 — CURSOR — Lab Triple Barrier (estructura + config base)

## YOU ARE CURSOR. DO NOT DEVIATE.
Implement EXACTLY what this contract requires. Do NOT add extra features. Do NOT implement Triple Barrier math yet.

## Goal
Initialize the first lab building block: **Triple Barrier labeler config** (structure + YAML + strict validation + CLI + tests).
This contract is ONLY about config/schema/validation scaffold.

## Constraints
- Language: Python 3.12
- Project starts in an empty folder
- Local-only (NO DB, NO S3, NO queues)
- Output must be reproducible by running `pytest` and the CLI command

## Deliverables (minimum)
Create exactly the following:
1) Folder: `contracts/`
2) File: `contracts/CONTRACT_0001_TRIPLE_BARRIER.md` (this contract copied verbatim)
3) File: `configs/labs/lab001_triple_barrier.yml` (YAML example below)
4) Python code that:
   - loads the YAML
   - validates it with a strict schema using Pydantic v2
   - exposes CLI command: `saiph lab validate --config <path>`
5) Tests (pytest) that cover all validation rules (see Tests section)

You must also provide:
- `pyproject.toml` with minimal dependencies to run CLI + tests
- A console entrypoint `saiph` wired to the CLI module

## Schema: TripleBarrierLabelerConfig V1

### Required fields
- `horizon_bars`: int >= 1
- `atr_period`: int >= 1
- `sl_atr_mult`: float > 0
- `tp1_atr_mult`: float > 0
- `tp2_atr_mult`: float > 0

### Optional fields with defaults
- `entry_ref`: enum {CLOSE, MARK}, default CLOSE
- `tp1_fraction`: float, 0 < f < 1, default 0.5
- `tp2_fraction`: float, 0 < f < 1, default 0.5

### Mandatory validation rules
- `tp2_atr_mult > tp1_atr_mult`
- `abs((tp1_fraction + tp2_fraction) - 1.0) <= 1e-9`
- `horizon_bars >= 1`
- `atr_period >= 1`
- all multipliers > 0

## YAML example (must exist EXACTLY as file)
Path: `configs/labs/lab001_triple_barrier.yml`

```yml
lab_id: lab001_triple_barrier
symbol: BTCUSDT
tf: 15m  # informational only in CONTRACT_0001

labeler:
  kind: triple_barrier
  config:
    horizon_bars: 16
    atr_period: 14
    sl_atr_mult: 1.0
    tp1_atr_mult: 1.0
    tp2_atr_mult: 2.0
    entry_ref: CLOSE
    tp1_fraction: 0.5
    tp2_fraction: 0.5
```

## CLI Requirement
Command:

saiph lab validate --config configs/labs/lab001_triple_barrier.yml

Behavior:

If the file does not exist -> error

If YAML cannot be parsed -> error

If labeler.kind != triple_barrier -> error with a clear message

If schema invalid -> error with a clear message listing what failed

If valid -> print OK and exit code 0

## Tests (pytest) — MUST implement
Create tests that assert:

Valid config passes

tp2_atr_mult <= tp1_atr_mult fails

horizon_bars = 0 fails

atr_period = 0 fails

any multiplier <= 0 fails

fractions not summing to 1.0 fails

## DO NOT IMPLEMENT YET
ATR calculation

forward barrier simulation

event labeling logic

any trading/backtest logic
This contract is ONLY config + validation scaffold.

## Definition of Done
pytest passes

saiph lab validate --config configs/labs/lab001_triple_barrier.yml prints OK and exits 0

No triple barrier math exists in the codebase

