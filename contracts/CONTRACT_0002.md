# CONTRACT_0002 — CURSOR — Triple Barrier Labeler (ATR + event labeling) + tests — DONE

## YOU ARE CURSOR. DO NOT DEVIATE.
Implement the Triple Barrier labeling logic now. Keep it deterministic and test-driven.

## Preconditions
CONTRACT_0001 already exists and passes:
- `saiph lab validate --config configs/labs/lab001_triple_barrier.yml`
- pytest passes

## Goal
Implement the actual Triple Barrier labeler:
- Compute ATR (Wilder/RMA) using ONLY past data up to t (no lookahead)
- For each bar t (entry at reference price), search forward up to horizon_bars
- Determine which barrier is hit first: SL, TP1, TP2, or TIMEOUT
- Output a label table aligned to input rows

## Non-negotiables
1) No lookahead:
   - ATR at t must not depend on any bar > t
   - Barriers for event at t use ATR[t] and entry_price[t]
2) Deterministic tie-break:
   - If in the same future candle both TP and SL are hit, label must be **SL** (conservative)
   - If TP1 and TP2 both hit (high >= TP2), label **TP2**
3) Side handling:
   - Support optional `side` column in input: +1 (LONG) or -1 (SHORT)
   - If missing, default side = +1
4) Warmup:
   - For rows where ATR is not available (before atr_period), label must be `NO_LABEL`
5) No trading/backtest yet. Only labels + barrier prices metadata.

## Required dependencies (update pyproject.toml if missing)
- numpy
- pandas

## Input contract
A pandas DataFrame with columns:
- `ts` (int or datetime-like, monotonic increasing)
- `open`, `high`, `low`, `close` (float)
Optional:
- `side` (+1/-1)

If columns missing -> raise ValueError with clear message.

## Entry reference
Use `entry_ref` from config:
- CLOSE: entry_price[t] = close[t]
- MARK: NOT available in offline data -> for now treat MARK as close[t] BUT emit a warning in code comment.
(Do NOT add external market price fetching.)

## ATR definition
True Range (TR):
- TR[t] = max(high[t]-low[t], abs(high[t]-close[t-1]), abs(low[t]-close[t-1]))
ATR Wilder (RMA):
- atr[t] = (atr[t-1]*(period-1) + TR[t]) / period
Initialize:
- atr[period-1] = mean(TR[1..period-1]) (or TR rolling mean consistent and documented)
All choices must be documented and unit-tested (basic sanity).

## Barriers
For each t with atr available:
LONG (side=+1):
- sl = entry - sl_atr_mult*atr[t]
- tp1 = entry + tp1_atr_mult*atr[t]
- tp2 = entry + tp2_atr_mult*atr[t]
SHORT (side=-1):
- sl = entry + sl_atr_mult*atr[t]
- tp1 = entry - tp1_atr_mult*atr[t]
- tp2 = entry - tp2_atr_mult*atr[t]

## Forward scan
Look at future bars i = t+1 .. min(t+horizon_bars, n-1)
Define hits per bar using OHLC:
LONG:
- sl_hit if low[i] <= sl
- tp1_hit if high[i] >= tp1
- tp2_hit if high[i] >= tp2
SHORT:
- sl_hit if high[i] >= sl
- tp1_hit if low[i] <= tp1
- tp2_hit if low[i] <= tp2

Event decision:
- If sl_hit and (tp1_hit or tp2_hit) in same bar -> SL
- Else if tp2_hit -> TP2
- Else if tp1_hit -> TP1
- Else continue
If none hit -> TIMEOUT

## Output contract
Return a pandas DataFrame with same length as input and at least:
- `event` one of {NO_LABEL, SL, TP1, TP2, TIMEOUT}
- `entry_price`, `atr`
- `sl_price`, `tp1_price`, `tp2_price`
- `hit_index` (int or null) : the index i where event happened
- `hit_ts` (ts value at hit_index or null)

For NO_LABEL rows, barrier prices can be null.

## Code placement
Respect the existing structure created in CONTRACT_0001.
Add a new module, e.g.:
- `saiph/labeling/triple_barrier.py` (create package if needed)
or similar, BUT keep imports stable and minimal.

Expose a function:
- `label_triple_barrier(df: pd.DataFrame, cfg: TripleBarrierLabelerConfig) -> pd.DataFrame`

## CLI extension (required)
Add:
- `saiph lab label --config <path> --input <csv_path> --output <csv_path>`
It should:
- load YAML
- validate config
- load CSV into DataFrame
- run labeler
- save output CSV
This is for smoke testing only.

## Tests (pytest) required
Create synthetic data tests (no external files required):
1) Uptrend where TP1 is hit before SL -> event TP1
2) Strong up move where TP2 is hit -> event TP2
3) Down move hitting SL -> event SL
4) No barrier hit within horizon -> TIMEOUT
5) Tie case in same candle (both SL and TP hit) -> event SL
6) NO_LABEL for rows before ATR warmup
7) No-lookahead check:
   - Compute labels/ATR on df
   - Modify future bars (after a t) and ensure atr[t] does not change

## Definition of Done
- `pytest` passes
- `saiph lab validate ...` still passes
- `saiph lab label ...` works on a small synthetic CSV
- No lookahead violations
