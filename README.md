# Saiph Predictor - Triple Barrier Lab

## Installation

```bash
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest -q
```

## Validate Configuration

```bash
saiph lab validate --config configs/labs/lab001_triple_barrier.yml
```

## Label Data

```bash
saiph lab label --config configs/labs/lab001_triple_barrier.yml --input input.csv --output output.csv
```

## Contract Gates

**CONTRACT_0001** and **CONTRACT_0002** must remain green:
- All tests pass (`pytest -q`)
- CLI commands work correctly
- No breaking changes to config schema or labeling logic

