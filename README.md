# MLOps Batch Signal Pipeline

A minimal, reproducible batch job that reads OHLCV data, computes a rolling
mean on `close`, derives a binary trading signal, and emits structured
metrics + logs. Built for the Task 0 technical assessment (MetaStackerBandit
trading-signal pipeline style).

## What it does

1. Loads and validates `config.yaml` (`seed`, `window`, `version`)
2. Loads and validates `data.csv` (must contain a numeric `close` column)
3. Computes `rolling_mean = close.rolling(window).mean()`
4. Derives `signal = 1 if close > rolling_mean else 0`
5. Writes `metrics.json` (machine-readable) and `run.log` (human-readable)
6. Prints the final metrics JSON to stdout
7. Exits `0` on success, non-zero on any failure

## Files

| File | Purpose |
|---|---|
| `run.py` | Main pipeline script |
| `config.yaml` | Pipeline config (seed / window / version) |
| `data.csv` | Provided OHLCV input, 10,000 rows |
| `requirements.txt` | Pinned Python dependencies |
| `Dockerfile` | Container build definition |
| `metrics.json` | Sample output from a successful run |
| `run.log` | Sample log from that same run |

`data.csv` contains `timestamp, open, high, low, close, volume_btc,
volume_usd`. `run.py` only reads `close` and otherwise makes no
assumptions about the other columns, so it works unchanged against any
CSV that has a numeric `close` column.

## Local run

```bash
pip install -r requirements.txt

python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

No paths are hardcoded anywhere in `run.py` — all four are required CLI
arguments (`argparse`), so this works from any working directory with any
file names/locations.

## Docker

Build:
```bash
docker build -t mlops-task .
```

Run:
```bash
docker run --rm mlops-task
```

The container copies `run.py`, `config.yaml`, `data.csv`, and
`requirements.txt` into `/app`, installs dependencies, and runs the exact
CLI contract above using in-container paths. `metrics.json` and `run.log`
are written inside the container, and the metrics JSON is also printed to
stdout (visible from `docker run` directly) so the run can be evaluated
without needing to `docker cp` files out.

To pull the files out of the container instead of just reading stdout:
```bash
docker run --name mlops-task-run mlops-task
docker cp mlops-task-run:/app/metrics.json .
docker cp mlops-task-run:/app/run.log .
docker rm mlops-task-run
```

## Determinism

- `seed` from `config.yaml` is applied via `numpy.random.seed(seed)`
  immediately after config validation.
- All computation (`pandas.rolling().mean()`, elementwise comparison) is
  deterministic given fixed input data and config — no other randomness is
  used in the pipeline itself.
- Running the same `data.csv` + `config.yaml` twice produces byte-identical
  `metrics.json` output except for `latency_ms` (wall-clock runtime, which
  is expected to vary run to run).

## Handling the first `window - 1` rows

`close.rolling(window=window, min_periods=window).mean()` produces `NaN`
for the first `window - 1` rows, since there isn't yet a full window of
data to average. These rows are **excluded** from both `rows_processed`
and `signal_rate` — they are not forward-filled, backfilled, or defaulted
to `0`. Filling them would either fabricate a signal from an incomplete
window or systematically bias `signal_rate` toward whichever fill value is
chosen, which is worse than simply reporting on the rows where the signal
is actually well-defined. This is implemented in `compute_rolling_signal()`
and `main()` in `run.py`, and logged via `df.dropna(subset=[...])` before
metrics are computed.

## Error handling

Every validation and runtime failure is caught, logged with a specific
message, and written to `metrics.json` in the error shape below — the
metrics file is *always* written, on both success and failure paths (via
try/except/finally-style control flow in `main()`), and the process exits
non-zero. Explicitly handled cases:

- missing input file
- empty input file
- malformed / unparseable CSV
- missing `close` column
- non-numeric `close` column (coerced where possible, else fatal)
- missing config file
- invalid YAML
- missing or wrong-typed config keys (`seed`, `window`, `version`)
- invalid `window` value (< 2)
- no rows with a complete rolling window

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 19,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high', 'low', 'volume']"
}
```

## Logging

`run.log` uses Python's `logging` module (not `print`) and records, with
timestamps and levels: job start, config load/validation, rows loaded,
rolling mean computation, signal generation, metrics summary, job end +
status, and full tracebacks for any unexpected exception.
