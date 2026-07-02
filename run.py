#!/usr/bin/env python3
"""
run.py -- Minimal MLOps-style batch job.

Loads a YAML config, reads an OHLCV CSV, computes a rolling mean on `close`,
derives a binary signal (close > rolling_mean), and writes structured
metrics (metrics.json) plus detailed logs (run.log).

Usage:
    python run.py --input data.csv --config config.yaml \
                   --output metrics.json --log-file run.log

Exit codes:
    0  success
    1  any validation / runtime failure (metrics.json is still written,
       with status="error", before exiting)
"""

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_KEYS = {"seed": int, "window": int, "version": str}


class PipelineError(Exception):
    """Raised for any expected/validated failure in the pipeline."""


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise PipelineError(f"Config file not found: {config_path}")

    try:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise PipelineError(f"Config file is not valid YAML: {e}")

    if not isinstance(config, dict):
        raise PipelineError(
            "Config file must parse to a mapping/dict of key-value pairs "
            f"(got {type(config).__name__})"
        )

    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise PipelineError(f"Config missing required key(s): {missing}")

    for key, expected_type in REQUIRED_CONFIG_KEYS.items():
        value = config[key]
        # bool is a subclass of int in Python -- explicitly reject it for seed/window
        if expected_type is int and isinstance(value, bool):
            raise PipelineError(f"Config key '{key}' must be an int, got bool")
        if not isinstance(value, expected_type):
            raise PipelineError(
                f"Config key '{key}' must be of type {expected_type.__name__}, "
                f"got {type(value).__name__}"
            )

    if config["window"] < 2:
        raise PipelineError(
            f"Config key 'window' must be >= 2, got {config['window']}"
        )

    logger.info(
        "Config loaded + validated: seed=%s, window=%s, version=%s",
        config["seed"], config["window"], config["version"],
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise PipelineError(f"Input data file not found: {input_path}")

    if path.stat().st_size == 0:
        raise PipelineError(f"Input data file is empty: {input_path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise PipelineError(f"Input data file has no parsable data: {input_path}")
    except pd.errors.ParserError as e:
        raise PipelineError(f"Input data file is not valid CSV: {e}")

    if df.empty:
        raise PipelineError(f"Input data file contains no rows: {input_path}")

    if "close" not in df.columns:
        raise PipelineError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    if not pd.api.types.is_numeric_dtype(df["close"]):
        coerced = pd.to_numeric(df["close"], errors="coerce")
        if coerced.isna().all():
            raise PipelineError("Column 'close' is not numeric and could not be coerced")
        logger.warning(
            "Column 'close' was not numeric dtype; coerced with pd.to_numeric "
            "(non-numeric values become NaN)"
        )
        df["close"] = coerced

    logger.info("Rows loaded from '%s': %d", input_path, len(df))
    return df


def compute_rolling_signal(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Computing rolling mean on 'close' (window=%d)", window)
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    logger.info("Rolling mean computation done")

    logger.info("Generating binary signal (1 if close > rolling_mean else 0)")
    # NOTE on NaN handling: the first (window-1) rows have no full rolling
    # window yet, so rolling_mean is NaN there. We deliberately do NOT
    # fillna/backfill these rows, since that would fabricate a signal from
    # incomplete data and bias signal_rate. Instead these rows are excluded
    # from rows_processed and signal_rate entirely (see main()).
    df["signal"] = np.where(df["close"] > df["rolling_mean"], 1, 0)
    df.loc[df["rolling_mean"].isna(), "signal"] = np.nan
    logger.info("Signal generation done")
    return df


def write_metrics(output_path: str, metrics: dict, logger: logging.Logger) -> None:
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics written to '%s': %s", output_path, json.dumps(metrics))


def main() -> int:
    parser = argparse.ArgumentParser(description="MLOps batch signal pipeline")
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to write log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.time()
    logger.info("Job start")
    logger.info(
        "Args: input=%s config=%s output=%s log_file=%s",
        args.input, args.config, args.output, args.log_file,
    )

    # version defaults to "v1" for error payloads in case config never loads
    version_for_error = "v1"

    try:
        config = load_config(args.config, logger)
        version_for_error = config["version"]

        np.random.seed(config["seed"])
        logger.info("Random seed set to %d for deterministic execution", config["seed"])

        df = load_dataset(args.input, logger)
        df = compute_rolling_signal(df, config["window"], logger)

        valid = df.dropna(subset=["rolling_mean", "signal"])
        rows_processed = int(len(valid))

        if rows_processed == 0:
            raise PipelineError(
                f"No rows had a complete rolling window (window={config['window']}, "
                f"total_rows={len(df)}); cannot compute signal_rate"
            )

        signal_rate = float(valid["signal"].mean())
        latency_ms = int(round((time.time() - start_time) * 1000))

        metrics = {
            "version": config["version"],
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }

        logger.info(
            "Metrics summary: rows_processed=%d signal_rate=%.4f latency_ms=%d",
            rows_processed, signal_rate, latency_ms,
        )

        write_metrics(args.output, metrics, logger)
        logger.info("Job end: status=success")
        print(json.dumps(metrics, indent=2))
        return 0

    except PipelineError as e:
        logger.error("Validation error: %s", e)
        metrics = {
            "version": version_for_error,
            "status": "error",
            "error_message": str(e),
        }
        write_metrics(args.output, metrics, logger)
        logger.info("Job end: status=error")
        print(json.dumps(metrics, indent=2))
        return 1

    except Exception as e:
        logger.error("Unexpected error: %s", e)
        logger.error(traceback.format_exc())
        metrics = {
            "version": version_for_error,
            "status": "error",
            "error_message": f"Unexpected error: {e}",
        }
        write_metrics(args.output, metrics, logger)
        logger.info("Job end: status=error")
        print(json.dumps(metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
