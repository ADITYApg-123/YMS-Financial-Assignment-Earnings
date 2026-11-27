#!/usr/bin/env python3
"""Rebuild the as-of-date stock priors and model snapshots from the training data."""

import argparse
import csv
from datetime import date
import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from predict import day_features, read_info
from nse_filings import FILING_COLUMNS, build_calendar


PRIOR_COLUMNS = ("stock_move_rate", "market_move_rate", "stock_log_excursion", "market_log_excursion")
MIN_FIT_ROWS = 400
FIT_HALF_LIFE = 125.0


def ordinal(value):
    return date(int(value[:4]), int(value[4:6]), int(value[6:])).toordinal()


def training_labels(path):
    days = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            current = days.setdefault(row["date"], {})
            name = row["name"]
            if name in current:
                raise ValueError(f"Duplicate training label for {row['date']} {name}")
            result = row["moved"].lower()
            if result not in {"true", "false"}:
                raise ValueError(f"Unrecognized label {result!r}")
            excursion = min(8.0, max(0.4, float(row["max_move_pct"])))
            current[name] = (result == "true", log(excursion / 2.0))
    return dict(sorted(days.items()))


def stock_priors(forecast_date, history, names):
    move_weights = dict.fromkeys(names, 0.0)
    moved = dict.fromkeys(names, 0.0)
    excursion_weights = dict.fromkeys(names, 0.0)
    excursions = dict.fromkeys(names, 0.0)
    to_day = ordinal(forecast_date)
    for train_date, labels in history.items():
        if train_date >= forecast_date:
            break
        days_ago = to_day - ordinal(train_date)
        move_weight = 2.0 ** (-days_ago / 40.0)
        excursion_weight = 2.0 ** (-days_ago / 80.0)
        for name, (move, excursion) in labels.items():
            move_weights[name] += move_weight
            moved[name] += move_weight * move
            excursion_weights[name] += excursion_weight
            excursions[name] += excursion_weight * excursion

    market_move = (sum(moved.values()) + 300 * 0.4) / (sum(move_weights.values()) + 300)
    total_excursion_weight = sum(excursion_weights.values())
    market_excursion = sum(excursions.values()) / total_excursion_weight if total_excursion_weight else 0.0
    rows = {}
    for name in names:
        stock_move = (moved[name] + 9 * market_move) / (move_weights[name] + 9)
        stock_excursion = (excursions[name] + 9 * market_excursion) / (excursion_weights[name] + 9)
        rows[name] = dict(zip(PRIOR_COLUMNS, (stock_move, market_move, stock_excursion, market_excursion)))
    return rows


def fit_logistic(samples, trained_through, ridge):
    if len(samples) < MIN_FIT_ROWS:
        return None
    features, targets, days = zip(*samples)
    features = np.asarray(features)
    targets = np.asarray(targets, dtype=float)
    weights = np.exp2(-(trained_through + 1 - np.asarray(days)) / FIT_HALF_LIFE)
    penalties = np.full(features.shape[1], ridge)
    penalties[0] = 2.0

    def loss(coefficients):
        logits = features @ coefficients
        regularization = penalties * coefficients
        value = weights @ (np.logaddexp(0, logits) - targets * logits) + 0.5 * (coefficients @ regularization)
        gradient = features.T @ (weights * (expit(logits) - targets)) + regularization
        return value, gradient

    fit = minimize(loss, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Logistic fit failed: {fit.message}")
    return np.round(fit.x, 10).tolist()


def build_model(labels, historical_dir, names):
    full_samples = []
    partial_samples = []
    states = []
    for train_date, truth in labels.items():
        day = ordinal(train_date)
        current = read_info(historical_dir / f"{train_date}_n50.info.csv")
        priors = stock_priors(train_date, labels, names)
        features = day_features(current, priors)
        if set(features) != set(truth):
            raise ValueError(f"Historical rows and training labels disagree on {train_date}")
        for name, stock in features.items():
            moved, _ = truth[name]
            partial_samples.append((stock.partial, moved, day))
            if stock.full is not None:
                full_samples.append((stock.full, moved, day))

        states.append({
            "trained_through": train_date,
            "full": fit_logistic(full_samples, day, 22.0),
            "partial": fit_logistic(partial_samples, day, 25.0),
        })
    return {"states": states}


def write_priors(path, forecast_dates, labels, names, calendar):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("date", "name", *PRIOR_COLUMNS, *FILING_COLUMNS))
        for forecast_date in forecast_dates:
            priors = stock_priors(forecast_date, labels, names)
            for name in names:
                values = (f"{priors[name][column]:.12f}" for column in PRIOR_COLUMNS)
                writer.writerow((forecast_date, name, *values, *calendar[forecast_date][name]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", default=Path("data/all_dates.txt"), type=Path)
    parser.add_argument("--names", default=Path("data/n50_names.txt"), type=Path)
    parser.add_argument("--labels", default=Path("data/train_labels.csv"), type=Path)
    parser.add_argument("--historical-info", default=Path("data/historical_info"), type=Path)
    parser.add_argument("--out", default=Path("user_historical_info.csv"), type=Path)
    parser.add_argument("--model-out", type=Path, help="Defaults to model.json alongside --out")
    parser.add_argument("--filings-cache", type=Path, help="Reuse NSE exchange records from this directory when rebuilding")
    args = parser.parse_args()

    names = sorted(set(args.names.read_text(encoding="utf-8").split()))
    labels = training_labels(args.labels)
    forecast_dates = sorted(set(args.dates.read_text(encoding="utf-8").split()))
    model = build_model(labels, args.historical_info, names)
    model_path = args.model_out or args.out.with_name("model.json")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        calendar = build_calendar(forecast_dates, names, args.filings_cache or Path(temp))
    write_priors(args.out, forecast_dates, labels, names, calendar)
    model_path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(forecast_dates)} dates × {len(names)} symbols to {args.out}")
    print(f"Wrote {len(model['states'])} training snapshots to {model_path}")


if __name__ == "__main__":
    main()
