#!/usr/bin/env python3
"""Predict pre-open moves for one trading date using the evaluator's file interface."""

import argparse
from bisect import bisect_left, bisect_right
import csv
from dataclasses import dataclass
import json
from math import exp, isfinite, log
from pathlib import Path
from statistics import median


FULL_CUTOFF = 0.62
PARTIAL_CUTOFF = 0.75


@dataclass(frozen=True)
class Features:
    prior_logit: float
    full: tuple[float, ...] | None
    partial: tuple[float, ...]


@dataclass(frozen=True)
class PreopenStock:
    name: str
    has_iv: bool
    iv_level: float
    iv_change: float
    has_range: bool
    range_level: float
    close_edge: float
    turnover_change: float
    liquidity: float


def number(value, default=0.0):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return default
    return result if isfinite(result) else default


def bounded_log_ratio(numerator, denominator, limit):
    if numerator <= 0 or denominator <= 0:
        return 0.0
    return max(-limit, min(limit, log(numerator) - log(denominator)))


def probability(logit):
    odds = exp(-abs(logit))
    return (1.0 if logit >= 0 else odds) / (1.0 + odds)


def read_info(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_priors(path, date):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return {row["name"]: row for row in reader if row["date"] == date}


def day_features(rows, priors):
    day = []
    for row in rows:
        recent_iv = number(row.get("vix_1m"))
        raw_iv = number(row.get("vix"))
        implied_vol = raw_iv if raw_iv > 12 else recent_iv or raw_iv
        iv_level = 4.5 * bounded_log_ratio(implied_vol, 27, 1.1)
        iv_change = 5.0 * bounded_log_ratio(implied_vol, recent_iv, 0.8)
        high = number(row.get("phi"))
        low = number(row.get("plo"))
        close = number(row.get("pclose"))
        price_range = high - low
        range_available = price_range > 0 and low > 0 and close > 0
        range_level = 0.0
        close_edge = 0.0
        if range_available:
            range_level = 2.0 * bounded_log_ratio(price_range / close, 0.024, 1.6)
            close_edge = min(1.0, abs((2.0 * close - high - low) / price_range)) - 0.5
        turnover = number(row.get("mddv_20"))
        turnover_change = bounded_log_ratio(number(row.get("pvolume")), turnover, 2.0)
        liquidity = bounded_log_ratio(turnover, 4e9, 3.0)
        day.append(PreopenStock(row["name"], implied_vol > 0, iv_level, iv_change, range_available,
                               range_level, close_edge, turnover_change, liquidity))

    iv_levels = sorted(stock.iv_level for stock in day if stock.has_iv)
    ranges = [stock.range_level for stock in day if stock.has_range]
    market_range = median(ranges) if ranges else 0.0
    market_iv_change = median(stock.iv_change for stock in day if stock.has_iv) if iv_levels else 0.0
    market_turnover = median(stock.turnover_change for stock in day) if day else 0.0

    output = {}
    for stock in day:
        prior = priors.get(stock.name, {})
        market_move = number(prior.get("market_move_rate"), 0.4)
        stock_move = 6.0 * (number(prior.get("stock_move_rate"), market_move) - market_move)
        market_exc = number(prior.get("market_log_excursion"))
        stock_exc = 4.0 * (number(prior.get("stock_log_excursion"), market_exc) - market_exc)
        relative_turnover = stock.turnover_change - market_turnover
        partial = (1.0, stock_move, stock_exc, 4.0 * (market_move - 0.4), stock.liquidity,
                   relative_turnover, market_turnover)
        if not stock.has_iv:
            output[stock.name] = Features(0.0, None, partial)
            continue

        first_rank = bisect_left(iv_levels, stock.iv_level)
        last_rank = bisect_right(iv_levels, stock.iv_level)
        iv_rank = (first_rank + last_rank + 1) / (2.0 * len(iv_levels)) - 0.5
        prior_logit = (-0.18 + 0.67 * stock.iv_level + 0.28 * stock.range_level + 0.20 * stock_exc
                       + 0.10 * stock_move + 0.12 * iv_rank)
        full = (1.0, stock.iv_level, stock.range_level, stock_exc, stock_move, stock.close_edge, stock.iv_change,
                1.5 * market_range, 1.5 * market_iv_change, relative_turnover)
        output[stock.name] = Features(prior_logit, full, partial)
    return output


def model_probability(coefficients, features):
    return probability(sum(weight * value for weight, value in zip(coefficients, features, strict=True)))


def score(features, state):
    if features.full is None:
        partial_coefficients = state.get("partial")
        return model_probability(partial_coefficients, features.partial) if partial_coefficients else 0.0

    anchor = probability(features.prior_logit)
    coefficients = state.get("full")
    if not coefficients:
        return anchor
    fitted = model_probability(coefficients, features.full)
    return 0.85 * anchor + 0.15 * fitted


def is_move(features, state, filing=None):
    base = score(features, state)
    if features.full is None:
        return base >= PARTIAL_CUTOFF
    filing = filing or {}
    released = number(filing.get('earnings_released'))
    recent = number(filing.get('recent_earnings_meeting'))
    scheduled = number(filing.get('earnings_scheduled'))
    board = number(filing.get('board_outcome'))
    material = number(filing.get('material_filing'))
    shift = min(1.90, max(1.65 * released, .90 * recent) + .43 * scheduled + .32 * board + .33 * material)
    # Adding shift to the original log-odds is equivalent to this change in its decision threshold.
    cutoff = FULL_CUTOFF / (FULL_CUTOFF + (1.0 - FULL_CUTOFF) * exp(shift))
    return base >= cutoff


def state_as_of(path, date):
    with path.open(encoding="utf-8") as stream:
        states = json.load(stream)["states"]
    index = bisect_left([state["trained_through"] for state in states], date) - 1
    return states[index] if index >= 0 else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--historical-info", required=True, type=Path)
    parser.add_argument("--user-historical-info", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    rows = read_info(args.historical_info / f"{args.date}_n50.info.csv")
    priors = read_priors(args.user_historical_info, args.date)
    features = day_features(rows, priors)
    state = state_as_of(Path(__file__).with_name("model.json"), args.date)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"{args.date}.predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("name", "prediction"))
        writer.writerows((name, is_move(stock, state, priors.get(name))) for name, stock in features.items())


if __name__ == "__main__":
    main()
