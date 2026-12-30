"""Causality, integration and fitting checks for the rolling rate model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seismic_bench.baselines.rolling_etas import (
    RollingETAS,
    _axis,
    _discount,
    _fit,
    _trigger,
)
from seismic_bench.bench.grid import Grid
from seismic_bench.bench.run import load_model
from seismic_bench.bench.split import Window

GRID = Grid(-120.0, -118.0, 34.0, 36.0, 0.5)
START = pd.Timestamp("2001-01-01", tz="UTC")
DAY = pd.Timedelta(days=1)


def _window(days=240, gap=0):
    end = START + days * DAY
    return Window(START, end, end + gap * DAY, end + (gap + 30) * DAY)


def _events(days):
    i = np.arange(len(days))
    return pd.DataFrame(
        {
            "time": START + pd.to_timedelta(days, unit="D"),
            "magnitude": 3.0 + (i % 3) / 2.0,
            "longitude": -119.6 + (i % 2),
            "latitude": 34.2 + (i % 2),
        }
    )


def test_component_masses_and_omori_integral():
    edges = np.arange(5.0)
    mass = _axis(edges, np.array([0.0, 2.0]), np.array([0.02, 0.05]))
    np.testing.assert_allclose(mass.sum(axis=1), 1.0)
    np.testing.assert_allclose(mass[1], [0.0, 0.5, 0.5, 0.0], atol=1e-12)
    ages = np.array([0.0, 3.0, 500.0])
    assert np.all(np.diff(_trigger(ages, 30.0)) < 0)
    np.testing.assert_allclose(
        _trigger(ages, 30.0), _trigger(ages, 10.0) + _trigger(ages + 10.0, 20.0)
    )


def test_discount_looks_back_within_each_cell():
    days = np.array([0.0, 1.0, 2.0, 3.0, 9.5])
    cell = np.array([0, 1, 0, 0, 0])
    np.testing.assert_allclose(_discount(cell, days), [1.0, 1.0, 0.5, 1 / 3, 0.5])


def test_fitted_mass_includes_empty_cells_and_intervals():
    # Two occupied cells have (3, 1) observations. The exposures include
    # other, zero-count cells, so the optimal amplitudes are 3/6 and 1/4.
    rows = np.eye(2)[[0, 0, 0, 1]]
    exposure = np.array([6.0, 4.0])
    coefficients = _fit(rows, exposure)
    np.testing.assert_allclose(coefficients, [0.5, 0.25])
    np.testing.assert_allclose(exposure @ coefficients, 4.0)


def test_forecast_ignores_future_gap_and_out_of_domain_events():
    window = _window(gap=10)
    model = load_model("rolling-etas")
    events = _events([0, 22, 34, 45, 51, 120, 180, 181, 211, 239])
    original = model.forecast(events, GRID, window)
    extra = _events([-1, 240, 241, 250, 270, 23, 170])
    extra.loc[5, "magnitude"] = 2.5
    extra.loc[6, "longitude"] = -100.0
    mixed = pd.concat([events, extra], ignore_index=True).sample(frac=1.0, random_state=43)
    np.testing.assert_allclose(model.forecast(mixed, GRID, window), original)
    assert original.shape == (GRID.n_cells,)
    assert np.all(np.isfinite(original) & (original > 0.0))


def test_short_or_empty_history():
    model = RollingETAS()
    empty = model.forecast(pd.DataFrame(), GRID, _window())
    np.testing.assert_allclose(empty.sum(), 30 / 365.25)
    one = model.forecast(_events([5]), GRID, _window(days=15))
    np.testing.assert_allclose(one.sum(), 2.0)
    assert np.all(one > 0.0)
