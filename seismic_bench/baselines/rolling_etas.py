"""Forecast-horizon calibration of an ETAS-inspired rate model.

Given a forecast origin, replay *finished* windows inside the supplied history.
For each, only events before that inner origin generate predictors. Fit new
nonnegative amplitudes by Poisson likelihood, then project to the requested
horizon. This fits count forecasts, not the continuous-time ETAS likelihood.

The magnitude productivity and Omori law follow the ETAS formulation of
Ogata (1988), doi:10.1080/01621459.1988.10478560. Here the kernel shapes
are fixed, the spatial kernels are Gaussian, and the fitted amplitudes
describe a whole forecast horizon. No simulated offspring are added.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ..bench.grid import Grid
from ..bench.split import Window

# Spatial scales in km. Project longitude at each source latitude.
WIDTHS = (4.0, 25.0, 100.0)
TRIGGER_KM = 5.0
RUPTURE_EXPONENT = 0.2
BURST_DAYS = 7.0
KM_PER_DEGREE = 111.19
C_DAYS = 0.02
P = 1.1
ALPHA = 0.8
DIFFUSE = 0.01


def _axis(edges: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Integral over each interval, conditional on falling in the domain."""
    prob = np.diff(ndtr((edges[None, :] - loc[:, None]) / scale[:, None]), axis=1)
    return prob / prob.sum(axis=1, keepdims=True)


def _kernels(
    grid: Grid, lon: np.ndarray, lat: np.ndarray, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = grid.lon_min + grid.cell_deg * np.arange(grid.n_lon + 1)
    y = grid.lat_min + grid.cell_deg * np.arange(grid.n_lat + 1)
    dx = KM_PER_DEGREE * np.cos(np.deg2rad(lat.clip(-89.9, 89.9)))
    return _axis(x, lon, sigma / dx), _axis(y, lat, sigma / KM_PER_DEGREE)


def _discount(cell: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Discount bursts for the background, keeping every trigger at full strength.

    Each source contributes 1/(1 + earlier same-cell events in the last week).
    The weight never changes after arrival, so a prefix is safe to reuse.
    """
    counts = np.zeros(int(cell.max()) + 1, dtype=int)
    strength = np.empty(len(days))
    left = 0
    for i, t in enumerate(days):
        while days[left] < t - BURST_DAYS:
            counts[cell[left]] -= 1
            left += 1
        counts[cell[i]] += 1
        strength[i] = 1.0 / counts[cell[i]]
    return strength


def _trigger(age: np.ndarray, horizon: float) -> np.ndarray:
    """Omori probability in [age, age+horizon), normalized over [0, infinity)."""
    left = age + C_DAYS
    return (C_DAYS / left) ** (P - 1.0) * -np.expm1((1.0 - P) * np.log1p(horizon / left))


def _fit(rows: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    """Fit absolute intensities from one predictor row per realized event.

    The negative log likelihood up to constants is exposure @ a - sum(log(rows @ a)).
    At its minimum the fitted total is the observed count n. Thus a = n*q/exposure,
    with q a probability vector. EM fits q on the resulting mixture. Zero-count
    cells contribute to exposure without storing them. The optimizer is deterministic.
    """
    x = rows / exposure
    q = np.full(x.shape[1], 1.0 / x.shape[1])
    for _ in range(1024):
        update = q * (x.T @ (1.0 / (x @ q))) / len(x)
        if np.max(np.abs(update - q)) < 1e-10:
            q = update
            break
        q = update
    return len(x) * q / exposure


class RollingETAS:
    """Three stationary and two triggering components, refitted at every origin."""

    name = "rolling-etas"

    def __init__(self, min_magnitude: float = 3.0) -> None:
        self.min_magnitude = float(min_magnitude)

    def describe(self) -> dict[str, object]:
        return {
            "model": type(self).__name__,
            "author": "Yihao WANG",
            "parameters_fit": True,
            "fit": "Poisson amplitudes on completed inner forecast windows",
            "time_dependent": True,
            "min_magnitude": self.min_magnitude,
            "background_km": list(WIDTHS),
            "burst_days": BURST_DAYS,
            "trigger_km": TRIGGER_KM,
            "rupture_exponent": RUPTURE_EXPONENT,
            "alpha": [0.0, ALPHA],
            "c_days": C_DAYS,
            "p": P,
            "diffuse": DIFFUSE,
        }

    def forecast(self, training_events: pd.DataFrame, grid: Grid, window: Window) -> np.ndarray:
        horizon = window.duration_days
        span = window.training_days
        gap = (window.test_start - window.train_end).total_seconds() / 86400.0
        events = training_events
        if not events.empty:
            events = window.training_events(events)
            events = events.loc[grid.contains(events) & (events["magnitude"] >= self.min_magnitude)]
        if events.empty:
            return np.full(grid.n_cells, horizon / (365.25 * grid.n_cells))
        events = events.sort_values(["time", "longitude", "latitude", "magnitude"])
        lon = events["longitude"].to_numpy(dtype=float)
        lat = events["latitude"].to_numpy(dtype=float)
        dm = events["magnitude"].to_numpy(dtype=float) - self.min_magnitude
        days = (events["time"] - window.train_start).dt.total_seconds().to_numpy() / 86400.0
        cell = grid.index_of(lon, lat)
        strength = _discount(cell, days)
        productivity = 10.0 ** (ALPHA * dm)

        # Separable Gaussian cell integrals use O(events * (rows + columns)) memory.
        shape = [np.full(len(events), w) for w in WIDTHS]
        shape += [np.full(len(events), TRIGGER_KM), TRIGGER_KM * 10.0 ** (RUPTURE_EXPONENT * dm)]
        kernels = [_kernels(grid, lon, lat, width) for width in shape]

        def project(
            origin: float, target: np.ndarray | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
            # origin is the information cutoff. The horizon starts gap days later.
            n = int(np.searchsorted(days, origin, side="left"))
            direct = _trigger(origin + gap - days[:n], horizon)
            base = strength[:n] * (horizon / origin)
            weights = [base, base, base, direct, direct * productivity[:n]]
            totals = np.array([w.sum() for w in weights])
            columns = []
            for (x, y), weight in zip(kernels, weights, strict=True):
                if target is None:
                    col = ((y[:n].T * weight) @ x[:n]).ravel()
                else:
                    iy, ix = np.divmod(target, grid.n_lon)
                    col = weight @ (x[:n, ix] * y[:n, iy])
                columns.append(col)
            basis = np.column_stack(columns)
            return (1.0 - DIFFUSE) * basis + DIFFUSE * totals / grid.n_cells, totals

        # Inner windows are consecutive, ending at train_end. Allow at least
        # one horizon of warm-up. Include zero-event windows in the exposure.
        rows = []
        exposure = np.zeros(len(kernels))
        for offset in range(1, int((span - gap) / horizon)):
            start = span - offset * horizon
            if start - gap <= days[0]:
                break
            lo, hi = np.searchsorted(days, [start, start + horizon])
            target, count = np.unique(cell[lo:hi], return_counts=True)
            values, totals = project(start - gap, target)
            exposure += totals
            if len(target):
                rows.append(np.repeat(values, count, axis=0))

        forecast, _ = project(span)
        if not rows:
            # No completed inner windows with events. Use the middle bandwidth.
            return forecast[:, 1]
        return forecast @ _fit(np.vstack(rows), exposure)
