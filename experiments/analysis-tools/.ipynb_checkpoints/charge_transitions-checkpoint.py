"""Fit isolated charge steps in one monotonic gate-voltage sweep."""
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks


def _step(u, center, theta, A, s2, L, C):
    d = u - center
    return (A + s2*d) * np.tanh(d / (2*theta)) + L*d + C


def fit_charge_transitions(x, current, *, centers=None, prominence=None,
                           half_window=None, smooth_points=2, plot=True):
    """Return one DataFrame row per candidate, including unsuccessful fits.

    x and current are matching 1D arrays from a single sweep in either
    direction. x0, theta, centers and half_window use the units of x.
    prominence sets the minimum prominence of the absolute, background-
    subtracted slope in current per x unit. The default is 5 robust noise
    scales. smooth_points is the Gaussian sigma in uniform-grid samples,
    used only for detection. centers overrides automatic detection.
    Windows extend to neighbor midpoints or trace ends, optionally capped
    at half_window on each side. Inspect the plot and status before using
    the widths. theta_err is the local least-squares standard error.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(current, dtype=float)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Supply matching one-dimensional voltage and current arrays.")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 8:
        raise ValueError("At least eight finite samples are needed.")
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    if np.any(np.diff(x) <= 0):
        raise ValueError("Supply one strictly monotonic sweep at a time.")
    if half_window is not None and not (0 < half_window < np.inf):
        raise ValueError("half_window must be positive and finite.")

    if centers is None:
        if not (0 < smooth_points < np.inf):
            raise ValueError("smooth_points must be positive and finite.")
        grid = np.linspace(x[0], x[-1], len(x))
        slope = gaussian_filter1d(np.interp(grid, x, y), smooth_points,
                                  order=1, mode="nearest") / (grid[1] - grid[0])
        signal = np.abs(slope - np.median(slope))
        threshold = prominence
        if threshold is None:
            threshold = 5 * 1.4826 * np.median(signal)
        peaks, _ = find_peaks(signal, prominence=threshold)
        centers = grid[peaks]
    else:
        centers = np.sort(np.atleast_1d(np.asarray(centers, dtype=float)))
        if (centers.ndim != 1 or not np.all(np.isfinite(centers))
                or np.any((centers <= x[0]) | (centers >= x[-1]))
                or np.any(np.diff(centers) == 0)):
            raise ValueError("centers must be distinct voltages inside the trace.")

    edges = np.r_[x[0], (centers[:-1] + centers[1:]) / 2, x[-1]]
    names = ["x0", "theta", "A", "s2", "L", "C", "theta_err"]
    rows = []
    if plot:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
        ax.plot(x, y, ".", color="0.65", ms=3, label="Raw current")
        ax.set(xlabel="Gate voltage (input units)", ylabel="Current (input units)")

    for i, center in enumerate(centers):
        lo, hi = edges[i:i+2]
        if half_window is not None:
            lo, hi = max(lo, center-half_window), min(hi, center+half_window)
        start, stop = np.searchsorted(x, [lo, hi])
        if hi == x[-1]:
            stop = len(x)
        xx, yy = x[start:stop], y[start:stop]
        row = dict(candidate=center, lo=lo, hi=hi, n=len(xx))
        row.update(dict.fromkeys(names, np.nan))
        rows.append(row)
        if len(xx) < 8 or min(sum(xx < center), sum(xx > center)) < 3:
            row["status"] = "too few samples on one or both sides"
            continue
        span, height = np.ptp(xx), np.ptp(yy)
        if height == 0:
            row["status"] = "flat window"
            continue

        # Scaling makes the same fit work for V or mV, and A or nA.
        u = (xx - center) / span
        offset = np.median(yy)
        v = (yy - offset) / height
        k = max(2, len(u)//6)
        left = np.polyfit(u[:k], v[:k], 1)
        right = np.polyfit(u[-k:], v[-k:], 1)
        s2, A = (right - left) / 2
        L, C = (right + left) / 2
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                p, cov = curve_fit(
                    _step, u, v, p0=[0, 0.04, A, s2, L, C],
                    bounds=([u[0], 1e-10, *([-np.inf]*4)],
                            [u[-1], 1, *([np.inf]*4)]),
                    x_scale="jac", max_nfev=3000)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            row["status"] = f"fit failed: {exc}"
            continue

        c, w, A, s2, L, C = p
        err = np.sqrt(cov[1, 1])
        row.update(zip(names, [center+c*span, w*span, A*height,
                               s2*height/span, L*height/span, offset+C*height,
                               err*span]))
        # Check coverage of the fitted 10–90% interval on the raw grid.
        shoulder = np.log(9)*w
        if min(c-u[0], u[-1]-c) < shoulder:
            status = "window misses part of step"
        elif np.count_nonzero(np.abs(u-c) <= shoulder) < 3:
            status = "width undersampled"
        elif not np.isfinite(err) or err >= w:
            status = "width poorly constrained"
        else:
            status = "ok"
        row["status"] = status
        if plot:
            uf = np.linspace(u[0], u[-1], 250)
            ax.plot(center + uf*span, offset + height*_step(uf, *p))
    if plot:
        ax.plot(centers, np.interp(centers, x, y), "kx", label="Candidates")
        ax.legend()
    return pd.DataFrame(rows, columns=["candidate", "lo", "hi", "n", *names, "status"])
