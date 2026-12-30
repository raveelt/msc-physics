"""Compare fitted transition centers with the SET DAC logged in each dat file."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

GATE = "bias3_2*100"


def collect_centers(scans, results, data_path):
    """Join successful x0 fits to manual temperatures and raw SET DAC values.

    Use one field and one consistently numbered set of transitions per call.
    Accept either a flat fit table or a dat/transition MultiIndex.
    """
    from h5_tools import get_metadata, get_dac_values

    rows = results if "dat" in results.columns else results.reset_index()
    good = rows["status"].eq("ok") & rows["dat"].isin(scans)
    points = rows.loc[good, ["dat", "transition", "x0"]].copy()
    points = points.loc[np.isfinite(points["x0"])].copy()
    if points.empty:
        raise ValueError("No successful center fits for the supplied dat numbers.")
    if points.duplicated(["dat", "transition"]).any():
        raise ValueError("Expected one fit per dat and transition.")

    # A single file may contain many transitions. Read its metadata only once.
    voltages = {}
    for dat in points["dat"].unique():
        path = Path(data_path) / f"dat{dat}.h5"
        metadata = get_metadata(str(path))
        try:
            voltage = float(get_dac_values(metadata)[GATE])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Cannot read {GATE} from {path}") from exc
        if not np.isfinite(voltage):
            raise ValueError(f"Nonfinite {GATE} in {path}")
        voltages[dat] = voltage

    points["temperature"] = points["dat"].map(scans)
    points["set_mV"] = points["dat"].map(voltages)
    return points.reset_index(drop=True)


def _fit_group(group):
    """Fit x0 = slope * set_mV + intercept using all individual scans."""
    x = group["set_mV"].to_numpy()
    y = group["x0"].to_numpy()
    levels = np.unique(x).size
    stats = dict(n=len(x), n_voltages=levels, span_mV=np.ptp(x),
                 slope=np.nan, slope_se=np.nan, intercept=np.nan,
                 r2=np.nan, status="too few distinct voltages")
    # Two voltage levels define a slope but cannot test for curvature.
    if levels < 3:
        return stats
    if np.ptp(y) == 0:
        stats.update(slope=0., intercept=y[0], status="constant center")
        return stats
    fit = linregress(x, y)
    stats.update(slope=fit.slope, slope_se=fit.stderr,
                 intercept=fit.intercept, r2=fit.rvalue**2, status="ok")
    return stats


def plot_centers_vs_set(points, temperature=None, *, annotate=False):
    """Return (figure, fit table). Omit temperature to overlay all temperatures.

    Each panel has its own absolute center scale in mV. The dashed lines
    are independent unweighted fits restricted to the observed voltage range.
    """
    if temperature is not None:
        points = points.loc[points["temperature"].eq(temperature)]
    if points.empty:
        raise ValueError("No matching scans for this temperature.")

    groups = points.groupby("transition", sort=True)
    cols = min(3, len(groups))
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=(4.3 * cols, 3.3 * rows + .5))
    temps = sorted(points["temperature"].unique())
    colors = dict(zip(temps, plt.get_cmap("viridis")(np.linspace(.08, .86, len(temps)))))
    summaries = []
    handles = {}

    for ax, (transition, panel) in zip(axes.flat, groups):
        for temp, group in panel.groupby("temperature"):
            color = colors[temp]
            x = group["set_mV"]
            handles[temp] = ax.scatter(x, group["x0"], color=color, s=30,
                                       alpha=.8, zorder=3)
            if annotate:
                for p in group.itertuples():
                    ax.annotate(str(p.dat), (p.set_mV, p.x0), xytext=(4, 4),
                                textcoords="offset points", fontsize=8)

            fit = _fit_group(group)
            summaries.append(dict(transition=transition, temperature=temp, **fit))
            if np.isfinite(fit["slope"]):
                ends = np.array([x.min(), x.max()])
                ax.plot(ends, fit["slope"] * ends + fit["intercept"],
                        "--", color=color, lw=1.5)

        ax.set_title(f"Transition {transition}")
        ax.ticklabel_format(useOffset=False)
        ax.grid(alpha=.2)
        ax.margins(.15)

    for ax in list(axes.flat)[len(groups):]:
        ax.remove()
    fig.supxlabel(f"SET DAC {GATE} (mV, as logged)")
    fig.supylabel("Fitted center (mV)")
    # Use a figure legend so missing transitions do not hide temperatures.
    fig.legend([handles[t] for t in temps], [f"{t:g} mK" for t in temps],
               loc="outside upper center", ncols=min(4, len(temps)), frameon=False)
    return fig, pd.DataFrame(summaries)
