"""Notebook analysis for repeated gate sweeps measured at several temperatures."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from charge_transitions import fit_charge_transitions


def _load_traces(scans, data_path, loader, dataset):
    if not scans:
        raise ValueError("Supply at least one scan.")
    traces = {}
    for num in scans:
        d, x, _ = loader(str(Path(data_path) / f"dat{num}.h5"), dataset)
        d = np.asarray(d)
        if d.ndim not in (1, 2):
            raise ValueError(f"Expected a 1D or 2D dataset in dat{num}.")
        trace = d.mean(axis=0) if d.ndim == 2 else d
        gate = np.linspace(float(x[0][1]), float(x[0][2]), trace.size)
        valid = np.isfinite(trace) & np.isfinite(gate)
        if valid.sum() < 8 or np.ptp(gate[valid]) == 0:
            raise ValueError(f"Too few usable gate samples in dat{num}.")
        traces[num] = gate[valid], trace[valid]
    return traces


def _select_centers(scans, traces, reference_dat, centers):
    if reference_dat is None:
        reference_dat = max(scans, key=lambda n: (np.ptp(traces[n][0]), -scans[n]))
    if reference_dat not in scans:
        raise ValueError("reference_dat must be a key in scans.")
    ref_gate, ref_trace = traces[reference_dat]

    if centers is None:
        count = int(input("How many charge transitions? "))
        if count < 1:
            raise ValueError("Enter at least one transition.")
        pick, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        ax.plot(ref_gate, ref_trace, lw=1)
        ax.set(xlabel="Gate voltage (mV)", ylabel="SET current (nA)")
        backend = plt.get_backend().lower()
        if backend in {"qtagg", "qt5agg", "tkagg", "macosx", "wxagg",
                       "gtk3agg", "gtk4agg", "qtcairo", "tkcairo"}:
            ax.set_title(f"dat{reference_dat} · left-click {count} step midpoints")
            plt.show(block=False)
            try:
                centers = [p[0] for p in pick.ginput(count, timeout=0)]
            finally:
                plt.close(pick)
        else:
            ax.set_title(f"dat{reference_dat} · read off {count} step midpoints")
            from IPython.display import display
            display(pick)
            plt.close(pick)
            values = input("Approximate gate voltages in mV (comma or space separated): ")
            centers = [float(v) for v in values.replace(",", " ").split()]
        if len(centers) != count:
            raise ValueError(f"Expected {count} centers, received {len(centers)}.")

    centers = np.sort(np.atleast_1d(np.asarray(centers, dtype=float)))
    if (centers.ndim != 1 or not len(centers) or not np.isfinite(centers).all()
            or np.any(np.diff(centers) == 0)):
        raise ValueError("Supply distinct finite center voltages.")
    if np.any((centers <= ref_gate.min()) | (centers >= ref_gate.max())):
        raise ValueError("Choose a reference scan that covers all selected centers.")
    return centers


def _fit_traces(scans, traces, centers, half_window):
    ids = np.arange(1, len(centers) + 1)
    tables = []
    for num, (gate, trace) in traces.items():
        covered = (centers > gate.min()) & (centers < gate.max())
        if covered.any():
            fits = fit_charge_transitions(gate, trace, centers=centers[covered],
                                          half_window=half_window, plot=False)
            tables.append(fits.assign(dat=num, temperature=scans[num],
                                      transition=ids[covered]))
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def prepare_transition_scans(scans, data_path, loader, *, dataset="SET5_2d",
                             reference_dat=None, centers=None, half_window=200):
    """Return (centers, fit table, traces) for plotting independently.

    traces maps each dat to (gate in mV, mean current in nA).
    reference_dat chooses the center-selection trace. If omitted, use the
    widest sweep, breaking ties by lowest temperature.
    """
    traces = _load_traces(scans, data_path, loader, dataset)
    centers = _select_centers(scans, traces, reference_dat, centers)
    return centers, _fit_traces(scans, traces, centers, half_window), traces


_COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
           "tab:brown", "tab:pink", "tab:cyan", "tab:olive")


def _color(j):
    return _COLORS[(j - 1) % len(_COLORS)]


def _fit_curve(fit):
    gate = np.linspace(fit.lo, fit.hi, 250)
    u = gate - fit.x0
    current = (fit.A + fit.s2*u) * np.tanh(u/(2*fit.theta)) + fit.L*u + fit.C
    return gate, current


def _fit_rows(results):
    # Also accept the indexed table returned by plot_scan_fits.
    if "dat" not in results.columns:
        return results.reset_index()
    return results


def plot_transition_overview(scans, results, traces):
    """Return a figure showing traces, local fits and theta versus temperature."""
    results = _fit_rows(results)
    good = results.loc[results.status.eq("ok") & results.dat.isin(scans)]
    fig, (raw, width) = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    for num, temp in scans.items():
        gate, trace = traces[num]
        line, = raw.plot(gate, trace, ".", ms=1.5, alpha=0.15, zorder = 1) #label=f"dat{num} · {temp:g} mK")
        color = line.get_color()
        for fit in good.loc[good.dat == num].itertuples():
            raw.plot(*_fit_curve(fit), color=line.get_color(), lw=1 , alpha = 1, zorder = 3)

        raw.plot([], [],color=color,lw=2,label=f"dat{num} · {temp:g} mK")
    
    raw.set(xlabel="Gate voltage (mV)", ylabel="SET current (nA)")
    raw.legend(fontsize=8, ncols=min(4, len(scans)))

    for j, group in results.loc[results.dat.isin(scans)].groupby("transition"):
        center = group.candidate.iloc[0]
        raw.axvline(center, color=_color(j), lw=0.8, alpha=0.45)
        raw.text(center, 1.01, f"T{j}", color=_color(j), ha="center",
                 transform=raw.get_xaxis_transform(), fontsize=8)
        accepted = group.loc[group.status.eq("ok")]
        if not accepted.empty:
            ordered = accepted.set_index("dat").reindex(list(scans))
            width.errorbar(list(scans.values()), ordered.theta, yerr=ordered.theta_err,
                           fmt="o-", capsize=3, color=_color(j), label=f"T{j}")
    width.set(xlabel="Temperature (mK)", ylabel=r"Fitted width $\theta$ (mV)")
    width.set_xticks(sorted(set(scans.values())))
    if not good.empty:
        width.legend(ncols=4, fontsize=8)
    return fig


def _positions(scans, results):
    if not scans:
        raise ValueError("Supply at least one scan.")
    results = _fit_rows(results)
    ids = range(1, int(results.transition.max()) + 1)
    good = results.loc[results.status.eq("ok") & results.dat.isin(scans)]
    return good.pivot(index="dat", columns="transition", values="x0").reindex(
        index=list(scans), columns=ids)


def _spacings(scans, results):
    positions = _positions(scans, results)
    # Column j is the distance from Tj to T(j+1).
    return (positions.shift(-1, axis=1) - positions).iloc[:, :-1]


def _plot_scan_rows(scans, table, xlabel, ax, *, pairs=False, change=False):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 8), layout="constrained")
    if change:
        baseline = table.index[0]
        table = table - table.loc[baseline]
        xlabel += f" from dat{baseline}"
        ax.axvline(0, color="0.5", ls="--", lw=1, zorder=0)
    y = np.arange(len(scans))
    for j in table:
        label = f"T{j}–T{j+1}" if pairs else f"T{j}"
        ax.plot(table[j], y, "o-", color=_color(j), label=label)
    ax.set_yticks(y, [f"dat{num} · {temp:g} mK" for num, temp in scans.items()])
    ax.set_ylim(len(y)-0.5, -0.5)
    ax.set_xlabel(f"{xlabel} (mV)")
    ax.grid(axis="y", alpha=0.25)
    if len(table.columns):
        ax.legend(ncols=2, fontsize=8)
    return ax


# def plot_centers(scans, results, ax=None):
#     """Plot fitted gate centers for each scan in input order."""
#     return _plot_scan_rows(scans, _positions(scans, results), "Fitted center", ax)

def _plot_broken_centers(scans, positions, ax=None, *, x_padding):
    """Plot absolute centers with equal voltage padding and a common mV scale."""
    from matplotlib.ticker import FormatStrFormatter

    if not np.isfinite(x_padding) or x_padding <= 0:
        raise ValueError("x_padding must be a positive number in mV.")

    # Collect each transition's observed voltage range in the selected scans.
    ranges = []
    for transition, values in positions.items():
        values = values.dropna()
        if not values.empty:
            ranges.append((
                values.min() - x_padding,
                values.max() + x_padding,
                transition,
            ))

    # Merge touching or overlapping windows.
    windows = []
    for lo, hi, transition in sorted(ranges):
        if windows and lo <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], hi)
            windows[-1][2].append(transition)
        else:
            windows.append([lo, hi, [transition]])

    # With zero or one window, the ordinary plotting helper is sufficient.
    if len(windows) <= 1:
        ax = _plot_scan_rows(scans, positions, "Fitted center", ax)
        if windows:
            lo, hi, _ = windows[0]
            ax.set_xlim(lo, hi)
        return ax

    if ax is None:
        _, ax = plt.subplots(
            figsize=(max(5, 1.25 * len(windows)), 8),
            layout="constrained",
        )

    # The outer axis carries the common scan labels and voltage label.
    y = np.arange(len(scans))
    labels = [f"dat{num} · {temp:g} mK" for num, temp in scans.items()]
    ax.set_yticks(y, labels)
    ax.set_ylim(len(scans) - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_xlabel("Fitted center (mV)", labelpad=38)
    ax.spines[:].set_visible(False)

    # Allocate horizontal space in proportion to each window's voltage span.
    n_gaps = len(windows) - 1
    gap_width = min(0.024, 0.15 / n_gaps)
    available_width = 1 - n_gaps * gap_width
    total_span = sum(hi - lo for lo, hi, _ in windows)

    left = 0
    for i, (lo, hi, transitions) in enumerate(windows):
        span = hi - lo
        width = available_width * span / total_span
        panel = ax.inset_axes([left, 0, width, 1], sharey=ax)

        for transition in transitions:
            panel.plot(positions[transition], y, "o-", color=_color(transition))

        panel.set_title(", ".join(f"T{j}" for j in transitions), fontsize=8)
        panel.set_xlim(lo, hi)
        panel.set_xticks([lo + 0.25 * span, lo + 0.75 * span])
        panel.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        panel.tick_params(axis="x", labelrotation=90, labelsize=8)
        panel.tick_params(axis="y", left=False, labelleft=False)
        panel.grid(axis="y", alpha=0.25)

        # Mark cuts on the interior edges of the windows.
        cut_edges = []
        if i > 0:
            cut_edges.append(("left", 0))
        if i < len(windows) - 1:
            cut_edges.append(("right", 1))

        for edge, side in cut_edges:
            panel.spines[edge].set_visible(False)
            panel.plot(
                [side, side], [0, 1],
                transform=panel.transAxes,
                marker=[(-1, -1.4), (1, 1.4)],
                markersize=5, linestyle="none",
                color="black", clip_on=False,
            )

        left += width + gap_width

    return ax

def plot_centers(scans, results, ax=None, *, x_padding=None):
    positions = _positions(scans, results)

    if x_padding is None:
        return _plot_scan_rows(scans, positions, "Fitted center", ax)

    return _plot_broken_centers(scans, positions, ax=ax, x_padding=x_padding)
    

def plot_spacings(scans, results, ax=None):
    """Plot gate spacings between adjacent transition IDs."""
    return _plot_scan_rows(scans, _spacings(scans, results),
                           "Adjacent-center spacing", ax, pairs=True)


def plot_center_changes(scans, results, ax=None):
    """Plot each center relative to its value in the first supplied scan."""
    return _plot_scan_rows(scans, _positions(scans, results),
                           "Center change", ax, change=True)


def plot_spacing_changes(scans, results, ax=None):
    """Plot each spacing relative to its value in the first supplied scan."""
    return _plot_scan_rows(scans, _spacings(scans, results),
                           "Spacing change", ax, pairs=True, change=True)


# def analyze_transition_scans(scans, data_path, loader, *, dataset="SET5_2d",
#                              reference_dat=None, centers=None, half_window=200,
#                              spacing_figsize=(9, 16)):
#     """Fit once, show both figures, and return centers, results and the figures."""
#     centers, results, traces = prepare_transition_scans(
#         scans, data_path, loader, dataset=dataset, reference_dat=reference_dat,
#         centers=centers, half_window=half_window)
#     overview = plot_transition_overview(scans, results, traces)
#     fig, axes = plt.subplots(2, 2, sharey=True, figsize=spacing_figsize, layout="constrained")
#     plot_centers(scans, results, ax=axes[0, 0])
#     plot_spacings(scans, results, ax=axes[0, 1])
#     plot_center_changes(scans, results, ax=axes[1, 0])
#     plot_spacing_changes(scans, results, ax=axes[1, 1])
#     plt.show()
#     return centers, results, (overview, fig)

def analyze_transition_scans(scans, data_path, loader, *, dataset="SET5_2d",
                            reference_dat=None, centers=None, half_window=200,
                            spacing_figsize=(9, 16), x_padding=None):
    """Fit the scans once and generate the overview and four-panel figures."""
    centers, results, traces = prepare_transition_scans(
        scans, data_path, loader,
        dataset=dataset,
        reference_dat=reference_dat,
        centers=centers,
        half_window=half_window,
    )

    overview = plot_transition_overview(scans, results, traces)
    fig, axes = plt.subplots(2, 2, sharey=True,figsize=spacing_figsize,layout="constrained")
    plot_centers(scans, results, ax=axes[0, 0], x_padding=x_padding)
    plot_spacings(scans, results, ax=axes[0, 1])
    plot_center_changes(scans, results, ax=axes[1, 0])
    plot_spacing_changes(scans, results, ax=axes[1, 1])

    plt.show()
    return centers, results, (overview, fig)


def plot_scan_fits(scans, centers, data_path, loader, *, half_window=500,
                   dataset="SET5_2d", save_path=None):
    """Show one measured trace with fits per row and return the indexed fit table."""
    traces = _load_traces(scans, data_path, loader, dataset)
    centers = np.sort(np.atleast_1d(np.asarray(centers, dtype=float)))
    if (centers.ndim != 1 or not centers.size or not np.isfinite(centers).all()
            or np.any(np.diff(centers) == 0)):
        raise ValueError("Supply distinct finite center voltages.")
    results = _fit_traces(scans, traces, centers, half_window)
    fig, axes = plt.subplots(len(scans), 1, sharex=True, squeeze=False,
                             figsize=(11, 2.6*len(scans)), layout="constrained")
    for ax, (num, temp) in zip(axes[:, 0], scans.items()):
        ax.plot(*traces[num], ".", color="0.5", ms=2.5, label="Measured")
        ax.set(title=f"dat{num} · {temp:g} mK", ylabel="SET current (nA)")
        if not results.empty:
            for fit in results.loc[results.dat == num].itertuples():
                if np.isfinite(fit.theta):
                    ax.plot(*_fit_curve(fit), color=_color(fit.transition),
                            ls="-" if fit.status == "ok" else "--", lw=2,
                            label=f"T{fit.transition}")
        ax.legend(ncols=4, fontsize=8)
    axes[-1, 0].set_xlabel("Gate voltage (mV)")
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return results if results.empty else results.set_index(["dat", "transition"])
