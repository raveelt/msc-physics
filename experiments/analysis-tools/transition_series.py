"""Notebook analysis for repeated gate sweeps measured at several temperatures."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from charge_transitions import fit_charge_transitions

def analyze_transition_scans2(scans, data_path, loader, *, dataset="SET5_2d",
                             reference_dat=None, centers=None, half_window=200,
                             spacing_figsize=(9, 16)):
    """Fit and plot the same transitions across any number of scans.

    scans maps dat number to temperature in mK. loader is pt.h5_to_array.
    Assumes linear gate sweeps in mV, current in nA and repeated sweeps along
    axis 0 of 2D data. Also accepts a single 1D trace. The center-selection scan defaults
    to the widest sweep (lowest temperature breaks ties). Number transitions
    by increasing gate voltage. Center and spacing changes use the first entry
    in scans as their baseline. With centers=None use a desktop Matplotlib
    backend to click, or type voltages in an inline notebook.
    Returns (sorted center guesses, fit table, (overview, spacing figure)).
    """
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
    ids = np.arange(1, len(centers) + 1)
    tables = []
    for num, (gate, trace) in traces.items():
        covered = (centers > gate.min()) & (centers < gate.max())
        if covered.any():
            fits = fit_charge_transitions(gate, trace, centers=centers[covered],
                                          half_window=half_window, plot=False)
            tables.append(fits.assign(dat=num, temperature=scans[num],
                                      transition=ids[covered]))
    results = pd.concat(tables, ignore_index=True)
    good = results.loc[results.status == "ok"]

    overview, (raw, width) = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    for num, (gate, trace) in traces.items():
        line, = raw.plot(gate, trace, ".", ms=2, alpha=0.6,
                         label=f"dat{num} · {scans[num]:g} mK")
        for f in good.loc[good.dat == num].itertuples():
            v = np.linspace(f.lo, f.hi, 150)
            u = v - f.x0
            current = (f.A + f.s2*u)*np.tanh(u/(2*f.theta)) + f.L*u + f.C
            raw.plot(v, current, color=line.get_color(), lw=1.4)
    raw.set(xlabel="Gate voltage (mV)", ylabel="SET current (nA)")
    raw.legend(fontsize=8, ncols=min(4, len(scans)))
    width.set(xlabel="Temperature (mK)", ylabel=r"Fitted width $\theta$ (mV)")
    width.set_xticks(sorted(set(scans.values())))

    order = sorted(scans)
    positions = (good.pivot(index="dat", columns="transition", values="x0")
                 .reindex(index=order, columns=ids))
    gaps = positions.diff(axis=1)
    input_order = list(scans)
    baseline_dat = input_order[0]
    shifts = positions.loc[input_order] - positions.loc[baseline_dat]
    gap_changes = gaps.loc[input_order] - gaps.loc[baseline_dat]
    fig, axes = plt.subplots(2, 2, sharey="row", figsize=spacing_figsize,
                             layout="constrained")
    (pos_ax, gap_ax), (shift_ax, change_ax) = axes
    y = np.arange(len(order))
    palette = (plt.cm.tab10.colors if len(ids) <= 10
               else plt.cm.turbo(np.linspace(0.03, 0.97, len(ids))))
    for j, center in zip(ids, centers):
        color = palette[j-1]
        label = f"T{j}"
        raw.axvline(center, color=color, lw=0.8, alpha=0.45)
        raw.text(center, 1.01, label, color=color, ha="center",
                 transform=raw.get_xaxis_transform(), fontsize=8)
        group = good.loc[good.transition == j]
        if not group.empty:
            width.errorbar(group.temperature, group.theta, yerr=group.theta_err,
                           fmt="o", color=color, capsize=3)
            means = group.groupby("temperature").theta.mean()
            width.plot(means.index, means, color=color, label=label)
        pos_ax.plot(positions[j], y, "o-", color=color, label=label)
        shift_ax.plot(shifts[j], y, "o-", color=color)
        if j < len(ids):
            gap_ax.plot(gaps[j+1], y, "o-", color=color, label=f"T{j}–T{j+1}")
            change_ax.plot(gap_changes[j+1], y, "o-", color=color)

    if not good.empty:
        width.legend(ncols=min(5, len(ids)), fontsize=8)
    pos_ax.legend(ncols=2, fontsize=8)
    if len(ids) > 1:
        gap_ax.legend(ncols=2, fontsize=8)
    pos_ax.set_xlabel("Fitted center (mV)")
    gap_ax.set_xlabel("Adjacent-center spacing (mV)")
    shift_ax.set_xlabel(f"Center change from dat{baseline_dat} (mV)")
    change_ax.set_xlabel(f"Spacing change from dat{baseline_dat} (mV)")
    pos_ax.set_yticks(y, [f"dat{n} · {scans[n]:g} mK" for n in order])
    pos_ax.invert_yaxis()
    shift_ax.set_yticks(y, [f"dat{n} · {scans[n]:g} mK" for n in input_order])
    shift_ax.invert_yaxis()
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    for ax in (shift_ax, change_ax):
        ax.axvline(0, color="0.5", ls="--", lw=1, zorder=0)

    plt.show()
    return centers, results, (overview, fig)

def analyze_transition_scans(scans, data_path, loader, *, dataset="SET5_2d",
                             reference_dat=None, centers=None, half_window=200,
                             spacing_figsize=(9, 16)):
    """Fit and plot the same transitions across any number of scans.

    scans maps dat number to temperature in mK. loader is pt.h5_to_array.
    Assumes linear gate sweeps in mV, current in nA and repeated sweeps along
    axis 0 of 2D data. Also accepts a single 1D trace. The center-selection scan defaults
    to the widest sweep (lowest temperature breaks ties). Number transitions
    by increasing gate voltage. Center and spacing changes use the first entry
    in scans as their baseline. With centers=None use a desktop Matplotlib
    backend to click, or type voltages in an inline notebook.
    Returns (sorted center guesses, fit table, (overview, spacing figure)).
    """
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
    ids = np.arange(1, len(centers) + 1)
    tables = []
    for num, (gate, trace) in traces.items():
        covered = (centers > gate.min()) & (centers < gate.max())
        if covered.any():
            fits = fit_charge_transitions(gate, trace, centers=centers[covered],
                                          half_window=half_window, plot=False)
            tables.append(fits.assign(dat=num, temperature=scans[num],
                                      transition=ids[covered]))
    results = pd.concat(tables, ignore_index=True)
    good = results.loc[results.status == "ok"]

    overview, (raw, width) = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    for num, (gate, trace) in traces.items():
        line, = raw.plot(gate, trace, ".", ms=2, alpha=0.6,
                         label=f"dat{num} · {scans[num]:g} mK")
        for f in good.loc[good.dat == num].itertuples():
            v = np.linspace(f.lo, f.hi, 150)
            u = v - f.x0
            current = (f.A + f.s2*u)*np.tanh(u/(2*f.theta)) + f.L*u + f.C
            raw.plot(v, current, color=line.get_color(), lw=1.4)
    raw.set(xlabel="Gate voltage (mV)", ylabel="SET current (nA)")
    raw.legend(fontsize=8, ncols=min(4, len(scans)))
    width.set(xlabel="Temperature (mK)", ylabel=r"Fitted width $\theta$ (mV)")
    width.set_xticks(sorted(set(scans.values())))

    order = sorted(scans)
    positions = (good.pivot(index="dat", columns="transition", values="x0")
                 .reindex(index=order, columns=ids))
    gaps = positions.diff(axis=1)
    baseline_dat = next(iter(scans))
    shifts = positions - positions.loc[baseline_dat]
    gap_changes = gaps - gaps.loc[baseline_dat]
    fig, axes = plt.subplots(2, 2, sharey=True, figsize=spacing_figsize,
                             layout="constrained")
    (pos_ax, gap_ax), (shift_ax, change_ax) = axes
    y = np.arange(len(order))
    palette = (plt.cm.tab10.colors if len(ids) <= 10
               else plt.cm.turbo(np.linspace(0.03, 0.97, len(ids))))
    for j, center in zip(ids, centers):
        color = palette[j-1]
        label = f"T{j}"
        raw.axvline(center, color=color, lw=0.8, alpha=0.45)
        raw.text(center, 1.01, label, color=color, ha="center",
                 transform=raw.get_xaxis_transform(), fontsize=8)
        group = good.loc[good.transition == j]
        if not group.empty:
            width.errorbar(group.temperature, group.theta, yerr=group.theta_err,
                           fmt="o", color=color, capsize=3)
            means = group.groupby("temperature").theta.mean()
            width.plot(means.index, means, color=color, label=label)
        pos_ax.plot(positions[j], y, "o-", color=color, label=label)
        shift_ax.plot(shifts[j], y, "o-", color=color)
        if j < len(ids):
            gap_ax.plot(gaps[j+1], y, "o-", color=color, label=f"T{j}–T{j+1}")
            change_ax.plot(gap_changes[j+1], y, "o-", color=color)

    if not good.empty:
        width.legend(ncols=min(5, len(ids)), fontsize=8)
    pos_ax.legend(ncols=2, fontsize=8)
    if len(ids) > 1:
        gap_ax.legend(ncols=2, fontsize=8)
    pos_ax.set_xlabel("Fitted center (mV)")
    gap_ax.set_xlabel("Adjacent-center spacing (mV)")
    shift_ax.set_xlabel(f"Center change from dat{baseline_dat} (mV)")
    change_ax.set_xlabel(f"Spacing change from dat{baseline_dat} (mV)")
    pos_ax.set_yticks(y, [f"dat{n} · {scans[n]:g} mK" for n in order])
    pos_ax.invert_yaxis()
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    for ax in (shift_ax, change_ax):
        ax.axvline(0, color="0.5", ls="--", lw=1, zorder=0)

    plt.show()
    return centers, results, (overview, fig)


def plot_scan_fits(scans, centers, data_path, loader, *, half_window=500, dataset="SET5_2d",save_path=None):
    """Plot one trace per scan and return all fit parameters indexed by dat and transition."""

    fit_colors = ["tab:blue", "tab:orange", "tab:green", "tab:red",
              "tab:purple", "tab:brown", "tab:pink", "tab:cyan", "tab:olive"]
    
    if not scans:
        raise ValueError("Supply at least one scan.")

    centers = np.atleast_1d(np.asarray(centers, dtype=float))
    if centers.ndim != 1 or centers.size == 0 or not np.isfinite(centers).all():
        raise ValueError("Supply a list of finite center voltages.")
    centers = np.sort(centers)
    if np.any(np.diff(centers) == 0):
        raise ValueError("Each transition needs a distinct center voltage.")

    transition_ids = np.arange(1, len(centers) + 1)
    fit_tables = []

    fig, axes = plt.subplots(
        len(scans), 1,
        sharex=True,
        squeeze=False,
        figsize=(11, 2.6 * len(scans)),
        layout="constrained",
    )

    for ax, (num, temp) in zip(axes[:, 0], scans.items()):
        filename = Path(data_path) / f"dat{num}.h5"
        d, x, _ = loader(str(filename), dataset)

        d = np.asarray(d)
        if d.ndim == 2:
            trace = d.mean(axis=0)
        elif d.ndim == 1:
            trace = d
        else:
            raise ValueError(f"Expected a 1D or 2D dataset in dat{num}.")

        gate = np.linspace(float(x[0][1]), float(x[0][2]), trace.size)
        valid = np.isfinite(gate) & np.isfinite(trace)
        gate, trace = gate[valid], trace[valid]

        ax.plot(gate, trace, ".", color="0.5", ms=2.5, label="Measured")
        ax.set(title=f"dat{num} · {temp:g} mK", ylabel="SET current (nA)")

        if gate.size < 8:
            ax.text(0.02, 0.95, "Too few samples to fit",
                    transform=ax.transAxes, va="top")
            continue

        # Use the same transition numbering even for partial-range scans.
        covered = (centers > gate.min()) & (centers < gate.max())
        if not covered.any():
            continue

        fits = fit_charge_transitions(
            gate, trace,
            centers=centers[covered],
            half_window=half_window,
            plot=False,
        )
        fits = fits.assign(
            dat=num,
            temperature=temp,
            transition=transition_ids[covered],
        )
        fit_tables.append(fits)

        for fit in fits.itertuples(index=False):
            if not np.isfinite(fit.theta):
                continue

            gate_fit = np.linspace(fit.lo, fit.hi, 250)
            u = gate_fit - fit.x0
            current_fit = (
                (fit.A + fit.s2 * u) * np.tanh(u / (2 * fit.theta))
                + fit.L * u + fit.C
            )

            ax.plot(
                gate_fit, current_fit,
                color=fit_colors[(fit.transition - 1) % len(fit_colors)],
                linestyle="-" if fit.status == "ok" else "--",
                linewidth=2,
                label=f"T{fit.transition}",
            )

        ax.legend(loc="best", ncols=4, fontsize=8)

    axes[-1, 0].set_xlabel("Gate voltage (mV)")
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    
    plt.show()

    if not fit_tables:
        return pd.DataFrame()

    return pd.concat(fit_tables, ignore_index=True).set_index(["dat", "transition"])