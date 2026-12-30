import h5py
import numpy as np
import matplotlib.pyplot as plt
from h5_tools import h5_to_array

# def h5_to_array(filename, dataset_key):
    
#     with h5py.File(filename, 'r') as f:
#         data = f[dataset_key][()]
#         x = f['sweepgates_x'][()]
#         y = f['sweepgates_y'][()]

#     return data, x, y



def plot_h5_2d(
    filename,
    dataset_key,
    gradient_axis=None,
    ax=None,
    title=None,
    xlim=None,
    ylim=None,
    xlabel='X',
    ylabel='Y',
    clabel='Value',
    grid_x=None,
    grid_y=None,
    yvals= None,
    xvals = None,
    scale = None,
    normx = False,
    gradient_magnitude=False,
    show_colorbar=True,
    
    **imshow_kwargs
):
    """
    Plot a 2D dataset from an HDF5 file on a specified Matplotlib Axes,
    with optional cropping, axis labels, and colorbar label.

    Parameters
    ----------
    filename : str
        Path to the .h5 file.
    dataset_key : str
        Key for the 2D dataset (e.g., 'SET4_2d').
    gradient_axis : int or None
        If not None, compute gradient along this axis before plotting.
    ax : matplotlib.axes.Axes or None
        If given, draw on this axis. If None, create a new figure.
    title : str, optional
        Title for the plot.
    xlim : tuple of float, optional
        (x_min, x_max) range to crop in x-direction.
    ylim : tuple of float, optional
        (y_min, y_max) range to crop in y-direction.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    clabel : str
        Label for the colorbar.
    imshow_kwargs : dict
        Additional keyword arguments passed to `imshow`.

    scale: pick a value to scale the data by
    normx: normalize the data using the x-axis

    Returns
    -------
    im : matplotlib.image.AxesImage
        The image object created by imshow.
    """

    with h5py.File(filename, 'r') as f:
        data = f[dataset_key][()]
        x = f['sweepgates_x'][()]
        y = f['sweepgates_y'][()]

    #xvals = np.linspace(x[0][1], x[0][2], data.shape[1])

    if xvals is None:
        xvals = np.linspace(x[0][1], x[0][2], data.shape[1])
    else:
        xvals = np.linspace(xvals[0], xvals[1], data.shape[1])
        
    if yvals is None:
        yvals = np.linspace(y[0][1], y[0][2], data.shape[0])
    else:
        yvals = np.linspace(yvals[0], yvals[1], data.shape[0])
    
    if scale is not None:
        data = data * scale
    
    if normx: 
        data = data / xvals

    # Optional cropping
    if xlim is not None:
        x_mask = (xvals >= xlim[0]) & (xvals <= xlim[1])
        data = data[:, x_mask]
        xvals = xvals[x_mask]
    if ylim is not None:
        y_mask = (yvals >= ylim[0]) & (yvals <= ylim[1])
        data = data[y_mask, :]
        yvals = yvals[y_mask]

    extent = [xvals[0], xvals[-1], yvals[0], yvals[-1]]

    if gradient_axis is not None:
        coords = (yvals, xvals)[gradient_axis]
        edge_order = 2 if len(coords) >= 3 else 1
        data = np.gradient(data, coords, axis=gradient_axis, edge_order=edge_order)

        if gradient_magnitude:
            data = np.abs(data)

    if ax is None:
        fig, ax = plt.subplots()

    im = ax.imshow(data, extent=extent, origin='lower', aspect='auto', **imshow_kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    if show_colorbar:
        ax.figure.colorbar(im, ax=ax, label=clabel)

    if grid_x:
        ax.set_xticks(np.arange(xlim[0] if xlim else xvals[0], xlim[1] if xlim else xvals[-1], grid_x))
        
    if grid_y:
        ax.set_yticks(np.arange(ylim[0] if ylim else yvals[0], ylim[1] if ylim else yvals[-1], grid_y))

    if grid_x or grid_y:
        ax.grid(color='w', linestyle='--', linewidth=1)
    return im


def animate_topgate(scans, data_path, yvals, dataset_key="SET5_2d", *,
                    fps=2, sort_by_tg=True, save=None, gradient_axis=None,
                    xlim=None, ylim=None, vmin=None, vmax=None, cmap="viridis",
                    xlabel="Back gate (mV)", ylabel="Y", clabel=None,
                    tg_unit="V", figsize=(9, 6), scale=None, normx=False,
                    gradient_magnitude=False, show_colorbar=True, reflect = False):
    """Return a Matplotlib animation. Optionally save to .mp4 (FFmpeg) or .gif.

    scans maps dat number to numeric top-gate voltage. Pass yvals as
    (first, last) in acquisition order or a uniform linspace. Only the
    endpoints are used, with the row count taken separately from each file.
    For different sweep ranges pass {dat: (first, last), ...} as yvals.
    Set sort_by_tg=False for dictionary order. gradient_axis=0 or 1
    differentiates with respect to physical y or x, respectively.
    scale, normx and gradient_magnitude follow plot_h5_2d.
    """
    from pathlib import Path
    from matplotlib.animation import FuncAnimation
    if not scans or fps <= 0 or gradient_axis not in (None, 0, 1):
        raise ValueError("Provide scans, positive fps and gradient_axis None, 0 or 1.")
    items = list(scans.items())
    if sort_by_tg:
        items.sort(key=lambda item: item[1])
    if reflect:
        items = items + items[-2:0:-1]

    def read(dat):
        path = Path(data_path).expanduser() / f"dat{dat}.h5"
        with h5py.File(path, "r") as f:
            z = f[dataset_key][()]
            gates = f["sweepgates_x"][()]
        z = np.asarray(z, dtype=float)
        if z.ndim != 2 or min(z.shape) < 2:
            raise ValueError(f"{path}: expected a 2D scan, got {z.shape}")
        ys = yvals[dat] if isinstance(yvals, dict) else yvals
        x = np.linspace(float(gates[0][1]), float(gates[0][2]), z.shape[1])
        y = np.linspace(float(ys[0]), float(ys[-1]), z.shape[0])
        dx, dy = x[1]-x[0], y[1]-y[0]
        if not np.isfinite([dx, dy]).all() or dx == 0 or dy == 0:
            raise ValueError(f"{path}: need finite, distinct sweep endpoints")
        if scale is not None:
            z *= scale
        if normx:
            with np.errstate(divide="ignore", invalid="ignore"):
                z = z / x
        if gradient_axis is not None:
            coords = (y, x)[gradient_axis]
            z = np.gradient(z, coords, axis=gradient_axis,
                            edge_order=2 if len(coords) >= 3 else 1)
            if gradient_magnitude:
                z = np.abs(z)
        # imshow expects outer pixel edges. Keep the sample centres aligned.
        return z, (x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2)

    # One pass for common limits without stacking differently sized arrays.
    xs, ys = [], []
    lo, hi = np.inf, -np.inf
    for dat, _ in items:
        z, extent = read(dat)
        xs.extend(extent[:2])
        ys.extend(extent[2:])
        finite = z[np.isfinite(z)]
        if finite.size:
            lo, hi = min(lo, finite.min()), max(hi, finite.max())
        del finite, z
    if lo > hi:
        raise ValueError("No finite data in these scans.")
    z, extent = read(items[0][0])
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(z, extent=extent, origin="lower", aspect="auto",
                   interpolation="nearest", cmap=cmap,
                   vmin=lo if vmin is None else vmin,
                   vmax=hi if vmax is None else vmax)
    ax.set(xlabel=xlabel, ylabel=ylabel,
           xlim=(min(xs), max(xs)) if xlim is None else xlim,
           ylim=(min(ys), max(ys)) if ylim is None else ylim)
    ax.set_autoscale_on(False)
    if clabel is None:
        clabel = dataset_key
        if gradient_axis is not None:
            clabel = f"d({dataset_key})/d{'yx'[gradient_axis]}"
    if show_colorbar:
        fig.colorbar(im, ax=ax, pad=0.02,label=clabel)
    title = ax.set_title("Top gate")
    fig.tight_layout()

    def update(i):
        dat, tg = items[i]
        data, bounds = read(dat)
        im.set_data(data)
        im.set_extent(bounds)
        title.set_text(f"Top gate = {tg:g} {tg_unit}     |     dat{dat}")
        return im, title

    ani = FuncAnimation(fig, update, frames=len(items), interval=1000/fps,
                        blit=False, cache_frame_data=False)
    plt.close(fig)  # Suppress the duplicate static figure in Jupyter.
    if save is not None:
        writer = "pillow" if Path(save).suffix.lower() == ".gif" else "ffmpeg"
        ani.save(str(save), writer=writer, fps=fps, dpi=120)
    return ani


def actual_bg(bg_coarse, bg_fine):
    return bg_coarse/1.92 + bg_fine/200