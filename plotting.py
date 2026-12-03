# -*- coding: utf-8 -*-
r"""
    plotting.py
    Adriano Poci
    University of Oxford
    2025

    Platforms
    ---------
    Unix, Windows

    Synopsis
    --------
    Diagnostic and summary plotting for CubeFit results: spectra, white-light
    images, residual maps, and convergence history.

    Authors
    -------
    Adriano Poci <adriano.poci@physics.ox.ac.uk>

History
-------
v1.0:   Spectrum/white-light/residual plotting. 2025
v1.1:   Integrated convergence and comparison plots. 2025
v1.2:   Added `plot_diagnostic_jsonl_dashboard` for streaming solver diagnostics.
            4 August 2026
v1.3:   Reworked `plot_diagnostic_jsonl_dashboard` for the constrained
            solver's fixed orbit-shape and fitted global-amplitude formulation. 6
            August 2026
v1.4:   Added explicit `color` and `linestyle` keyword arguments to
            `_plot_finite` calls in `plot_diagnostic_jsonl_dashboard` to manually
            differentiate through `twinx` calls. 9 August 2026
v1.5:   Re-worked most panels to reflect updated diagnostics around KKT
            convergence, active-set size, and promotion eligibility in
            `plot_diagnostic_jsonl_dashboard`. 26 August 2026
v1.6:   Expanded and improved `plot_diagnostic_jsonl_dashboard` for richer
            diagnostics. 14 September 2026
v1.7:   Made `plot_diagnostic_jsonl_dashboard` able to accept multiple file
            paths and automatically merge run diagnostics, to support 
            `resume` runs. 23 September 2026
v1.8:   Updated `plot_diagnostic_jsonl_dashboard` to latest diagnostic outputs.
            29 September 2026
v1.9:   Reworked `plot_diagnostic_jsonl_dashboard` for joint-support
            exploration, replacing obsolete promotion and stall diagnostics. 30
            September 2026
v2.0:   Updated `plot_diagnostic_jsonl_dashboard` to reflect the new definition
            of orbital weights. 3 October 2026
v2.1:   Rebuilt `plot_diagnostic_jsonl_dashboard` for the exact constrained
            KKT active-set solver, replacing obsolete exploration and coverage
            diagnostics with KKT, promotion, gradient, support, constraint,
            and runtime health diagnostics. 25 October 2026
v2.2:   Moved `plot_chemodynamical_atlas` here;
        Show SFH densities instead of discrete bins in
            `plot_chemodynamical_atlas`;
        Added `plot_population_radial_profiles` to produce intrinsic weighted
            radial profiles of the SFH. 3 November 2026
v2.3:   Added direct `/X_global` physical population projections and pure-KKT
            versus minimum-L2 population comparison diagnostics. 17 November 2026
v2.4:   Reworked `plot_chemodynamical_atlas` to use SSP-index population
            coordinates, removing visual biases from irregular age sampling;
        Added mass-preserving Gaussian SFH interpolation without population
            clipping, including continuous floor rendering;
        Improved atlas layout with left-hand population colourbar, adaptive
            orbital-family sizing and labels, reduced box-orbit circularity
            extent, and sparse per-row metallicity scales;
        Added `plot_aperture_diagnostics` for independent spectral-fit,
            age-metallicity, age-alpha, metallicity-alpha, and dynamical-
            component diagnostics for one or more requested apertures.
            23 November 2026
"""

from __future__ import annotations

import json
import pathlib as plp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
from matplotlib import colormaps, gridspec
from matplotlib.collections import LineCollection
from matplotlib import colors as mcolors
import matplotlib.ticker as mticker

from CubeFit.logger import get_logger
from dynamics.IFU.Constants import UnitStr
from dynamics.IFU.Functions import Plot

UTS = UnitStr()
POT = Plot()
logger = get_logger()

# ------------------------------------------------------------------------------

def plot_aperture_fit(y_obs: np.ndarray, y_model: np.ndarray,
    obs_pix: np.ndarray, aperture_index: int | str = 0,
    mask: np.ndarray | None = None, show_residual: bool = True,
    wavelength_str: str | None = None) -> None:
    """
    Plot observed and model spectra (with optional mask), handling both single
    and stacked (multiple) spectra.

    Notes
    -----
    - If inputs are stacked (len(y_obs) is a multiple of len(obs_pix)),
      spectra are drawn as separate curves with NaN breaks (no cross-aperture
      line joins).
    - `mask` should match the shape of the stacked data (i.e., tiled).
    - Residuals are shown on a separate panel if requested.

    Parameters
    ----------
    y_obs : ndarray
        Observed flux, shape (nLSpec,) or (N_stack * nLSpec,).
    y_model : ndarray
        Model flux, same shape as y_obs.
    obs_pix : ndarray
        Wavelength array, shape (nLSpec,).
    aperture_index : int | str
        Title label (e.g., aperture index or "stacked").
    mask : ndarray or None
        Boolean mask for good pixels. If stacking, tile to (N_stack * nLSpec,).
    show_residual : bool
        Whether to include residuals panel.
    wavelength_str : str or None
        X-axis label. Defaults to "Wavelength [$\\AA$]".
    """
    if wavelength_str is None:
        wavelength_str = r"Wavelength [$\AA$]"

    n_spec = obs_pix.size
    n_total = y_obs.size
    is_stacked = (n_total % n_spec == 0) and (n_total > n_spec)

    print(is_stacked, n_total, n_spec)

    if show_residual:
        fig, (ax0, ax1) = plt.subplots(
            2, 1, figsize=(10, 6), sharex=True,
            gridspec_kw={"height_ratios": [2, 1]},
        )
    else:
        fig, ax0 = plt.subplots(figsize=(10, 4))

    if is_stacked:
        N_stack = n_total // n_spec
        y_obs_2d   = y_obs.reshape(N_stack, n_spec)
        y_model_2d = y_model.reshape(N_stack, n_spec)

        if mask is not None and mask.size == n_total:
            mask_2d = mask.reshape(N_stack, n_spec)
        else:
            mask_2d = None

        # Build segments for LineCollection: one segment per spectrum
        # Observed
        obs_segs = []
        mod_segs = []
        for i in range(N_stack):
            if mask_2d is not None:
                mg = mask_2d[i]
                x_i = obs_pix[mg]
                yo  = y_obs_2d[i, mg]
                ym  = y_model_2d[i, mg]
            else:
                x_i = obs_pix
                yo  = y_obs_2d[i]
                ym  = y_model_2d[i]
            if x_i.size >= 2:  # need at least two points to draw a line
                obs_segs.append(np.column_stack([x_i, yo]))
                mod_segs.append(np.column_stack([x_i, ym]))

        # Draw without cross-spectrum joins
        if obs_segs:
            lc_obs = LineCollection(obs_segs, linewidths=1.2, alpha=0.7, label="Observed")
            ax0.add_collection(lc_obs)
        if mod_segs:
            lc_mod = LineCollection(mod_segs, linewidths=1.2, alpha=0.7, label="Model")
            ax0.add_collection(lc_mod)

        # Axis limits
        x_min, x_max = obs_pix[0], obs_pix[-1]
        x_pad = 0.01 * (x_max - x_min)
        ax0.set_xlim(x_min - x_pad, x_max + x_pad)

        # y-limits from the data we plotted
        def _stack_minmax(segs):
            if not segs: return (0.0, 1.0)
            y_all = np.concatenate([s[:, 1] for s in segs])
            return float(np.nanmin(y_all)), float(np.nanmax(y_all))

        y_min_obs, y_max_obs = _stack_minmax(obs_segs)
        y_min_mod, y_max_mod = _stack_minmax(mod_segs)
        y_min = min(y_min_obs, y_min_mod)
        y_max = max(y_max_obs, y_max_mod)
        yr = y_max - y_min
        y_pad = 0.05 * yr if yr > 0 else 0.05 * abs(y_min if y_min else 1.0)
        ax0.set_ylim(y_min - y_pad, y_max + y_pad)

        # Residual panel: plot each stacked residual as gray line segments too
        if show_residual:
            resid_segs = []
            for i in range(N_stack):
                if mask_2d is not None:
                    mg = mask_2d[i]
                    x_i = obs_pix[mg]
                    r_i = (y_obs_2d[i, mg] - y_model_2d[i, mg])
                else:
                    x_i = obs_pix
                    r_i = (y_obs_2d[i] - y_model_2d[i])
                if x_i.size >= 2:
                    resid_segs.append(np.column_stack([x_i, r_i]))
            if resid_segs:
                lc_res = LineCollection(resid_segs, linewidths=1.0, alpha=0.6, color="gray")
                ax1.add_collection(lc_res)
                ax1.set_xlim(x_min - x_pad, x_max + x_pad)
                r_all = np.concatenate([s[:, 1] for s in resid_segs]) if resid_segs else np.array([0.0])
                rmin, rmax = float(np.nanmin(r_all)), float(np.nanmax(r_all))
                rr = rmax - rmin
                rpad = 0.05 * rr if rr > 0 else 0.05 * abs(rmin if rmin else 1.0)
                ax1.set_ylim(rmin - rpad, rmax + rpad)
                ax1.set_ylabel("Residual")
                ax1.set_xlabel(wavelength_str)

    else:
        if mask is not None:
            mask = mask.astype(bool, copy=False)
            x_good      = obs_pix[mask]
            y_obs_good  = y_obs[mask]
            y_mod_good  = y_model[mask]
            x_masked    = obs_pix[~mask]
            y_obs_masked = y_obs[~mask]
            y_mod_masked = y_model[~mask]
        else:
            x_good = obs_pix
            y_obs_good = y_obs
            y_mod_good = y_model
            x_masked = y_obs_masked = y_mod_masked = None

        ax0.plot(x_good, y_obs_good, label="Observed", alpha=0.7)
        ax0.plot(x_good, y_mod_good, label="Model", alpha=0.7)

        x_pad = 0.01 * (x_good[-1] - x_good[0])
        y_min = min(np.min(y_obs_good), np.min(y_mod_good))
        y_max = max(np.max(y_obs_good), np.max(y_mod_good))
        y_rng = y_max - y_min
        y_pad = 0.05 * y_rng if y_rng > 0 else 0.05 * abs(y_min if y_min else 1.0)
        ax0.set_xlim(x_good[0] - x_pad, x_good[-1] + x_pad)
        ax0.set_ylim(y_min - y_pad, y_max + y_pad)

        # Masked dots, clipped to y-limits
        if mask is not None and np.any(~mask):
            ylim = ax0.get_ylim()
            in_y_obs = (y_obs_masked > ylim[0]) & (y_obs_masked < ylim[1])
            in_y_mod = (y_mod_masked > ylim[0]) & (y_mod_masked < ylim[1])
            if np.any(in_y_obs):
                ax0.plot(x_masked[in_y_obs], y_obs_masked[in_y_obs],
                         '.', color="gray", alpha=0.3, markersize=6,
                         label="Masked (data)", zorder=1)
            if np.any(in_y_mod):
                ax0.plot(x_masked[in_y_mod], y_mod_masked[in_y_mod],
                         '.', color="orange", alpha=0.2, markersize=6,
                         label="Masked (model)", zorder=1)

        if show_residual:
            resid = y_obs_good - y_mod_good
            r_min, r_max = np.min(resid), np.max(resid)
            r_rng = r_max - r_min
            r_pad = 0.05 * r_rng if r_rng > 0 else 0.05 * abs(r_min if r_min else 1.0)
            ax1.plot(x_good, resid, color="gray")
            ax1.set_xlim(x_good[0] - x_pad, x_good[-1] + x_pad)
            ax1.set_ylim(r_min - r_pad, r_max + r_pad)
            ax1.set_ylabel("Residual")
            ax1.set_xlabel(wavelength_str)
            if mask is not None and np.any(~mask):
                ylim = ax1.get_ylim()
                resid_masked = (y_obs - y_model)[~mask]
                x_masked_resid = obs_pix[~mask]
                in_ylim = (resid_masked > ylim[0]) & (resid_masked < ylim[1])
                if np.any(in_ylim):
                    ax1.plot(x_masked_resid[in_ylim], resid_masked[in_ylim],
                             '.', color="gray", alpha=0.15, markersize=4,
                             zorder=1, clip_on=False)

    ax0.set_title(f"Aperture {aperture_index}")
    ax0.set_ylabel("Flux")
    ax0.legend()

# ------------------------------------------------------------------------------

def plot_white_light_images(
    data_cube: np.ndarray,
    model_cube: np.ndarray,
    save_path: str | None = None,
) -> None:
    """
    Summation along spectral axis → "white-light" images.

    Parameters
    ----------
    data_cube  : ndarray, (ny, nx, nPix)
    model_cube : ndarray, same shape
    save_path  : str | None
        If provided, PNG is written to this path; otherwise shown on screen.
    """
    wl_data   = data_cube.sum(-1)
    wl_model  = model_cube.sum(-1)
    wl_resid  = wl_data - wl_model

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, title in zip(
        axes,
        (wl_data, wl_model, wl_resid),
        ("Data (white-light)", "Model (white-light)", "Residual"),
    ):
        im = ax.imshow(img, origin="lower", cmap="gray")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()

# ------------------------------------------------------------------------------

def plot_model_decomposition(
    y_obs: np.ndarray,          # Observed spectrum (full, not masked)
    obs_pix: np.ndarray,        # Wavelength array
    mask: np.ndarray,           # Boolean mask array (same shape)
    x_ref: np.ndarray,          # Fit solution vector
    A0: np.ndarray,             # Full design matrix (all columns)
    nComp: int, nPop: int,      # Number of components and populations
    C: np.ndarray | None = None,# Continuum matrix (nLSpec, nContinuum) or None
    aperture_index: int | str = "stacked",
    wavelength_str: str | None = None,
    show_residual: bool = True,
) -> None:
    """
    Plot observed, main model, velocity shift, continuum, and residual.

    This is primarily for *reference NNLS* diagnostics (single or stacked
    spectrum). It assumes your A0 column order:
        [templates | velshift | continuum]

    Parameters
    ----------
    y_obs, obs_pix, mask : arrays
        Full (unmasked) spectrum, wavelengths, and boolean mask.
    x_ref : ndarray
        Full solution vector from NNLS (including velshift/continuum if present).
    A0 : ndarray
        Design matrix, shape (nLSpec_total, nCols).
    nComp, nPop : int
        Numbers of components and populations.
    C : ndarray or None
        Continuum basis used in the fit. If None, continuum is omitted.
    """
    if wavelength_str is None:
        wavelength_str = r"Wavelength [$\AA$]"

    nTemplates = nComp * nPop
    # Block order: [templates | velshift | continuum]
    w_templates = x_ref[:nTemplates]
    w_velshift  = x_ref[nTemplates:2 * nTemplates]
    has_cont    = (C is not None and C.shape[1] > 0)
    w_cont      = x_ref[2 * nTemplates:] if has_cont else np.array([])

    model_main   = A0[:, :nTemplates] @ w_templates
    model_vshift = A0[:, nTemplates:2 * nTemplates] @ w_velshift
    model_cont   = (A0[:, 2 * nTemplates:] @ w_cont) if has_cont else 0.0
    model_total  = model_main + model_vshift + model_cont

    # Figure
    if show_residual:
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])
        ax0 = plt.subplot(gs[0])
    else:
        plt.figure(figsize=(10, 5))
        ax0 = plt.gca()

    # Plot only unmasked in solid lines
    mask = mask.astype(bool, copy=False)
    x_good = obs_pix[mask]
    ax0.plot(x_good, y_obs[mask], label="Observed", color="k", lw=1)
    ax0.plot(x_good, model_main[mask], label="Model (no vshift/cont)",
             color="b", lw=1)
    ax0.plot(x_good, (model_main + model_vshift)[mask],
             label="Model + vshift", color="r", lw=1)
    if has_cont:
        ax0.plot(x_good, model_total[mask],
                 label="Full model (+ continuum)", color="g", lw=1)

    # Velocity/continuum trends across all pixels (dashed)
    ax0.plot(obs_pix, model_vshift, '--', color="orange", lw=1,
             label="Velocity shift (all pixels)", alpha=0.7, zorder=2)
    if has_cont:
        ax0.plot(obs_pix, model_cont, '--', color="purple", lw=1,
                 label="Continuum (all pixels)", alpha=0.7, zorder=3)

    # Limits
    x_pad = 0.01 * (x_good[-1] - x_good[0])
    ax0.set_xlim(x_good[0] - x_pad, x_good[-1] + x_pad)
    lines = [y_obs[mask], model_main[mask], (model_main + model_vshift)[mask]]
    if has_cont:
        lines.append(model_total[mask])
    y_min = np.min([np.min(l) for l in lines])
    y_max = np.max([np.max(l) for l in lines])
    y_rng = y_max - y_min
    y_pad = 0.05 * y_rng if y_rng > 0 else 0.05 * abs(y_min if y_min else 1.0)
    ax0.set_ylim(y_min - y_pad, y_max + y_pad)
    ylim = ax0.get_ylim()

    # Masked dots, clipped
    if np.any(~mask):
        x_masked = obs_pix[~mask]
        y_obs_masked = y_obs[~mask]
        y_model_masked = model_total[~mask] if has_cont else \
                         (model_main + model_vshift)[~mask]
        in_y_obs = (y_obs_masked > ylim[0]) & (y_obs_masked < ylim[1])
        in_y_mod = (y_model_masked > ylim[0]) & (y_model_masked < ylim[1])
        if np.any(in_y_obs):
            ax0.plot(x_masked[in_y_obs], y_obs_masked[in_y_obs],
                     '.', color="gray", alpha=0.3, markersize=6,
                     label="Masked (data)", zorder=1)
        if np.any(in_y_mod):
            ax0.plot(x_masked[in_y_mod], y_model_masked[in_y_mod],
                     '.', color="lime", alpha=0.2, markersize=6,
                     label="Masked (model)", zorder=1)

    ax0.set_title(f"Aperture {aperture_index}")
    ax0.set_ylabel("Flux")
    ax0.legend(fontsize=8, loc="best")

    # Residuals panel
    if show_residual:
        ax1 = plt.subplot(gs[1])
        resid = y_obs[mask] - model_total[mask]
        ax1.plot(x_good, resid, color="gray")
        r_min, r_max = np.min(resid), np.max(resid)
        r_rng = r_max - r_min
        r_pad = 0.05 * r_rng if r_rng > 0 else 0.05 * abs(r_min if r_min else 1.0)
        ax1.set_xlim(x_good[0] - x_pad, x_good[-1] + x_pad)
        ax1.set_ylim(r_min - r_pad, r_max + r_pad)
        ax1.set_ylabel("Residual")
        ax1.set_xlabel(wavelength_str)
        if np.any(~mask):
            resid_masked = (y_obs - model_total)[~mask]
            ylim_res = ax1.get_ylim()
            in_ylim = (resid_masked > ylim_res[0]) & (resid_masked < ylim_res[1])
            if np.any(in_ylim):
                ax1.plot(obs_pix[~mask][in_ylim], resid_masked[in_ylim],
                         '.', color="gray", alpha=0.15, markersize=4, zorder=1)
    else:
        ax0.set_xlabel(wavelength_str)

# ------------------------------------------------------------------------------

def _fmt_compact(x, _pos=None):
    """
    Compact numeric tick formatter.
    """
    if not np.isfinite(x):
        return ""
    if abs(x) < 1e-12:
        return "0"
    ax = abs(x)
    if ax >= 1e4 or ax < 1e-3:
        return f"{x:.3g}".replace("e+0", "e+").replace("e-0", "e-")
    if abs(x - round(x)) < 1e-8:
        return f"{int(round(x))}"
    return f"{x:.3g}"

def _homogenise_ticks(ax, *, nbins: int = 4) -> None:
    """
    Apply consistent, compact y-axis tick formatting.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis whose y ticks are formatted.
    nbins : int, optional
        Approximate maximum number of major y ticks.

    Returns
    -------
    None
        The axis is modified in place.

    Raises
    ------
    TypeError
        If ``nbins`` cannot be converted to an integer.

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> _homogenise_ticks(ax)
    """
    nbins = int(nbins)

    if ax.get_yscale() == "log":
        ymin, ymax = ax.get_ylim()
        lo, hi = sorted((ymin, ymax))
        decades = np.log10(hi) - np.log10(lo)

        if lo > 0.0 and decades < 1.0:
            locator = mticker.MaxNLocator(nbins=nbins)
            ticks = locator.tick_values(lo, hi)
            ticks = ticks[(ticks >= lo) & (ticks <= hi)]

            formatter = mticker.ScalarFormatter(useMathText=True)
            formatter.set_scientific(True)
            formatter.set_powerlimits((0, 0))
            formatter.set_useOffset(False)

            ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
            ax.yaxis.set_major_formatter(formatter)
            ax.yaxis.set_minor_locator(mticker.NullLocator())
        else:
            ax.yaxis.set_major_locator(
                mticker.LogLocator(base=10.0, numticks=nbins))
            ax.yaxis.set_major_formatter(
                mticker.LogFormatterMathtext(base=10.0))
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    else:
        formatter = mticker.ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 3))
        formatter.set_useOffset(True)

        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=nbins))
        ax.yaxis.set_major_formatter(formatter)

    ax.tick_params(axis="y", which="major", labelsize=9)

# ------------------------------------------------------------------------------

def plot_diagnostic_jsonl_dashboard(jsonl_paths: str | list[str], *,
    max_points: int | None = 5000, save_path: str | None = None,
    show: bool = False, figsize: tuple[float, float] = (22.0, 14.0),
) -> list[dict]:
    """
    Plot diagnostics for the exact constrained KKT active-set solver.

    The dashboard combines ``kkt`` and ``kkt_promotion`` records by outer
    iteration. It is designed for the exact convex-QP solver in which
    full-space KKT violations are deterministically promoted into the working
    set and the complete constrained reduced problem is then re-solved.

    The panels show:

    1. Full-space KKT convergence relative to tolerance.
    2. KKT convergence rate and short-term progress.
    3. Data, regularisation, constraint, and ridge gradient magnitudes.
    4. Number and severity of unresolved inactive dual violations.
    5. Working and strictly positive support sizes.
    6. Fraction of the working set carrying positive coefficients.
    7. KKT-promotion, zero-drop, and net support-change behaviour.
    8. Equality-constraint feasibility when emitted by the solver.
    9. Common-amplitude and constraint-stationarity stability.
    10. Objective evolution when emitted per iteration.
    11. Per-iteration and cumulative runtime.
    12. Current solver state and final objective summary.

    Parameters
    ----------
    jsonl_paths : str or list of str
        One or more diagnostics JSONL paths. Multiple files are merged in the
        supplied order, allowing resumed runs to be plotted continuously.
    max_points : int or None, optional
        Maximum number of merged outer iterations to retain. ``None`` keeps
        all iterations.
    save_path : str or None, optional
        Output image path. If None, the figure is not written.
    show : bool, optional
        If True, display the figure.
    figsize : tuple of float, optional
        Figure size in inches.

    Returns
    -------
    raw_records : list of dict
        Raw JSONL records successfully parsed from all supplied files.

    Raises
    ------
    FileNotFoundError
        If an input diagnostics file does not exist.
    ValueError
        If ``max_points`` is non-positive or no usable KKT records exist.
    OSError
        If an input file cannot be read or the output cannot be written.

    Examples
    --------
    >>> records = plot_diagnostic_jsonl_dashboard(
    ...     "diagnostics.jsonl", save_path="diagnostics_dashboard.png")
    """
    eps = 1e-300

    if max_points is not None and int(max_points) <= 0:
        raise ValueError("max_points must be positive or None.")

    def _finite_scalar(record: dict, *keys: str,
        default: float = np.nan) -> float:
        """Return the first finite scalar found under the supplied keys."""
        for key in keys:
            value = record.get(key)

            if value is None:
                continue

            try:
                value = float(value)
            except (TypeError, ValueError):
                continue

            if np.isfinite(value):
                return value

        return float(default)

    def _latest_finite(values: np.ndarray,
        default: float = np.nan) -> float:
        """Return the latest finite value in an array."""
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]

        if values.size == 0:
            return float(default)

        return float(values[-1])

    def _series(records: list[dict], *keys: str,
        default: float = np.nan) -> np.ndarray:
        """Extract a scalar history from merged iteration records."""
        return np.asarray([
            _finite_scalar(record, *keys, default=default)
            for record in records
        ], dtype=np.float64)

    def _plot_finite(axis, x_values: np.ndarray, y_values: np.ndarray,
        label: str, *, positive_log: bool = False, **kwargs) -> None:
        """Plot only finite values, optionally on a logarithmic y-axis."""
        x_values = np.asarray(x_values, dtype=np.float64)
        y_values = np.asarray(y_values, dtype=np.float64)
        valid = np.isfinite(x_values) & np.isfinite(y_values)

        if positive_log:
            valid &= y_values > 0.0

        if not np.any(valid):
            return

        if positive_log:
            axis.semilogy(x_values[valid],
                np.maximum(y_values[valid], eps), label=label, **kwargs)
        else:
            axis.plot(x_values[valid], y_values[valid], label=label, **kwargs)

    def _rolling_median(values: np.ndarray, window: int = 5) -> np.ndarray:
        """Return a finite-value rolling median."""
        values = np.asarray(values, dtype=np.float64)
        output = np.full_like(values, np.nan)

        if values.size == 0:
            return output

        window = max(1, min(int(window), values.size))

        for ii in range(window-1, values.size):
            local = values[ii-window+1:ii+1]
            local = local[np.isfinite(local)]

            if local.size:
                output[ii] = float(np.median(local))

        return output

    def _unavailable(axis, text: str) -> None:
        """Mark a diagnostic panel as unavailable."""
        axis.text(0.5, 0.5, text, transform=axis.transAxes,
            ha="center", va="center", fontsize=9, color="0.35")
        axis.set_xticks([])
        axis.set_yticks([])

    def _fmt_sci(value: float) -> str:
        """Return compact scientific-notation mathtext."""
        if not np.isfinite(value):
            return r"\mathrm{n/a}"

        if value == 0.0:
            return "0"

        exponent = int(np.floor(np.log10(abs(value))))
        mantissa = value/(10.0**exponent)

        return rf"{mantissa:.2f}\times10^{{{exponent}}}"

    paths = [jsonl_paths] if isinstance(jsonl_paths, str) else list(jsonl_paths)
    raw_records = []

    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()

                if not text:
                    continue

                try:
                    record = json.loads(text)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue

                if isinstance(record, dict):
                    raw_records.append(record)

    # ------------------------------------------------------------------
    # Merge records by outer iteration.
    #
    # KKT is the pre-promotion state. kkt_promotion describes the exact
    # support transition committed from that state. final_solution.x is
    # deliberately excluded because it can be very large.
    # ------------------------------------------------------------------
    merged_by_iter = {}
    setup_records = []
    final_record = {}

    for record in raw_records:
        kind = str(record.get("kind", ""))

        if kind == "mono_setup":
            setup_records.append(dict(record))
            continue

        if kind == "objective_summary":
            final_record = dict(record)
            continue

        if kind not in {"kkt", "kkt_promotion"}:
            continue

        try:
            iteration = int(record["iter"])
        except (KeyError, TypeError, ValueError):
            continue

        current = merged_by_iter.setdefault(iteration, {"iter": iteration})

        if kind == "kkt":
            for key, value in record.items():
                if key not in {"kind", "iter"}:
                    current[key] = value

            current["_has_kkt"] = True

        else:
            for key, value in record.items():
                if key not in {"kind", "iter"}:
                    current[f"promotion_{key}"] = value

            current["_has_promotion"] = True

    merged = [merged_by_iter[key] for key in sorted(merged_by_iter)]

    if max_points is not None:
        merged = merged[-int(max_points):]

    if not merged:
        raise ValueError("No KKT iteration diagnostics found.")

    setup = setup_records[-1] if setup_records else {}

    iterations = np.asarray(
        [int(record["iter"]) for record in merged], dtype=np.int64)

    # ------------------------------------------------------------------
    # KKT state.
    # ------------------------------------------------------------------
    tol = _series(merged, "kkt_tol", "tol")
    grad_active = _series(merged, "max_grad_active")
    grad_dual = _series(merged, "max_grad_dual")
    kkt_violation = _series(merged, "kkt_violation")

    kkt_ratio = np.divide(kkt_violation, tol,
        out=np.full_like(tol, np.nan), where=tol > 0.0)
    active_ratio = np.divide(np.abs(grad_active), tol,
        out=np.full_like(tol, np.nan), where=tol > 0.0)
    dual_ratio = np.divide(np.maximum(grad_dual, 0.0), tol,
        out=np.full_like(tol, np.nan), where=tol > 0.0)

    # ------------------------------------------------------------------
    # KKT progress.
    #
    # Positive values mean that KKT/tol decreased during the iteration.
    # Zero means no progress and negative values mean regression.
    # ------------------------------------------------------------------
    kkt_progress = np.full_like(kkt_ratio, np.nan)

    if kkt_ratio.size > 1:
        valid = (np.isfinite(kkt_ratio[:-1]) & np.isfinite(kkt_ratio[1:])
            & (kkt_ratio[:-1] > 0.0) & (kkt_ratio[1:] > 0.0))
        inds = np.flatnonzero(valid)+1
        kkt_progress[inds] = np.log10(
            kkt_ratio[:-1][valid]/kkt_ratio[1:][valid])

    rolling_kkt_progress = _rolling_median(kkt_progress, 5)

    # ------------------------------------------------------------------
    # Gradient decomposition.
    # ------------------------------------------------------------------
    grad_data = _series(merged, "max_grad_data")
    grad_regularisation = _series(merged, "max_grad_regularisation")
    grad_constraint = _series(merged, "max_grad_constraint")
    grad_ridge = _series(merged, "max_grad_numerical_ridge")

    # ------------------------------------------------------------------
    # Support and dual-feasibility state.
    # ------------------------------------------------------------------
    n_active = _series(merged, "n_working_active")
    n_positive = _series(merged, "n_positive")
    n_zero_free = _series(merged, "n_zero_free")
    n_violators = _series(merged, "n_dual_violators")

    support_efficiency = np.divide(n_positive, n_active,
        out=np.full_like(n_positive, np.nan), where=n_active > 0.0)

    # ------------------------------------------------------------------
    # Exact KKT-promotion outcomes.
    #
    # Do not interpret n_zero_dropped as failed promotions unless the solver
    # explicitly guarantees that semantic. It is therefore shown directly as
    # zero-dropped support. Net support change is obtained independently from
    # n_active_after - n_active.
    # ------------------------------------------------------------------
    n_promoted = _series(merged, "promotion_n_promoted")
    n_dropped = _series(merged, "promotion_n_zero_dropped")
    n_active_after = _series(merged, "promotion_n_active_after")

    support_change = np.subtract(n_active_after, n_active,
        out=np.full_like(n_active_after, np.nan),
        where=np.isfinite(n_active_after) & np.isfinite(n_active))

    promotion_survival = np.divide(support_change, n_promoted,
        out=np.full_like(support_change, np.nan), where=n_promoted > 0.0)

    # ------------------------------------------------------------------
    # Constraint and amplitude state.
    # ------------------------------------------------------------------
    alpha = _series(merged, "alpha", "promotion_alpha")
    constraint_dot_lambda = _series(merged, "constraint_dot_lambda")
    ridge = _series(merged, "ridge")

    alpha_reference = _latest_finite(alpha)
    alpha_relative = np.divide(alpha-alpha_reference, abs(alpha_reference),
        out=np.full_like(alpha, np.nan),
        where=np.isfinite(alpha_reference) and alpha_reference != 0.0)

    constraint_ratio = np.divide(np.abs(constraint_dot_lambda), tol,
        out=np.full_like(constraint_dot_lambda, np.nan), where=tol > 0.0)

    # ------------------------------------------------------------------
    # Primal equality-constraint feasibility.
    #
    # These are optional until the solver emits them on each KKT record.
    # Several aliases are accepted so this plotter remains tolerant of naming
    # changes.
    # ------------------------------------------------------------------
    orbit_resid_linf = _series(merged, "orbit_resid_linf",
        "constraint_resid_linf", "orbit_Linf")
    orbit_resid_rel_linf = _series(merged, "orbit_resid_rel_linf")
    orbit_resid_l2 = _series(merged, "orbit_resid_l2",
        "constraint_resid_l2", "orbit_L2")

    constraint_scale = np.abs(alpha)

    orbit_resid_linf_relative = orbit_resid_rel_linf.copy()
    orbit_resid_l2_relative = np.divide(
        orbit_resid_l2, constraint_scale,
        out=np.full_like(orbit_resid_l2, np.nan),
        where=np.isfinite(constraint_scale) & (constraint_scale > 0.0))

    # ------------------------------------------------------------------
    # Objective history.
    #
    # These arrays are populated automatically once the corresponding values
    # are emitted on each KKT record. Current files containing only the final
    # objective_summary remain fully supported.
    # ------------------------------------------------------------------
    data_objective = _series(merged, "data_objective")
    regularisation_objective = _series(merged,
        "scientific_regularisation_objective", "regularisation_objective")
    scientific_objective = _series(merged, "scientific_objective")
    ridge_objective = _series(merged, "numerical_ridge_objective")
    total_objective = _series(merged, "total_objective")

    objective_progress = np.full_like(total_objective, np.nan)

    if total_objective.size > 1:
        previous = total_objective[:-1]
        current = total_objective[1:]
        valid = (np.isfinite(previous) & np.isfinite(current)
            & (np.abs(previous) > 0.0))
        inds = np.flatnonzero(valid)+1
        objective_progress[inds] = (
            (previous[valid]-current[valid])/np.abs(previous[valid]))

    rolling_objective_progress = _rolling_median(objective_progress, 5)

    # ------------------------------------------------------------------
    # Runtime.
    #
    # t_sec is emitted on the KKT record, so its difference measures the
    # complete previous promotion/re-solve/ATAz cycle rather than merely
    # plotting overhead.
    # ------------------------------------------------------------------
    elapsed = _series(merged, "t_sec")
    iter_time = np.full_like(elapsed, np.nan)

    if elapsed.size > 1:
        iter_time[1:] = np.diff(elapsed)

    rolling_time = _rolling_median(iter_time, 5)

    # ------------------------------------------------------------------
    # Figure layout.
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=figsize)
    grid = gridspec.GridSpec(3, 4, figure=fig)

    axes = {
        "kkt": fig.add_subplot(grid[0, 0]),
        "kkt_progress": fig.add_subplot(grid[0, 1]),
        "gradients": fig.add_subplot(grid[0, 2]),
        "violators": fig.add_subplot(grid[0, 3]),
        "support": fig.add_subplot(grid[1, 0]),
        "efficiency": fig.add_subplot(grid[1, 1]),
        "promotion": fig.add_subplot(grid[1, 2]),
        "feasibility": fig.add_subplot(grid[1, 3]),
        "constraint": fig.add_subplot(grid[2, 0]),
        "objective": fig.add_subplot(grid[2, 1]),
        "runtime": fig.add_subplot(grid[2, 2]),
        "status": fig.add_subplot(grid[2, 3]),
    }

    # ------------------------------------------------------------------
    # Panel 1: full-space convergence certificate.
    # ------------------------------------------------------------------
    axis = axes["kkt"]

    _plot_finite(axis, iterations, kkt_ratio, "Overall KKT / tol",
        positive_log=True, lw=1.7)
    _plot_finite(axis, iterations, active_ratio, "Active / tol",
        positive_log=True, lw=1.2)
    _plot_finite(axis, iterations, dual_ratio, "Inactive dual / tol",
        positive_log=True, lw=1.2)

    axis.axhline(1.0, color="black", linestyle="--", lw=1.0,
        label="Convergence boundary")
    axis.set_title("Full-space KKT convergence")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Violation / tolerance")
    _homogenise_ticks(axis)
    axis.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 2: KKT convergence rate.
    # ------------------------------------------------------------------
    axis = axes["kkt_progress"]

    axis.axhline(0.0, color="black", linestyle=":", lw=0.8)
    _plot_finite(axis, iterations, kkt_progress, "Per iteration",
        lw=0.9, alpha=0.45)
    _plot_finite(axis, iterations, rolling_kkt_progress,
        "5-iteration median", lw=1.7)

    axis.set_title("KKT progress rate")
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"$\log_{10}(K_{k-1}/K_k)$")
    _homogenise_ticks(axis)
    axis.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 3: gradient decomposition.
    # ------------------------------------------------------------------
    axis = axes["gradients"]

    _plot_finite(axis, iterations, grad_data, r"$|g_{\rm data}|_{\max}$",
        positive_log=True, lw=1.4)
    _plot_finite(axis, iterations, grad_regularisation,
        r"$|g_{\rm smooth}|_{\max}$", positive_log=True, lw=1.4)
    _plot_finite(axis, iterations, grad_constraint,
        r"$|g_{\rm constraint}|_{\max}$", positive_log=True, lw=1.4)
    _plot_finite(axis, iterations, grad_ridge, r"$|g_{\rm ridge}|_{\max}$",
        positive_log=True, lw=1.0, linestyle=":")

    axis.set_title("Gradient decomposition")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Maximum magnitude")
    _homogenise_ticks(axis)
    axis.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 4: unresolved dual violations and their severity.
    # ------------------------------------------------------------------
    axis = axes["violators"]

    _plot_finite(axis, iterations, n_violators, "Violating columns", lw=1.7)
    axis.set_title("Inactive-set violations")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Violating columns")
    axis.set_ylim(bottom=0.0)
    _homogenise_ticks(axis)

    axis_severity = axis.twinx()
    _plot_finite(axis_severity, iterations, dual_ratio,
        "Worst violation / tol", positive_log=True, lw=1.3, linestyle="--")
    axis_severity.axhline(1.0, color="black", linestyle=":", lw=0.9)
    axis_severity.set_ylabel("Worst dual / tolerance")
    _homogenise_ticks(axis_severity)

    lines1, labels1 = axis.get_legend_handles_labels()
    lines2, labels2 = axis_severity.get_legend_handles_labels()
    axis.legend(lines1+lines2, labels1+labels2, fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 5: support evolution.
    # ------------------------------------------------------------------
    axis = axes["support"]

    _plot_finite(axis, iterations, n_active, "Working support", lw=1.6)
    _plot_finite(axis, iterations, n_positive, "Positive coefficients", lw=1.4)

    setup_C = _finite_scalar(setup, "C")

    if np.isfinite(setup_C) and setup_C > 0.0:
        axis.axhline(setup_C, color="black", linestyle=":", lw=1.0,
            label=rf"$C={int(setup_C)}$ floor")

    axis.set_title("Active-set size")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Columns")
    _homogenise_ticks(axis)
    axis.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 6: global working-set efficiency.
    # ------------------------------------------------------------------
    axis = axes["efficiency"]

    _plot_finite(axis, iterations, 100.0*support_efficiency,
        "Positive / working", lw=1.7)

    axis.set_ylim(0.0, 105.0)
    axis.set_title("Working-set efficiency")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Positive support [%]")
    _homogenise_ticks(axis)
    axis.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 7: support transition after each promotion/re-solve.
    # ------------------------------------------------------------------
    axis = axes["promotion"]

    _plot_finite(axis, iterations, n_promoted, "Promoted", lw=1.4)
    _plot_finite(axis, iterations, n_dropped, "Zero-dropped", lw=1.3)
    _plot_finite(axis, iterations, support_change, "Net support change", lw=1.6)

    axis.axhline(0.0, color="black", linestyle=":", lw=0.8)
    axis.set_title("Active-set turnover")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Columns")
    _homogenise_ticks(axis)

    axis_survival = axis.twinx()
    _plot_finite(axis_survival, iterations, 100.0*promotion_survival,
        "Net gain / promoted", lw=1.1, linestyle="--")
    axis_survival.set_ylabel("Net gain / promoted [%]")
    _homogenise_ticks(axis_survival)

    lines1, labels1 = axis.get_legend_handles_labels()
    lines2, labels2 = axis_survival.get_legend_handles_labels()
    axis.legend(lines1+lines2, labels1+labels2, fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 8: primal equality-constraint feasibility.
    # ------------------------------------------------------------------
    axis = axes["feasibility"]
    has_constraint_history = (
        np.any(np.isfinite(orbit_resid_linf_relative))
        or np.any(np.isfinite(orbit_resid_l2_relative))
    )

    if has_constraint_history:
        _plot_finite(axis, iterations, orbit_resid_linf_relative,
            r"$\|Cx-d\|_\infty/|\alpha|$", positive_log=True, lw=1.6)
        _plot_finite(axis, iterations, orbit_resid_l2_relative,
            r"$\|Cx-d\|_2/|\alpha|$", positive_log=True, lw=1.3)

        axis.set_xlabel("Iteration")
        axis.set_ylabel("Relative residual")
        _homogenise_ticks(axis)
        axis.legend(fontsize=8, loc="best")
    else:
        _unavailable(axis,
            "Per-iteration primal constraint\nresidual not emitted")

    axis.set_title("Hard-constraint feasibility")

    # ------------------------------------------------------------------
    # Panel 9: common-amplitude and constraint-stationarity stability.
    # ------------------------------------------------------------------
    axis = axes["constraint"]

    _plot_finite(axis, iterations, 1e6*alpha_relative,
        r"$10^6(\alpha-\alpha_{\rm final})/\alpha_{\rm final}$", lw=1.5)

    axis.axhline(0.0, color="black", linestyle=":", lw=0.8)
    axis.set_title("Amplitude / stationarity")
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"$\Delta\alpha/\alpha$ [ppm]")
    _homogenise_ticks(axis)

    axis_constraint = axis.twinx()
    _plot_finite(axis_constraint, iterations, constraint_ratio,
        "Amplitude KKT / tol", positive_log=True, lw=1.3, linestyle="--")
    axis_constraint.axhline(1.0, color="black", linestyle=":", lw=0.8)
    axis_constraint.set_ylabel("Stationarity / tolerance")
    _homogenise_ticks(axis_constraint)

    lines1, labels1 = axis.get_legend_handles_labels()
    lines2, labels2 = axis_constraint.get_legend_handles_labels()
    axis.legend(lines1+lines2, labels1+labels2, fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 10: objective evolution.
    # ------------------------------------------------------------------
    axis = axes["objective"]
    has_objective_history = (
        np.any(np.isfinite(total_objective))
        or np.any(np.isfinite(scientific_objective))
        or np.any(np.isfinite(data_objective))
    )

    if has_objective_history:
        reference = _latest_finite(total_objective)

        if np.isfinite(reference):
            relative_objective = np.divide(
                total_objective-reference, max(abs(reference), eps),
                out=np.full_like(total_objective, np.nan),
                where=np.isfinite(total_objective))
            _plot_finite(axis, iterations, relative_objective,
                r"$(\Phi-\Phi_{\rm final})/|\Phi_{\rm final}|$", lw=1.6)

        axis.axhline(0.0, color="black", linestyle=":", lw=0.8)
        axis.set_xlabel("Iteration")
        axis.set_ylabel("Relative objective")
        _homogenise_ticks(axis)

        axis_progress = axis.twinx()
        _plot_finite(axis_progress, iterations,
            rolling_objective_progress, "5-iteration improvement",
            lw=1.2, linestyle="--")
        axis_progress.axhline(0.0, color="black", linestyle=":", lw=0.7)
        axis_progress.set_ylabel("Fractional improvement")
        _homogenise_ticks(axis_progress)

        lines1, labels1 = axis.get_legend_handles_labels()
        lines2, labels2 = axis_progress.get_legend_handles_labels()
        axis.legend(lines1+lines2, labels1+labels2, fontsize=8, loc="best")
    else:
        _unavailable(axis,
            "Per-iteration objective\nhistory not emitted")

    axis.set_title("Objective evolution")

    # ------------------------------------------------------------------
    # Panel 11: computational health.
    # ------------------------------------------------------------------
    axis = axes["runtime"]

    _plot_finite(axis, iterations, iter_time, "Iteration time", lw=1.0,
        alpha=0.55)
    _plot_finite(axis, iterations, rolling_time, "5-iteration median", lw=1.7)

    axis.set_title("Runtime health")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Seconds / iteration")
    _homogenise_ticks(axis)

    axis_elapsed = axis.twinx()
    _plot_finite(axis_elapsed, iterations, elapsed/3600.0, "Elapsed",
        lw=1.0, linestyle=":")
    axis_elapsed.set_ylabel("Elapsed [h]")
    _homogenise_ticks(axis_elapsed)

    lines1, labels1 = axis.get_legend_handles_labels()
    lines2, labels2 = axis_elapsed.get_legend_handles_labels()
    axis.legend(lines1+lines2, labels1+labels2, fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 12: current solver state.
    # ------------------------------------------------------------------
    axis = axes["status"]
    axis.set_axis_off()

    latest_kkt = _latest_finite(kkt_ratio)
    latest_active = _latest_finite(active_ratio)
    latest_dual = _latest_finite(dual_ratio)
    latest_violators = _latest_finite(n_violators)
    latest_support = _latest_finite(n_active)
    latest_positive = _latest_finite(n_positive)
    latest_efficiency = _latest_finite(support_efficiency)
    latest_alpha = _latest_finite(alpha)
    latest_ridge = _latest_finite(ridge)
    latest_time = _latest_finite(elapsed)
    latest_support_change = _latest_finite(support_change)
    latest_constraint_linf = _latest_finite(orbit_resid_linf_relative)

    latest_record = merged[-1]
    best_col = _finite_scalar(latest_record, "best_dual_col")
    best_orbit = _finite_scalar(latest_record, "best_dual_orbit")
    best_population = _finite_scalar(latest_record, "best_dual_population")
    best_value = _finite_scalar(latest_record, "best_dual_value")

    converged = np.isfinite(latest_kkt) and latest_kkt <= 1.0

    if final_record:
        stop_converged = bool(final_record.get("stop_converged", False))
        stop_reason = str(final_record.get("stop_reason", "unknown"))

        if stop_converged:
            phase = "CONVERGED"
        else:
            phase = f"STOPPED: {stop_reason.replace('_', ' ')}"
    elif converged:
        phase = "KKT SATISFIED"
    else:
        phase = "OPTIMIZING"

    lines = [
        rf"$\bf{{{phase}}}$",
        "",
        f"Iteration: {int(iterations[-1])}",
        f"KKT / tol: {latest_kkt:.3g}"
        if np.isfinite(latest_kkt) else "KKT / tol: n/a",
        f"Active / tol: {latest_active:.3g}"
        if np.isfinite(latest_active) else "Active / tol: n/a",
        f"Dual / tol: {latest_dual:.3g}"
        if np.isfinite(latest_dual) else "Dual / tol: n/a",
        f"Dual violators: {int(latest_violators)}"
        if np.isfinite(latest_violators) else "Dual violators: n/a",
        f"Support: {int(latest_support)} working / "
        f"{int(latest_positive)} positive"
        if np.isfinite(latest_support) and np.isfinite(latest_positive)
        else "Support: n/a",
    ]

    if np.isfinite(latest_efficiency):
        lines.append(f"Working-set efficiency: "
            f"{100.0*latest_efficiency:.1f}%")

    if np.isfinite(setup_C) and setup_C > 0.0 and np.isfinite(latest_positive):
        lines.append(
            f"Positive / component: {latest_positive/setup_C:.2f}")

    if np.isfinite(latest_support_change):
        lines.append(f"Last net support change: "
            f"{latest_support_change:+.0f}")

    if np.isfinite(latest_constraint_linf):
        lines.append(f"Constraint Linf / alpha: "
            f"{latest_constraint_linf:.3e}")

    if np.isfinite(best_col) and best_col >= 0.0:
        lines.extend([
            "",
            f"Worst inactive: column {int(best_col)}",
            f"orbit={int(best_orbit)}, population={int(best_population)}",
            f"reduced gradient={best_value:.3e}",
        ])

    if np.isfinite(latest_alpha):
        lines.append(rf"$\alpha={latest_alpha:.6g}$")

    if np.isfinite(latest_ridge):
        lines.append(f"ridge={latest_ridge:.3e}")

    if np.isfinite(latest_time):
        lines.append(f"elapsed={latest_time/3600.0:.2f} h")

    final_data = _finite_scalar(final_record, "data_objective")
    final_reg = _finite_scalar(
        final_record, "scientific_regularisation_objective")
    final_scientific = _finite_scalar(final_record, "scientific_objective")
    final_ridge_obj = _finite_scalar(
        final_record, "numerical_ridge_objective")
    final_total = _finite_scalar(final_record, "total_objective")
    final_orbit_linf = _finite_scalar(final_record, "orbit_resid_linf")

    if final_record:
        lines.extend(["", "Final objective"])

        if np.isfinite(final_data):
            lines.append(f"data: {final_data:.4e}")
        if np.isfinite(final_reg):
            lines.append(f"smoothness: {final_reg:.4e}")
        if np.isfinite(final_scientific):
            lines.append(f"scientific: {final_scientific:.4e}")
        if np.isfinite(final_ridge_obj):
            lines.append(f"ridge: {final_ridge_obj:.4e}")
        if np.isfinite(final_total):
            lines.append(f"total: {final_total:.4e}")
        if np.isfinite(final_orbit_linf):
            lines.append(f"orbit Linf: {final_orbit_linf:.3e}")

    axis.text(0.04, 0.97, "\n".join(lines), transform=axis.transAxes,
        ha="left", va="top", fontsize=9.0,
        bbox=dict(boxstyle="round", fc="white", alpha=0.90))

    axis.set_title("Current solver state")

    # ------------------------------------------------------------------
    # Figure-level summary.
    # ------------------------------------------------------------------
    setup_P = _finite_scalar(setup, "P")
    setup_reg = _finite_scalar(setup, "regularisation_scale")
    setup_batch = _finite_scalar(setup, "kkt_promote_batch")

    title_parts = [
        "CubeFit exact constrained active-set diagnostics",
        f"iterations={iterations[0]}-{iterations[-1]}",
    ]

    if np.isfinite(setup_C) and np.isfinite(setup_P):
        title_parts.append(f"C={int(setup_C)}, P={int(setup_P)}")

    if np.isfinite(setup_reg):
        title_parts.append(rf"$\eta={_fmt_sci(setup_reg)}$")

    if np.isfinite(setup_batch):
        title_parts.append(f"KKT batch={int(setup_batch)}")

    if np.isfinite(latest_kkt):
        title_parts.append(
            rf"$\mathrm{{KKT}}/\mathrm{{tol}}={_fmt_sci(latest_kkt)}$")

    if np.isfinite(latest_violators):
        title_parts.append(f"violators={int(latest_violators)}")

    if np.isfinite(latest_positive):
        title_parts.append(f"positive={int(latest_positive)}")

    if np.isfinite(latest_time):
        title_parts.append(f"elapsed={latest_time/3600.0:.2f} h")

    if final_record:
        stop_reason = str(final_record.get("stop_reason", "unknown"))
        title_parts.append(f"stop={stop_reason}")

    # Keep x-axis formatting consistent across every time-history panel.
    for name, axis in axes.items():
        if name == "status":
            continue

        if axis.get_xticks().size:
            axis.xaxis.set_major_locator(
                mticker.MaxNLocator(nbins=5, integer=True))
            axis.xaxis.set_major_formatter(
                mticker.FuncFormatter(_fmt_compact))
            axis.tick_params(axis="x", which="major", labelsize=9)
            axis.xaxis.labelpad = 2
            axis.yaxis.labelpad = 2

    # Also format secondary y axes created by twinx().
    for axis in fig.axes:
        if axis not in axes.values():
            axis.tick_params(axis="y", which="major", labelsize=8)
            axis.yaxis.labelpad = 2

    fig.suptitle(" | ".join(title_parts), fontsize=11, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.055, top=0.94,
        hspace=0.38, wspace=0.42)

    if save_path:
        fig.savefig(save_path, dpi=175, bbox_inches="tight",
            pad_inches=0.04)

    if show:
        plt.show()

    plt.close(fig)

    return raw_records

# ------------------------------------------------------------------------------

def plot_chemodynamical_atlas(arSOL, umetals, uages, ualphas, nzComp, pred,
    oDict, otypes, rM, lZMSign, lXMSign, lLMSign, save_path=None,
    cmap="inferno", bin_threshold=20, n_circ_bins=15, render_n_age=180,
    render_n_metal=120, smoothing_age=1.35, smoothing_metal=1.0,
    density_floor=1e-3):
    """
    Plot the fitted component-by-population CubeFit solution.

    Dynamical components are arranged in z-tube, x-tube, and box families.
    Components are ordered by the appropriate circularity, with weighted
    radius as the secondary coordinate. Above ``bin_threshold``, tube
    families are rebinned over -1 <= lambda <= 1, while boxes are rebinned
    over 0 <= lambda_L <= 1 at the same circularity resolution.

    Each dynamical row and alpha enhancement contains an age-metallicity
    plane. Age and metallicity are rendered in uniform SSP-index coordinates,
    preventing irregular physical SSP sampling from changing the visual area
    assigned to a fitted SSP. Axis labels remain in physical units.

    SSPs are rendered with peak-preserving Gaussian kernels. Each kernel peaks
    at its exact fitted population fraction, and overlapping kernels are
    combined by their maximum rather than addition. Smoothing therefore joins
    neighbouring populations without artificially increasing their displayed
    weight.

    Parameters
    ----------
    arSOL : ndarray
        Fitted SSP coefficients with shape
        ``(C, nMetals, nAges, nAlphas)``.
    umetals : ndarray
        SSP metallicities.
    uages : ndarray
        SSP ages in Gyr.
    ualphas : ndarray
        SSP alpha enhancements.
    nzComp : ndarray
        Original decomposition component numbers.
    pred : str
        Integer formatting specification for decomposition keys.
    oDict : dict
        Dynamical decomposition dictionary containing ``wheres`` and
        ``weights``.
    otypes : ndarray
        Component types: 0 for z-tube, 1 for x-tube, and 2 for box.
    rM : ndarray
        Intrinsic radius of each Schwarzschild orbit.
    lZMSign : ndarray
        Signed z-axis circularity.
    lXMSign : ndarray
        Signed x-axis circularity.
    lLMSign : ndarray
        Total-angular-momentum circularity.
    save_path : str or pathlib.Path, optional
        Output figure path.
    cmap : str, optional
        Population colormap. Default is ``"inferno"``.
    bin_threshold : int, optional
        Maximum component count plotted without circularity binning.
    n_circ_bins : int, optional
        Number of tube circularity bins across -1 <= lambda <= 1.
    render_n_age : int, optional
        Age rendering resolution.
    render_n_metal : int, optional
        Metallicity rendering resolution.
    smoothing_age : float, optional
        Gaussian sigma in SSP-age intervals. Default is 1.35.
    smoothing_metal : float, optional
        Gaussian sigma in SSP-metallicity intervals. Default is 1.0.
    density_floor : float, optional
        Fraction of the global maximum below which rendering is transparent.

    Returns
    -------
    out : dict
        Figure and component, dynamical, population, and rendering products.

    Raises
    ------
    ValueError
        If dimensions or rendering parameters are invalid.
    RuntimeError
        If orbital decomposition or fitted population data are invalid.

    Examples
    --------
    >>> out = plot_chemodynamical_atlas(
    ...     arSOL, umetals, uages, ualphas, nzComp, pred, oDict, otypes,
    ...     rM, lZMSign, lXMSign, lLMSign,
    ...     save_path="chemodynamical_atlas.png")
    """
    arSOL = np.asarray(arSOL, dtype=np.float64)
    umetals = np.asarray(umetals, dtype=np.float64).ravel(order="C")
    uages = np.asarray(uages, dtype=np.float64).ravel(order="C")
    ualphas = np.asarray(ualphas, dtype=np.float64).ravel(order="C")
    nzComp = np.asarray(nzComp, dtype=np.int64).ravel(order="C")
    otypes = np.asarray(otypes, dtype=np.int64).ravel(order="C")
    rM = np.asarray(rM, dtype=np.float64).ravel(order="C")
    lZMSign = np.asarray(lZMSign, dtype=np.float64).ravel(order="C")
    lXMSign = np.asarray(lXMSign, dtype=np.float64).ravel(order="C")
    lLMSign = np.asarray(lLMSign, dtype=np.float64).ravel(order="C")

    if arSOL.ndim != 4:
        raise ValueError(
            "arSOL must have shape (C, nMetals, nAges, nAlphas).")

    C, nMetals, nAges, nAlphas = map(int, arSOL.shape)
    NOrbs = int(rM.size)
    bin_threshold = int(bin_threshold)
    n_circ_bins = int(n_circ_bins)
    render_n_age = int(render_n_age)
    render_n_metal = int(render_n_metal)
    smoothing_age = float(smoothing_age)
    smoothing_metal = float(smoothing_metal)
    density_floor = float(density_floor)

    if bin_threshold < 1 or n_circ_bins < 1:
        raise ValueError("Binning parameters must be positive.")
    if render_n_age < 16 or render_n_metal < 16:
        raise ValueError("Rendering dimensions must be at least 16.")
    if smoothing_age <= 0.0 or not np.isfinite(smoothing_age):
        raise ValueError("smoothing_age must be finite and positive.")
    if smoothing_metal <= 0.0 or not np.isfinite(smoothing_metal):
        raise ValueError("smoothing_metal must be finite and positive.")
    if not 0.0 <= density_floor < 1.0:
        raise ValueError("density_floor must lie in [0, 1).")

    if nzComp.size != C or otypes.size != C:
        raise ValueError(
            "arSOL, nzComp, and otypes have inconsistent component counts.")
    if umetals.size != nMetals or uages.size != nAges:
        raise ValueError("SSP coordinates are inconsistent with arSOL.")
    if ualphas.size != nAlphas:
        raise ValueError("ualphas is inconsistent with arSOL.")
    if np.any(np.diff(uages) <= 0.0):
        raise ValueError("uages must be strictly increasing.")
    if np.any(np.diff(umetals) <= 0.0):
        raise ValueError("umetals must be strictly increasing.")

    for name, values in (("lZMSign", lZMSign), ("lXMSign", lXMSign),
        ("lLMSign", lLMSign)):
        if values.size != NOrbs:
            raise ValueError(
                f"{name} has {values.size} entries; expected {NOrbs}.")

    if not np.all(np.isin(otypes, (0, 1, 2))):
        raise RuntimeError(
            f"Invalid intrinsic component types: {np.unique(otypes)}.")

    families = (
        (0, r"$z$-tube", lZMSign, r"$\lambda_z$"),
        (1, r"$x$-tube", lXMSign, r"$\lambda_x$"),
        (2, "box", lLMSign, r"$\lambda_L$"),
    )
    binned = C > bin_threshold

    component_circularity = np.full(C, np.nan, dtype=np.float64)
    component_radius = np.full(C, np.nan, dtype=np.float64)
    component_orbit_weight = np.zeros(C, dtype=np.float64)
    component_orbit_fraction = np.zeros((C, NOrbs), dtype=np.float64)

    for type_id, _, circularity, _ in families:
        for cc, component in enumerate(nzComp):
            if otypes[cc] != type_id:
                continue

            key = f"{component:{pred}d}"
            mask = np.asarray(oDict["wheres"][key], dtype=bool)
            weight = np.asarray(oDict["weights"][key], dtype=np.float64)

            if mask.size != NOrbs or weight.size != NOrbs:
                raise ValueError(
                    f"Component {component} has invalid orbit arrays.")

            valid = (mask & np.isfinite(weight) & (weight > 0.0)
                & np.isfinite(rM) & np.isfinite(circularity))

            if not np.any(valid):
                raise RuntimeError(
                    f"Component {component} has no valid orbital weight.")

            total = float(np.sum(weight[valid]))
            component_orbit_weight[cc] = total
            component_orbit_fraction[cc, valid] = weight[valid]/total
            component_circularity[cc] = float(
                np.sum(weight[valid]*circularity[valid])/total)
            component_radius[cc] = float(
                np.sum(weight[valid]*rM[valid])/total)

    family_orders = []
    family_bounds = []
    row_start = 0

    for type_id, _, _, _ in families:
        family = np.flatnonzero(otypes == type_id)

        if family.size:
            local = np.lexsort((component_radius[family],
                -component_circularity[family]))
            family = family[local]

        family_orders.append(family)
        family_bounds.append((row_start, row_start+family.size))
        row_start += family.size

    order = np.concatenate(family_orders)

    if order.size != C or np.unique(order).size != C:
        raise RuntimeError("Component ordering is internally inconsistent.")

    component_mass = np.sum(arSOL, axis=(1, 2, 3))
    total_mass = float(np.sum(component_mass))

    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise RuntimeError("The fitted solution has no positive total mass.")

    circ_edges = None
    circ_centers = None
    n_box_bins = None

    if not binned:
        display_solution = arSOL[order]
        display_mass = component_mass[order]
        display_orbit_weight = component_orbit_weight[order]
        display_circularity = component_circularity[order]
        display_radius = component_radius[order]
        display_types = otypes[order]
        display_components = nzComp[order]
        display_family_bounds = family_bounds
        display_C = C

    else:
        # Keep the same circularity resolution: boxes cover half the range.
        n_box_bins = max(1, int(np.ceil(0.5*n_circ_bins)))
        tube_edges = np.linspace(-1.0, 1.0, n_circ_bins+1)
        box_edges = np.linspace(0.0, 1.0, n_box_bins+1)
        family_edges = (tube_edges, tube_edges, box_edges)
        family_nbins = (n_circ_bins, n_circ_bins, n_box_bins)

        circ_edges = tube_edges
        circ_centers = 0.5*(tube_edges[:-1]+tube_edges[1:])
        display_C = int(np.sum(family_nbins))

        display_solution = np.zeros(
            (display_C, nMetals, nAges, nAlphas), dtype=np.float64)
        display_mass = np.zeros(display_C, dtype=np.float64)
        display_orbit_weight = np.zeros(display_C, dtype=np.float64)
        display_circularity = np.zeros(display_C, dtype=np.float64)
        display_radius = np.full(display_C, np.nan, dtype=np.float64)
        display_types = np.empty(display_C, dtype=np.int64)
        display_components = np.full(display_C, -1, dtype=np.int64)

        display_family_bounds = []
        row_start = 0

        for ff, (type_id, _, circularity, _) in enumerate(families):
            edges = family_edges[ff]
            n_bins = family_nbins[ff]
            centers = 0.5*(edges[:-1]+edges[1:])
            rows = slice(row_start, row_start+n_bins)

            display_circularity[rows] = centers[::-1]
            display_types[rows] = type_id

            radius_num = np.zeros(n_bins, dtype=np.float64)
            radius_den = np.zeros(n_bins, dtype=np.float64)

            for cc in np.flatnonzero(otypes == type_id):
                orbit_fraction = component_orbit_fraction[cc]
                valid = ((orbit_fraction > 0.0)
                    & np.isfinite(circularity) & np.isfinite(rM))

                if type_id == 2:
                    valid &= circularity >= 0.0

                if not np.any(valid):
                    continue

                local_fraction = orbit_fraction[valid]
                local_sum = float(np.sum(local_fraction))

                if local_sum <= 0.0:
                    continue

                local_fraction /= local_sum
                bin_fraction = np.histogram(circularity[valid], bins=edges,
                    weights=local_fraction)[0]

                if not np.isclose(np.sum(bin_fraction), 1.0, rtol=1e-12,
                    atol=1e-12):
                    raise RuntimeError(
                        f"Component {nzComp[cc]} circularity binning does "
                        "not conserve its population.")

                for bb in np.flatnonzero(bin_fraction > 0.0):
                    rr = row_start+(n_bins-1-bb)
                    frac = float(bin_fraction[bb])
                    display_solution[rr] += frac*arSOL[cc]
                    display_orbit_weight[rr] += (
                        frac*component_orbit_weight[cc])

                orbit_bin = np.searchsorted(
                    edges, circularity[valid], side="right")-1
                orbit_bin = np.clip(orbit_bin, 0, n_bins-1)

                np.add.at(radius_num, orbit_bin,
                    local_fraction*rM[valid])
                np.add.at(radius_den, orbit_bin, local_fraction)

            radius_mean = np.divide(radius_num, radius_den,
                out=np.full(n_bins, np.nan), where=radius_den > 0.0)

            display_radius[rows] = radius_mean[::-1]
            display_family_bounds.append((row_start, row_start+n_bins))
            row_start += n_bins

        display_mass = np.sum(display_solution, axis=(1, 2, 3))
        binned_total = float(np.sum(display_solution))

        if not np.isclose(binned_total, total_mass, rtol=1e-12,
            atol=1e-12*max(1.0, total_mass)):
            raise RuntimeError(
                "Circularity binning does not conserve fitted mass.")

        print(f"SFH atlas: {C} components -> {n_circ_bins}, "
            f"{n_circ_bins}, {n_box_bins} family rows.")

    population_fraction = display_solution/total_mass
    family_bounds = display_family_bounds

    # Equal SSP-index coordinates remove irregular sampling-width bias.
    age_coord = np.arange(nAges, dtype=np.float64)
    metal_coord = np.arange(nMetals, dtype=np.float64)
    age_min, age_max = -0.5, nAges-0.5
    metal_min, metal_max = -0.5, nMetals-0.5
    age_width = age_max-age_min

    age_render = np.linspace(age_min, age_max, render_n_age)
    metal_render = np.linspace(metal_min, metal_max, render_n_metal)

    def _kernel(render, coord, sigma):
        """Return unit-integral Gaussian kernels in SSP-index space."""
        distance = render[:, None]-coord[None, :]
        kernel = np.exp(-0.5*(distance/sigma)**2)
        norm = np.sum(kernel, axis=0)
        valid = norm > 0.0
        kernel[:, valid] /= norm[valid][None, :]
        return kernel

    age_kernel = _kernel(age_render, age_coord, smoothing_age)
    metal_kernel = _kernel(metal_render, metal_coord, smoothing_metal)

    rendered_linear = np.zeros(
        (display_C, nAlphas, render_n_metal, render_n_age),
        dtype=np.float64)

    for cc in range(display_C):
        for aa in range(nAlphas):
            weights = population_fraction[cc, :, :, aa]
            density = rendered_linear[cc, aa]

            for mm, tt in zip(*np.nonzero(weights > 0.0)):
                kernel = np.outer(
                    metal_kernel[:, mm], age_kernel[:, tt])
                density += weights[mm, tt]*kernel

    positive = population_fraction[population_fraction > 0.0]

    if positive.size == 0:
        raise RuntimeError("No positive fitted population available to plot.")

    rendered_positive = rendered_linear[rendered_linear > 0.0]

    wmin = float(np.log10(np.min(positive)))
    wmax = float(np.log10(np.max(rendered_positive)))

    rendered = np.full_like(rendered_linear, wmin)
    visible = rendered_linear > 0.0
    rendered[visible] = np.maximum(np.log10(rendered_linear[visible]), wmin)

    print("SFH atlas: peak-preserving Gaussian SSP-index interpolation")
    print(f"SFH atlas smoothing: age={smoothing_age:.2f}, "
        f"metal={smoothing_metal:.2f} SSP")
    print(f"SFH atlas limits: {wmin:.2f} to {wmax:.2f}")

    young = uages <= 3.0
    young_mass = np.sum(arSOL[:, :, young, :], axis=(1, 2, 3))
    young_frac = np.divide(young_mass, component_mass,
        out=np.zeros_like(young_mass), where=component_mass > 0.0)

    print("\nYoung-component check")
    print(" comp   type       <R>     young frac")

    for cc in np.flatnonzero(young_frac > 1e-3):
        print(f"{nzComp[cc]:5d}  {otypes[cc]:5d}  "
            f"{component_radius[cc]:8.3f}  {young_frac[cc]:10.3e}")

    # Main layout: colour | circularity | population atlas.
    fig = plt.figure(figsize=np.asarray((12.0, 15.0))*0.8)
    gs = gridspec.GridSpec(1, 3, figure=fig,
        width_ratios=(0.18, 0.65, 8.0), wspace=0.035)

    cax = fig.add_subplot(gs[0, 0])
    ax_dyn = fig.add_subplot(gs[0, 1])
    ax_pop = fig.add_subplot(gs[0, 2])

    cmap_obj = colormaps[cmap].copy()
    cmap_obj.set_bad((0.0, 0.0, 0.0, 0.0))
    norm = mcolors.Normalize(vmin=wmin, vmax=wmax)

    for cc in range(display_C):
        y0, y1 = float(cc), float(cc+1)

        for aa in range(nAlphas):
            image = rendered[cc, aa]

            x0, x1 = aa*age_width, (aa+1)*age_width
            ax_pop.imshow(image, cmap=cmap_obj, norm=norm, origin="lower",
                interpolation="bilinear", aspect="auto",
                extent=(x0, x1, y1, y0), rasterized=True)

    ax_pop.set_facecolor("black")
    ax_pop.set_xlim(0.0, nAlphas*age_width)
    ax_pop.set_ylim(display_C, 0.0)
    ax_pop.set_yticks([])

    for aa, alpha in enumerate(ualphas):
        text = ax_pop.text((aa+0.5)/nAlphas, 1.012, rf"${alpha:.2f}$",
            ha="center", va="bottom", color=POT.pgreen,
            transform=ax_pop.transAxes, clip_on=False)
        text.set_path_effects([
            PathEffects.withStroke(linewidth=1.5, foreground="k")])

    text = ax_pop.text(-0.025, 1.012, r"$[\alpha/{\rm Fe}]=$",
        ha="left", va="bottom", color=POT.pgreen,
        transform=ax_pop.transAxes, clip_on=False)
    text.set_path_effects([
        PathEffects.withStroke(linewidth=1.5, foreground="k")])

    for aa in range(1, nAlphas):
        ax_pop.axvline(aa*age_width, color="black", lw=1.0)

    # Physical age labels are mapped onto the equal-SSP display coordinate.
    age_locator = mticker.MaxNLocator(nbins=4)
    age_values = age_locator.tick_values(uages[0], uages[-1])
    age_values = age_values[(age_values >= uages[0]) & (age_values <= uages[-1])]
    age_positions = np.interp(age_values, uages, age_coord)-age_min

    age_ticks, age_labels = [], []

    for aa in range(nAlphas):
        age_ticks.extend(aa*age_width+age_positions)
        age_labels.extend([f"{value:g}" for value in age_values])

    ax_pop.set_xticks(age_ticks)
    ax_pop.set_xticklabels(age_labels, fontsize=8)
    ax_pop.set_xlabel(r"$t\ [{\rm Gyr}]$")

    for cc in range(1, display_C):
        ax_pop.axhline(cc, color="0.35", lw=0.30, alpha=0.90, zorder=8)

    family_colors = ("tab:blue", "tab:orange", "tab:green")

    for start, stop in family_bounds:
        if start == 0 or stop <= start:
            continue

        for axis in (ax_dyn, ax_pop):
            axis.axhline(start, color="black", lw=0.9, zorder=10)

    row_centers = np.arange(display_C, dtype=np.float64)+0.5
    marker_weight = display_mass if binned else display_orbit_weight
    marker_total = float(np.sum(marker_weight))

    dynamical_mass_fraction = np.divide(marker_weight, marker_total,
        out=np.zeros(display_C), where=marker_total > 0.0)

    max_marker = float(np.max(marker_weight))
    mass_scale = np.divide(marker_weight, max_marker,
        out=np.zeros(display_C), where=max_marker > 0.0)
    marker_sizes = 5.0+75.0*mass_scale

    for ff, (type_id, _, _, _) in enumerate(families):
        rows = np.flatnonzero(
            (display_types == type_id) & (display_mass > 0.0))

        ax_dyn.scatter(display_circularity[rows], row_centers[rows],
            s=marker_sizes[rows], color=family_colors[ff],
            edgecolor="none", zorder=3)

    # Same horizontal axis for every family; boxes simply have fewer rows.
    ax_dyn.set_xlim(-1.05, 1.05)
    ax_dyn.set_ylim(display_C, 0.0)
    ax_dyn.set_xlabel(r"$\lambda$")
    ax_dyn.set_ylabel("")
    ax_dyn.set_yticks([])

    # Put each vertical family label at the upper-left of its family block.
    x0, x1 = ax_dyn.get_xlim()
    label_x = x0+0.07*(x1-x0)

    for ff, ((start, stop), (_, label, _, _)) in enumerate(
        zip(family_bounds, families)):

        if stop <= start:
            continue

        height = float(stop-start)
        y_pad = min(0.35, 0.10*height)

        text = ax_dyn.text(label_x, start+y_pad, label, color=family_colors[ff],
            fontsize=9, fontweight="bold", rotation=90.0, rotation_mode="anchor",
            ha="right", va="top", transform=ax_dyn.transData, clip_on=True,
            zorder=6)

        text.set_path_effects([
            PathEffects.withStroke(linewidth=1.25, foreground="k")])

    # One shared metallicity ruler describes the vertical coordinate inside
    # every miniature population plane.
    metal_locator = mticker.MaxNLocator(nbins=4)
    metal_values = metal_locator.tick_values(umetals[0], umetals[-1])
    metal_values = metal_values[
        (metal_values >= umetals[0]) & (metal_values <= umetals[-1])]

    # Include endpoints only when the locator does not already represent them.
    tolerance = 0.15*max(float(np.ptp(umetals)), 1e-12)

    for endpoint in (umetals[0], umetals[-1]):
        if (metal_values.size == 0
            or np.min(np.abs(metal_values-endpoint)) > tolerance):
            metal_values = np.append(metal_values, endpoint)

    metal_values = np.unique(metal_values)
    metal_positions = np.interp(metal_values, umetals, metal_coord)
    metal_positions = (
        metal_positions-metal_min)/(metal_max-metal_min)

    # Population-fraction colour scale at the far left.
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    mappable.set_array([])
    cb = plt.colorbar(mappable, cax=cax, orientation="vertical")

    cax.text(0.5, 0.5, r"$\log_{10}$ Population Fraction",
        va="center", ha="center", rotation=90.0, color=POT.pgreen,
        transform=cax.transAxes, path_effects=[
            PathEffects.withStroke(linewidth=1.5, foreground="k")])
    cax.text(0.47, 5e-3, POT.prec(1, wmin), va="bottom", ha="center",
        color="k", transform=cax.transAxes, rotation=90.0)
    cax.text(0.47, 1.0-5e-3, POT.prec(1, wmax), va="top", ha="center",
        color="w", transform=cax.transAxes, rotation=90.0)
    cb.set_ticks([])

    fig.subplots_adjust(left=0.045, right=0.91, bottom=0.07, top=0.92)

    # Show the metallicity scale beside every second SFH row.
    fig.canvas.draw()

    x_right = nAlphas*age_width
    p_right = ax_pop.transData.transform((x_right, 0.0))
    p_right = fig.transFigure.inverted().transform(p_right)

    pop_pos = ax_pop.get_position()
    row_height = pop_pos.height/display_C
    z_width = 0.018
    z_gap = 0.0002
    z_left = p_right[0]+z_gap-z_width

    metal_indices = np.unique(np.asarray(
        [0, nMetals//2, nMetals-1], dtype=np.int64))
    metal_values = umetals[metal_indices]
    metal_positions = metal_indices.astype(np.float64)

    labelled_rows = np.arange(0, display_C, 2, dtype=np.int64)

    for cc in labelled_rows:
        z_bottom = pop_pos.y1-(cc+1)*row_height
        ax_z = fig.add_axes([z_left, z_bottom, z_width, row_height],
            facecolor="none")

        ax_z.set_xlim(0.0, 1.0)
        ax_z.set_ylim(metal_min, metal_max)
        ax_z.set_xticks([])
        ax_z.set_yticks(metal_positions)
        ax_z.set_yticklabels(
            [f"{value:.1f}" for value in metal_values], fontsize=5.5)

        ax_z.yaxis.tick_right()
        ax_z.tick_params(axis="y", which="major", right=True, left=False,
            labelright=True, labelleft=False, direction="out", length=1.8,
            width=0.5, pad=1.0)

        for spine in ("left", "top", "bottom"):
            ax_z.spines[spine].set_visible(False)

        ax_z.spines["right"].set_linewidth(0.5)
        ax_z.spines["right"].set_color("0.5")
        ax_z.set_zorder(20)
    fig.text(pop_pos.x1+0.037,
        0.5*(pop_pos.y0+pop_pos.y1), r"$[Z/H]$", ha="center", va="center",
        rotation=270.0, fontsize=9)

    if save_path is not None:
        save_path = plp.Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, pad_inches=0.03)

    return {
        "figure": fig,
        "binned": binned,
        "bin_threshold": bin_threshold,
        "n_circularity_bins": n_circ_bins if binned else None,
        "n_box_circularity_bins": n_box_bins if binned else None,
        "circularity_edges": circ_edges,
        "circularity_centers": circ_centers,
        "order": order,
        "family_orders": family_orders,
        "family_bounds": family_bounds,
        "component_numbers": nzComp,
        "component_types": otypes,
        "component_circularity": component_circularity,
        "component_radius": component_radius,
        "component_coefficient_mass": component_mass,
        "component_dynamical_weight": component_orbit_weight,
        "display_solution": display_solution,
        "display_components": display_components,
        "display_types": display_types,
        "display_circularity": display_circularity,
        "display_radius": display_radius,
        "display_coefficient_mass": display_mass,
        "display_dynamical_weight": display_orbit_weight,
        "display_mass_fraction": dynamical_mass_fraction,
        "population_fraction": population_fraction,
        "rendered_population_fraction": rendered,
        "age_render": age_render,
        "metal_render": metal_render,
        "age_display_coordinate": age_coord,
        "metal_display_coordinate": metal_coord,
        "smoothing_age": smoothing_age,
        "smoothing_metal": smoothing_metal,
        "density_floor": density_floor,
        "wmin": wmin,
        "wmax": wmax,
    }

# ------------------------------------------------------------------------------

def plot_population_circularity_profiles(arSOL, umetals, uages, ualphas,
    nzComp, pred, oDict, otypes, rM, lZMSign, lXMSign, lLMSign,
    save_path=None, min_mass_fraction=0.0):
    """
    Plot population-weighted age, metallicity, and alpha enhancement against
    orbital circularity for z-tube, x-tube, and box components.

    Each fitted dynamical component contributes one point. Circularity is the
    orbit-weighted mean appropriate to that orbital family: lambda_z for
    z-tubes, lambda_x for x-tubes, and lambda_L for boxes. Population
    properties are weighted directly by the fitted SSP coefficients.

    Parameters
    ----------
    arSOL : ndarray
        Fitted SSP coefficients with shape
        ``(C, nMetals, nAges, nAlphas)``.
    umetals : ndarray
        SSP metallicities with shape ``(nMetals,)``.
    uages : ndarray
        SSP ages with shape ``(nAges,)``.
    ualphas : ndarray
        SSP alpha enhancements with shape ``(nAlphas,)``.
    nzComp : ndarray
        Original decomposition component numbers represented by ``arSOL``.
    pred : str
        Integer formatting specification used for decomposition keys.
    oDict : dict
        Dynamical decomposition dictionary containing ``wheres`` and
        ``weights``.
    otypes : ndarray
        Intrinsic component types: 0 for z-tube, 1 for x-tube, and 2 for
        boxes.
    rM : ndarray
        Intrinsic radius of every Schwarzschild orbit.
    lZMSign : ndarray
        Signed z-axis circularity of every Schwarzschild orbit.
    lXMSign : ndarray
        Signed x-axis circularity of every Schwarzschild orbit.
    lLMSign : ndarray
        Total-angular-momentum circularity of every Schwarzschild orbit.
    save_path : pathlib.Path or str, optional
        Output figure path.
    min_mass_fraction : float, optional
        Minimum fraction of the total fitted population mass required for a
        component to be plotted. Default is zero.

    Returns
    -------
    out : dict
        Computed component circularities, radii, masses, population-weighted
        properties, masks, and figure.

    Raises
    ------
    ValueError
        If supplied arrays have inconsistent dimensions or
        ``min_mass_fraction`` is invalid.
    RuntimeError
        If orbital types are invalid or no valid fitted components remain.

    Examples
    --------
    >>> out = plot_population_circularity_profiles(
    ...     arSOL, umetals, uages, ualphas, nzComp, pred, oDict, otypes,
    ...     rM, lZMSign, lXMSign, lLMSign,
    ...     save_path="population_circularity_profiles.png")
    """
    arSOL = np.asarray(arSOL, dtype=np.float64)
    umetals = np.asarray(umetals, dtype=np.float64).ravel(order="C")
    uages = np.asarray(uages, dtype=np.float64).ravel(order="C")
    ualphas = np.asarray(ualphas, dtype=np.float64).ravel(order="C")
    nzComp = np.asarray(nzComp, dtype=np.int64).ravel(order="C")
    otypes = np.asarray(otypes, dtype=np.int64).ravel(order="C")
    rM = np.asarray(rM, dtype=np.float64).ravel(order="C")
    lZMSign = np.asarray(lZMSign, dtype=np.float64).ravel(order="C")
    lXMSign = np.asarray(lXMSign, dtype=np.float64).ravel(order="C")
    lLMSign = np.asarray(lLMSign, dtype=np.float64).ravel(order="C")
    min_mass_fraction = float(min_mass_fraction)

    if arSOL.ndim != 4:
        raise ValueError(
            "arSOL must have shape (C, nMetals, nAges, nAlphas).")

    C, nMetals, nAges, nAlphas = map(int, arSOL.shape)
    NOrbs = int(rM.size)

    if nzComp.size != C or otypes.size != C:
        raise ValueError(
            "arSOL, nzComp, and otypes have inconsistent component counts.")
    if umetals.size != nMetals:
        raise ValueError("umetals is inconsistent with arSOL.")
    if uages.size != nAges:
        raise ValueError("uages is inconsistent with arSOL.")
    if ualphas.size != nAlphas:
        raise ValueError("ualphas is inconsistent with arSOL.")
    if min_mass_fraction < 0.0 or not np.isfinite(min_mass_fraction):
        raise ValueError("min_mass_fraction must be finite and nonnegative.")

    for name, values in (("lZMSign", lZMSign), ("lXMSign", lXMSign),
        ("lLMSign", lLMSign)):
        if values.size != NOrbs:
            raise ValueError(f"{name} has {values.size} entries; expected "
                f"{NOrbs}.")

    if not np.all(np.isin(otypes, (0, 1, 2))):
        raise RuntimeError(
            f"Invalid intrinsic component types: {np.unique(otypes)}.")

    families = ((0, r"$z$-tube", lZMSign, r"$\lambda_z$"),
        (1, r"$x$-tube", lXMSign, r"$\lambda_x$"),
        (2, "box", lLMSign, r"$\lambda_L$"))

    component_circularity = np.full(C, np.nan, dtype=np.float64)
    component_radius = np.full(C, np.nan, dtype=np.float64)
    component_orbit_weight = np.zeros(C, dtype=np.float64)

    for type_id, _, circularity, _ in families:
        for cc, component in enumerate(nzComp):
            if otypes[cc] != type_id:
                continue

            key = f"{component:{pred}d}"
            mask = np.asarray(oDict["wheres"][key], dtype=bool)
            weight = np.asarray(oDict["weights"][key], dtype=np.float64)

            if mask.size != NOrbs or weight.size != NOrbs:
                raise ValueError(f"Component {component} orbit arrays have "
                    "incorrect dimensions.")

            valid = mask & np.isfinite(weight) & (weight > 0.0)
            valid &= np.isfinite(rM) & np.isfinite(circularity)

            if not np.any(valid):
                continue

            total_weight = float(np.sum(weight[valid]))
            component_orbit_weight[cc] = total_weight
            component_circularity[cc] = float(
                np.sum(weight[valid]*circularity[valid])/total_weight)
            component_radius[cc] = float(
                np.sum(weight[valid]*rM[valid])/total_weight)

    component_mass = np.sum(arSOL, axis=(1, 2, 3))
    total_mass = float(np.sum(component_mass))

    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise RuntimeError("The fitted solution has no positive total mass.")

    mass_fraction = component_mass/total_mass

    zz, tt, aa = np.meshgrid(
        umetals, uages, ualphas, indexing="ij")

    mean_metal = np.divide(
        np.sum(arSOL*zz[None, :, :, :], axis=(1, 2, 3)),
        component_mass, out=np.full(C, np.nan, dtype=np.float64),
        where=component_mass > 0.0)

    mean_age = np.divide(
        np.sum(arSOL*tt[None, :, :, :], axis=(1, 2, 3)),
        component_mass, out=np.full(C, np.nan, dtype=np.float64),
        where=component_mass > 0.0)

    mean_alpha = np.divide(
        np.sum(arSOL*aa[None, :, :, :], axis=(1, 2, 3)),
        component_mass, out=np.full(C, np.nan, dtype=np.float64),
        where=component_mass > 0.0)

    valid_component = (np.isfinite(component_circularity)
        & np.isfinite(mean_age) & np.isfinite(mean_metal)
        & np.isfinite(mean_alpha) & (component_mass > 0.0)
        & (mass_fraction >= min_mass_fraction))

    if not np.any(valid_component):
        raise RuntimeError("No valid fitted components remain to plot.")

    max_mass = float(np.max(component_mass[valid_component]))
    marker_scale = np.divide(component_mass, max_mass,
        out=np.zeros(C, dtype=np.float64), where=max_mass > 0.0)
    marker_size = 10.0+90.0*np.sqrt(marker_scale)

    fig, axes = plt.subplots(3, 3, figsize=(12.0, 9.0), sharex="col")
    family_colors = ("tab:blue", "tab:orange", "tab:green")

    properties = (
        (mean_age, r"$\langle t\rangle\ [{\rm Gyr}]$"),
        (mean_metal, r"$\langle[Z/H]\rangle$"),
        (mean_alpha, r"$\langle[\alpha/{\rm Fe}]\rangle$"),
    )

    for ff, (type_id, label, _, lambda_label) in enumerate(families):
        family = valid_component & (otypes == type_id)
        inds = np.flatnonzero(family)

        if inds.size:
            order = np.argsort(component_circularity[inds])
            inds = inds[order]

        for rr, (values, ylabel) in enumerate(properties):
            ax = axes[rr, ff]

            if inds.size:
                ax.scatter(component_circularity[inds], values[inds],
                    s=marker_size[inds], color=family_colors[ff],
                    edgecolor="none", alpha=0.8, zorder=3)

                if inds.size > 1:
                    ax.plot(component_circularity[inds], values[inds],
                        color=family_colors[ff], lw=0.7, alpha=0.35,
                        zorder=2)

            ax.axvline(0.0, color="0.5", lw=0.6, linestyle=":")
            ax.set_xlim(-1.05, 1.05)

            if ff == 0:
                ax.set_ylabel(ylabel)

            if rr == 0:
                ax.set_title(label, color=family_colors[ff],
                    fontweight="bold")

            if rr == 2:
                ax.set_xlabel(lambda_label)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.075, top=0.95,
        hspace=0.12, wspace=0.18)

    if save_path is not None:
        save_path = plp.Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
            pad_inches=0.03)

    return {
        "figure": fig,
        "component_numbers": nzComp,
        "component_types": otypes,
        "component_circularity": component_circularity,
        "component_radius": component_radius,
        "component_orbit_weight": component_orbit_weight,
        "component_mass": component_mass,
        "component_mass_fraction": mass_fraction,
        "mean_age": mean_age,
        "mean_metallicity": mean_metal,
        "mean_alpha": mean_alpha,
        "valid_component": valid_component,
    }

# ------------------------------------------------------------------------------

def plot_population_radial_profiles(arSOL, umetals, uages, ualphas, intData,
    cRadius, otypes, dataMax, save_path=None):
    """
    Plot intrinsic cylindrical radial profiles of the fitted stellar
    populations for the three orbital families.

    The complete fitted SSP distribution of each dynamical component is
    projected into intrinsic cylindrical-radius bins according to that
    component's intrinsic fitted-mass distribution. Components are then
    combined separately for z-tubes, x-tubes, and box orbits before computing
    population-weighted age, metallicity, and alpha enhancement.

    Parameters
    ----------
    arSOL : ndarray
        Fitted SSP coefficients with shape
        ``(C, nMetals, nAges, nAlphas)``.
    umetals : ndarray
        SSP metallicities with shape ``(nMetals,)``.
    uages : ndarray
        SSP ages with shape ``(nAges,)``.
    ualphas : ndarray
        SSP alpha enhancements with shape ``(nAlphas,)``.
    intData : ndarray
        Intrinsic component data with shape ``(18, C, nIntrinsic)``.
        Index 1 is fitted mass, index 3 is intrinsic X, and index 4 is
        intrinsic Y.
    cRadius : ndarray
        Cylindrical radial-bin coordinates constructed by ``loadCubeFit``.
        These are treated in the same way as the radial coordinates used by
        the existing intrinsic-profile machinery.
    otypes : ndarray
        Intrinsic component types: 0 for z-tubes, 1 for x-tubes, and 2 for
        box orbits.
    save_path : pathlib.Path or str, optional
        Output figure path.

    Returns
    -------
    out : dict
        Figure, radial coordinates, family-resolved SSP distributions,
        population masses, and radial population properties.

    Raises
    ------
    ValueError
        If supplied arrays have inconsistent dimensions.
    RuntimeError
        If no positive fitted population or intrinsic radial mass is
        available.

    Examples
    --------
    >>> out = plot_population_radial_profiles(
    ...     arSOL, umetals, uages, ualphas, intData, cRadius, otypes,
    ...     save_path="population_radial_profiles.png")
    """
    arSOL = np.asarray(arSOL, dtype=np.float64)
    umetals = np.asarray(umetals, dtype=np.float64).ravel(order="C")
    uages = np.asarray(uages, dtype=np.float64).ravel(order="C")
    ualphas = np.asarray(ualphas, dtype=np.float64).ravel(order="C")
    cRadius = np.asarray(cRadius, dtype=np.float64).ravel(order="C")
    otypes = np.asarray(otypes, dtype=np.int64).ravel(order="C")
    intData = np.ma.asarray(intData, dtype=np.float64)
    dataMax = float(np.nanmax(np.asarray(dataMax, dtype=np.float64)))

    if arSOL.ndim != 4:
        raise ValueError(
            "arSOL must have shape (C, nMetals, nAges, nAlphas).")

    C, nMetals, nAges, nAlphas = map(int, arSOL.shape)

    if umetals.size != nMetals:
        raise ValueError("umetals is inconsistent with arSOL.")
    if uages.size != nAges:
        raise ValueError("uages is inconsistent with arSOL.")
    if ualphas.size != nAlphas:
        raise ValueError("ualphas is inconsistent with arSOL.")
    if otypes.size != C:
        raise ValueError("otypes is inconsistent with arSOL.")
    if intData.ndim != 3 or intData.shape[0] < 5:
        raise ValueError("intData must have shape (>=5, C, nIntrinsic).")
    if intData.shape[1] != C:
        raise ValueError("intData component dimension is inconsistent "
            "with arSOL.")
    if cRadius.size < 1:
        raise ValueError("cRadius is empty.")
    if not np.all(np.isfinite(cRadius)):
        raise ValueError("cRadius contains non-finite values.")
    if np.any(np.diff(cRadius) <= 0.0):
        raise ValueError("cRadius must be strictly increasing.")
    if not np.all(np.isin(otypes, (0, 1, 2))):
        raise ValueError(
            f"Invalid intrinsic orbital types: {np.unique(otypes)}.")

    component_mass = np.sum(arSOL, axis=(1, 2, 3))
    total_population_mass = float(np.sum(component_mass))

    if not np.isfinite(total_population_mass) or total_population_mass <= 0.0:
        raise RuntimeError("The fitted solution has no positive population "
            "mass.")

    # Match the existing broadBetaCompsCyl convention: cRadius gives the
    # lower radial coordinates and one open outer edge catches all remaining
    # intrinsic cells.
    radial_edges = np.insert(cRadius, 0, 0.0)
    nRad = int(cRadius.size)
    radial_coordinates = np.sqrt(radial_edges[:-1]*radial_edges[1:])
    radial_coordinates[0] = cRadius[0]

    XX = np.ma.asarray(intData[3], dtype=np.float64)
    YY = np.ma.asarray(intData[4], dtype=np.float64)
    fitMass = np.ma.asarray(intData[1], dtype=np.float64)
    intrinsic_radius = np.ma.sqrt(XX*XX+YY*YY)

    component_radial_mass = np.zeros((C, nRad), dtype=np.float64)

    for cc in range(C):
        radius = np.ma.asarray(intrinsic_radius[cc]).filled(np.nan)
        mass = np.ma.asarray(fitMass[cc]).filled(0.0)

        valid = np.isfinite(radius) & np.isfinite(mass) & (mass > 0.0)

        if not np.any(valid):
            continue

        radius_valid = radius[valid]
        mass_valid = mass[valid]

        for rr in range(nRad):
            if rr == 0:
                wss = ((radius_valid >= radial_edges[rr])
                    & (radius_valid <= radial_edges[rr+1]))
            else:
                wss = ((radius_valid > radial_edges[rr])
                    & (radius_valid <= radial_edges[rr+1]))

            if np.any(wss):
                component_radial_mass[cc, rr] = np.sum(mass_valid[wss])

        radial_total = float(np.sum(component_radial_mass[cc]))

    # ------------------------------------------------------------------
    # Component stellar-population properties.
    #
    # arSOL determines the mean population carried by each fitted dynamical
    # component. The absolute coefficient normalization is deliberately
    # removed here; intrinsic radial weighting is supplied by fitMass below,
    # exactly analogous to the aperMass weighting used by the 2-D maps.
    # ------------------------------------------------------------------
    component_mass = np.sum(arSOL, axis=(1, 2, 3))

    zz, tt, aa = np.meshgrid(
        umetals, uages, ualphas, indexing="ij")

    component_age = np.divide(
        np.sum(arSOL*tt[None, :, :, :], axis=(1, 2, 3)),
        component_mass,
        out=np.full(C, np.nan, dtype=np.float64),
        where=component_mass > 0.0)

    component_metal = np.divide(
        np.sum(arSOL*zz[None, :, :, :], axis=(1, 2, 3)),
        component_mass,
        out=np.full(C, np.nan, dtype=np.float64),
        where=component_mass > 0.0)

    component_alpha = np.divide(
        np.sum(arSOL*aa[None, :, :, :], axis=(1, 2, 3)),
        component_mass,
        out=np.full(C, np.nan, dtype=np.float64),
        where=component_mass > 0.0)

    valid_component = ((component_mass > 0.0)
        & np.isfinite(component_age)
        & np.isfinite(component_metal)
        & np.isfinite(component_alpha)
        & (np.sum(component_radial_mass, axis=1) > 0.0))

    if not np.any(valid_component):
        raise RuntimeError("No fitted component has positive intrinsic radial "
            "mass.")

    families = (
        (0, r"$z$-tube", "tab:blue"),
        (1, r"$x$-tube", "tab:orange"),
        (2, "Box orbits", "tab:green"),
    )

    nFamilies = len(families)

    family_radial_mass = np.zeros((nFamilies, nRad), dtype=np.float64)

    mean_age = np.full(
        (nFamilies, nRad), np.nan, dtype=np.float64)
    mean_metal = np.full(
        (nFamilies, nRad), np.nan, dtype=np.float64)
    mean_alpha = np.full(
        (nFamilies, nRad), np.nan, dtype=np.float64)

    sigma_age = np.full(
        (nFamilies, nRad), np.nan, dtype=np.float64)
    sigma_metal = np.full(
        (nFamilies, nRad), np.nan, dtype=np.float64)
    sigma_alpha = np.full(
        (nFamilies, nRad), np.nan, dtype=np.float64)

    component_properties = (component_age, component_metal, component_alpha)
    family_means = (mean_age, mean_metal, mean_alpha)
    family_sigmas = (sigma_age, sigma_metal, sigma_alpha)

    # ------------------------------------------------------------------
    # Intrinsic dynamical-mass weighting.
    #
    # At each radius the population property of an orbital family is the
    # fitMass-weighted mean of the fitted population properties of its
    # constituent dynamical components.
    # ------------------------------------------------------------------
    for ff, (type_id, _, _) in enumerate(families):
        family = valid_component & (otypes == type_id)

        if not np.any(family):
            continue

        weights = component_radial_mass[family]
        family_radial_mass[ff] = np.sum(weights, axis=0)

        for prop, mean, sigma in zip(
            component_properties, family_means, family_sigmas):

            numerator = np.sum(weights*prop[family, None], axis=0)

            mean[ff] = np.divide(numerator, family_radial_mass[ff],
                out=np.full(nRad, np.nan, dtype=np.float64),
                where=family_radial_mass[ff] > 0.0)

            variance = np.sum(weights*(prop[family, None]-mean[ff, None, :])**2,
                axis=0)

            sigma[ff] = np.sqrt(np.divide(variance, family_radial_mass[ff],
                out=np.full(nRad, np.nan, dtype=np.float64),
                where=family_radial_mass[ff] > 0.0))

    total_intrinsic_mass = float(np.sum(component_radial_mass))
    family_intrinsic_mass = float(np.sum(family_radial_mass))

    if not np.isclose(family_intrinsic_mass, total_intrinsic_mass,
        rtol=1e-12, atol=1e-12*max(1.0, total_intrinsic_mass)):
        raise RuntimeError("Orbital-family radial binning does not conserve "
            "intrinsic dynamical mass.")

    family_mass_fraction = np.divide(family_radial_mass,
        np.sum(family_radial_mass, axis=0)[None, :],
        out=np.zeros_like(family_radial_mass),
        where=np.sum(family_radial_mass, axis=0)[None, :] > 0.0)

    print("Population radial-profile dynamical-mass conservation: "
        f"{family_intrinsic_mass/total_intrinsic_mass:.16f}")

    # Plot at the radial-bin coordinates already constructed by loadCubeFit.
    # The same x-coordinate is used for all three properties.
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.0), sharex=True)

    properties = (
        (mean_age, sigma_age, r"$\langle t\rangle\ [{\rm Gyr}]$"),
        (mean_metal, sigma_metal, r"$\langle[Z/H]\rangle$"),
        (mean_alpha, sigma_alpha, r"$\langle[\alpha/{\rm Fe}]\rangle$"),
    )

    for pp, (values, sigma, ylabel) in enumerate(properties):
        ax = axes[pp]

        for ff, (_, label, color) in enumerate(families):
            valid = (np.isfinite(values[ff]) & np.isfinite(sigma[ff])
                & (family_radial_mass[ff] > 0.0))

            if not np.any(valid):
                continue

            radius = np.log10(radial_coordinates[valid])
            mean = values[ff, valid]
            std = sigma[ff, valid]

            ax.fill_between(radius, mean-std, mean+std, color=color,
                alpha=0.20, linewidth=0.0)

            ax.plot(radius, mean, color=color, lw=1.5, marker="o", ms=3.5,
                label=label)

        ax.axvline(np.log10(dataMax), color="k", ls="--", lw=1.0)
        ax.set_ylabel(ylabel)

        if pp < 2:
            ax.tick_params(axis="x", which="both", labelbottom=False)

    axes[-1].set_xlabel(r"$\log_{10}(R_{\rm cyl}\ [{\rm arcsec}])$")
    axes[0].legend(frameon=False, loc="best")

    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.09, top=0.98,
        hspace=0.0)

    if save_path is not None:
        save_path = plp.Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
            pad_inches=0.03)

    return {
        "figure": fig,
        "radial_coordinates": radial_coordinates,
        "radial_edges": radial_edges,
        "component_radial_mass": component_radial_mass,
        "family_radial_mass": family_radial_mass,
        "family_mass_fraction": family_mass_fraction,
        "component_mass": component_mass,
        "component_age": component_age,
        "component_metallicity": component_metal,
        "component_alpha": component_alpha,
        "mean_age": mean_age,
        "mean_metallicity": mean_metal,
        "mean_alpha": mean_alpha,
        "sigma_age": sigma_age,
        "sigma_metallicity": sigma_metal,
        "sigma_alpha": sigma_alpha,
        "valid_component": valid_component,
        "intrinsic_mass": total_intrinsic_mass,
    }

# ------------------------------------------------------------------------------

def plot_x_global_projections(h5_path: str, save_path=None,
    compare_dset="/X_global_pure_kkt", cmap="inferno", log_floor=1e-6,
    show=False):
    """
    Plot physical population projections directly from ``/X_global``.

    The final physical ``(C, P)`` solution is projected into global SSP and
    component-population spaces without requiring ``/ModelCube`` or reading
    ``/HyperCube/models``.

    If ``compare_dset`` exists, the comparison solution is analysed against
    ``/X_global``. This is intended primarily for comparing the stored raw
    zero-regularisation KKT solution with the accepted minimum-L2 solution.

    Parameters
    ----------
    h5_path : str
        CubeFit HDF5 file containing ``/X_global`` and SSP coordinates.
    save_path : str or pathlib.Path, optional
        Main figure output path. The comparison figure uses the same stem with
        ``_comparison`` appended. Default is None.
    compare_dset : str or None, optional
        HDF5 dataset to compare with ``/X_global``. Default is
        ``"/X_global_pure_kkt"``. Missing datasets are silently ignored.
    cmap : str, optional
        Matplotlib colormap. Default is ``"inferno"``.
    log_floor : float, optional
        Smallest displayed fraction relative to each projection group's
        maximum positive bin. Default is ``1e-6``.
    show : bool, optional
        Display figures interactively. Default is False.

    Returns
    -------
    out : dict
        Final-solution projections, component properties, and comparison
        diagnostics when ``compare_dset`` is available.

    Raises
    ------
    RuntimeError
        If required HDF5 datasets are absent or the solution has zero mass.
    ValueError
        If solution or SSP dimensions are inconsistent.

    Examples
    --------
    >>> out = plot_x_global_projections(
    ...     "hypercube_109_00.h5",
    ...     save_path="x_global_projections.png")
    """
    from CubeFit.hdf5_manager import open_h5

    log_floor = float(log_floor)
    if not 0.0 < log_floor < 1.0:
        raise ValueError("log_floor must lie strictly between zero and one.")

    required = ("/X_global", "/SSPMetals", "/SSPAges", "/SSPAlphas")

    with open_h5(h5_path, role="reader", swmr=True) as f:
        missing = [name for name in required if name not in f]
        if missing:
            raise RuntimeError(f"Missing required datasets: {missing}.")

        X = np.asarray(f["/X_global"][...], dtype=np.float64)
        metals = np.asarray(
            f["/SSPMetals"][...], dtype=np.float64).ravel(order="C")
        ages = np.asarray(
            f["/SSPAges"][...], dtype=np.float64).ravel(order="C")
        alphas = np.asarray(
            f["/SSPAlphas"][...], dtype=np.float64).ravel(order="C")

        X_compare = None
        if compare_dset is not None and compare_dset in f:
            X_compare = np.asarray(f[compare_dset][...], dtype=np.float64)

    P = int(metals.size*ages.size*alphas.size)

    def _physical_solution(values, name):
        values = np.asarray(values, dtype=np.float64)

        if values.ndim == 1:
            if values.size % P != 0:
                raise ValueError(
                    f"{name} size {values.size} is incompatible with P={P}.")
            values = values.reshape(values.size//P, P)
        elif values.ndim != 2:
            raise ValueError(f"{name} must have shape (C, P) or (C*P,).")

        if values.shape[1] != P:
            raise ValueError(
                f"{name} P={values.shape[1]}; SSP grid requires P={P}.")
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite values.")
        if np.any(values < 0.0):
            raise ValueError(f"{name} contains negative coefficients.")

        return values

    X = _physical_solution(X, "/X_global")
    C = int(X.shape[0])
    pop_shape = (metals.size, ages.size, alphas.size)

    if X_compare is not None:
        X_compare = _physical_solution(X_compare, compare_dset)
        if X_compare.shape != X.shape:
            raise ValueError(
                f"{compare_dset} shape {X_compare.shape}; expected {X.shape}.")

    def _project(values):
        solution = values.reshape((C,)+pop_shape, order="C")
        total = float(np.sum(solution))

        if not np.isfinite(total) or total <= 0.0:
            raise RuntimeError("Population solution has no positive mass.")

        frac = solution/total
        age_metal = np.sum(frac, axis=(0, 3))
        age_alpha = np.sum(frac, axis=(0, 1))
        metal_alpha = np.sum(frac, axis=(0, 2))
        age_dist = np.sum(frac, axis=(0, 1, 3))
        metal_dist = np.sum(frac, axis=(0, 2, 3))
        alpha_dist = np.sum(frac, axis=(0, 1, 2))
        comp_age = np.sum(frac, axis=(1, 3))
        comp_metal = np.sum(frac, axis=(2, 3))
        comp_alpha = np.sum(frac, axis=(1, 2))
        comp_mass = np.sum(frac, axis=(1, 2, 3))

        return {
            "solution": solution,
            "total_mass": total,
            "fraction": frac,
            "age_metallicity": age_metal,
            "age_alpha": age_alpha,
            "metallicity_alpha": metal_alpha,
            "age_distribution": age_dist,
            "metallicity_distribution": metal_dist,
            "alpha_distribution": alpha_dist,
            "component_age": comp_age,
            "component_metallicity": comp_metal,
            "component_alpha": comp_alpha,
            "component_mass_fraction": comp_mass,
        }

    final = _project(X)

    zz, tt, aa = np.meshgrid(metals, ages, alphas, indexing="ij")
    arSOL = final["solution"]
    component_mass = np.sum(arSOL, axis=(1, 2, 3))

    mean_age = np.divide(
        np.sum(arSOL*tt[None, :, :, :], axis=(1, 2, 3)), component_mass,
        out=np.full(C, np.nan, dtype=np.float64), where=component_mass > 0.0)
    mean_metal = np.divide(
        np.sum(arSOL*zz[None, :, :, :], axis=(1, 2, 3)), component_mass,
        out=np.full(C, np.nan, dtype=np.float64), where=component_mass > 0.0)
    mean_alpha = np.divide(
        np.sum(arSOL*aa[None, :, :, :], axis=(1, 2, 3)), component_mass,
        out=np.full(C, np.nan, dtype=np.float64), where=component_mass > 0.0)

    def _edges(values):
        values = np.asarray(values, dtype=np.float64)
        if values.size == 1:
            return np.array(
                [values[0]-0.5, values[0]+0.5], dtype=np.float64)

        edges = np.empty(values.size+1, dtype=np.float64)
        edges[1:-1] = 0.5*(values[:-1]+values[1:])
        edges[0] = values[0]-0.5*(values[1]-values[0])
        edges[-1] = values[-1]+0.5*(values[-1]-values[-2])
        return edges

    def _log_norm(arrays):
        positive = np.concatenate([
            value[value > 0.0].ravel() for value in arrays
            if np.any(value > 0.0)])

        if positive.size == 0:
            raise RuntimeError("No positive projected population mass exists.")

        vmax = float(np.max(positive))
        vmin = max(vmax*log_floor, float(np.min(positive)))
        return mcolors.LogNorm(vmin=vmin, vmax=vmax)

    age_edges = _edges(ages)
    metal_edges = _edges(metals)
    alpha_edges = _edges(alphas)
    comp_edges = np.arange(C+1, dtype=np.float64)-0.5

    # SSP and component projections deliberately use independent scales.
    ssp_norm = _log_norm((
        final["age_metallicity"], final["age_alpha"],
        final["metallicity_alpha"]))
    comp_norm = _log_norm((
        final["component_age"], final["component_metallicity"],
        final["component_alpha"]))

    fig = plt.figure(figsize=(13.0, 10.0))
    gs = fig.add_gridspec(3, 3, height_ratios=(1.0, 1.0, 0.72),
        hspace=0.32, wspace=0.30)

    ax_am = fig.add_subplot(gs[0, 0])
    ax_aa = fig.add_subplot(gs[0, 1])
    ax_za = fig.add_subplot(gs[0, 2])
    ax_ca = fig.add_subplot(gs[1, 0])
    ax_cz = fig.add_subplot(gs[1, 1])
    ax_prop = fig.add_subplot(gs[1, 2])
    ax_age = fig.add_subplot(gs[2, :])

    mesh_ssp = ax_am.pcolormesh(
        age_edges, metal_edges, final["age_metallicity"], cmap=cmap,
        norm=ssp_norm, shading="flat")
    ax_am.set_xlabel(r"Age [Gyr]")
    ax_am.set_ylabel(r"$[Z/H]$")
    ax_am.set_title(r"Age--metallicity")

    ax_aa.pcolormesh(
        age_edges, alpha_edges, final["age_alpha"].T, cmap=cmap,
        norm=ssp_norm, shading="flat")
    ax_aa.set_xlabel(r"Age [Gyr]")
    ax_aa.set_ylabel(r"$[\alpha/{\rm Fe}]$")
    ax_aa.set_title(r"Age--$\alpha$")

    ax_za.pcolormesh(
        metal_edges, alpha_edges, final["metallicity_alpha"].T, cmap=cmap,
        norm=ssp_norm, shading="flat")
    ax_za.set_xlabel(r"$[Z/H]$")
    ax_za.set_ylabel(r"$[\alpha/{\rm Fe}]$")
    ax_za.set_title(r"Metallicity--$\alpha$")

    mesh_comp = ax_ca.pcolormesh(
        age_edges, comp_edges, final["component_age"], cmap=cmap,
        norm=comp_norm, shading="flat")
    ax_ca.set_xlabel(r"Age [Gyr]")
    ax_ca.set_ylabel("Component")
    ax_ca.set_title("Component--age")

    ax_cz.pcolormesh(
        metal_edges, comp_edges, final["component_metallicity"], cmap=cmap,
        norm=comp_norm, shading="flat")
    ax_cz.set_xlabel(r"$[Z/H]$")
    ax_cz.set_ylabel("Component")
    ax_cz.set_title("Component--metallicity")

    valid = component_mass > 0.0
    size = np.zeros(C, dtype=np.float64)

    if np.any(valid):
        size[valid] = 15.0+135.0*np.sqrt(
            component_mass[valid]/np.max(component_mass[valid]))

    scatter = ax_prop.scatter(
        mean_age[valid], mean_metal[valid], c=mean_alpha[valid],
        s=size[valid], cmap=cmap, edgecolor="none", alpha=0.8)
    ax_prop.set_xlabel(r"$\langle t\rangle$ [Gyr]")
    ax_prop.set_ylabel(r"$\langle[Z/H]\rangle$")
    ax_prop.set_title("Component population means")

    cbar_prop = fig.colorbar(scatter, ax=ax_prop, pad=0.02)
    cbar_prop.set_label(r"$\langle[\alpha/{\rm Fe}]\rangle$")

    ax_age.stairs(
        final["age_distribution"], age_edges, fill=True, alpha=0.35)
    ax_age.plot(
        ages, final["age_distribution"], marker="o", lw=1.0,
        label="minimum-L2")

    if X_compare is not None:
        raw = _project(X_compare)
        ax_age.plot(
            ages, raw["age_distribution"], marker="s", lw=1.0,
            linestyle="--", label="pure KKT")
        ax_age.legend(frameon=False)
    else:
        raw = None

    ax_age.set_xlabel(r"Age [Gyr]")
    ax_age.set_ylabel("Global coefficient fraction")
    ax_age.set_title("Global star-formation history")
    ax_age.set_xlim(age_edges[0], age_edges[-1])

    # Each heatmap row gets its own one-row colourbar.
    cbar_ssp = fig.colorbar(
        mesh_ssp, ax=(ax_am, ax_aa, ax_za), pad=0.015, fraction=0.025)
    cbar_ssp.set_label("Global SSP coefficient fraction")

    cbar_comp = fig.colorbar(
        mesh_comp, ax=(ax_ca, ax_cz), pad=0.015, fraction=0.025)
    cbar_comp.set_label("Component--SSP coefficient fraction")

    fig.suptitle(
        f"/X_global physical population projections: C={C}, P={P}",
        fontsize=12, y=0.995)

    comparison = None
    comparison_figure = None

    if raw is not None:
        delta = X-X_compare
        norm_final = float(np.linalg.norm(X))
        norm_raw = float(np.linalg.norm(X_compare))
        delta_l2 = float(np.linalg.norm(delta))
        delta_l1 = float(np.sum(np.abs(delta)))

        rel_l2 = delta_l2/max(norm_raw, 1e-300)
        rel_l1 = delta_l1/max(float(np.sum(np.abs(X_compare))), 1e-300)
        cosine = float(np.sum(X*X_compare))/max(
            norm_final*norm_raw, 1e-300)

        raw_nz = int(np.count_nonzero(X_compare > 0.0))
        final_nz = int(np.count_nonzero(X > 0.0))

        age_delta = (final["age_distribution"]
            -raw["age_distribution"])
        metal_delta = (final["metallicity_distribution"]
            -raw["metallicity_distribution"])
        alpha_delta = (final["alpha_distribution"]
            -raw["alpha_distribution"])

        delta_am = (final["age_metallicity"]
            -raw["age_metallicity"])
        delta_aa = final["age_alpha"]-raw["age_alpha"]
        delta_za = (final["metallicity_alpha"]
            -raw["metallicity_alpha"])

        comp_delta = (final["component_mass_fraction"]
            -raw["component_mass_fraction"])
        comp_delta_l2 = np.linalg.norm(delta, axis=1)
        raw_comp_l2 = np.linalg.norm(X_compare, axis=1)
        final_comp_l2 = np.linalg.norm(X, axis=1)

        comp_cosine = np.divide(
            np.sum(X*X_compare, axis=1), raw_comp_l2*final_comp_l2,
            out=np.full(C, np.nan, dtype=np.float64),
            where=(raw_comp_l2 > 0.0) & (final_comp_l2 > 0.0))

        # Compare population means within each physical component.
        def _component_mean(projected, key, coords):
            weights = projected[key]
            mass = projected["component_mass_fraction"]

            return np.divide(
                weights@coords, mass,
                out=np.full(C, np.nan, dtype=np.float64),
                where=mass > 0.0)

        raw_mean_age = _component_mean(
            raw, "component_age", ages)
        raw_mean_metal = _component_mean(
            raw, "component_metallicity", metals)
        raw_mean_alpha = _component_mean(
            raw, "component_alpha", alphas)

        comp_mean_age_delta = mean_age-raw_mean_age
        comp_mean_metal_delta = mean_metal-raw_mean_metal
        comp_mean_alpha_delta = mean_alpha-raw_mean_alpha

        youngest = int(np.argmin(ages))
        young_age = float(ages[youngest])
        young_raw = float(raw["age_distribution"][youngest])
        young_final = float(final["age_distribution"][youngest])
        young_delta = young_final-young_raw

        print("\nPure-KKT versus minimum-L2")
        print(f"||x_KKT||_2          : {norm_raw:.8e}")
        print(f"||x_minL2||_2        : {norm_final:.8e}")
        print(f"norm reduction       : {1.0-norm_final/norm_raw:.6%}")
        print(f"||dx||_2/||x_KKT||_2 : {rel_l2:.8e}")
        print(f"||dx||_1/||x_KKT||_1 : {rel_l1:.8e}")
        print(f"cosine similarity    : {cosine:.12f}")
        print(f"positive support     : {raw_nz} -> {final_nz}")
        print("")
        print(f"youngest age         : {young_age:.3f} Gyr")
        print(f"pure-KKT fraction    : {young_raw:.8e}")
        print(f"minimum-L2 fraction  : {young_final:.8e}")
        print(f"young fraction delta : {young_delta:+.8e}")

        print("\nPopulation redistribution (global fractions)")
        print(f"age L1               : {np.sum(np.abs(age_delta)):.8e}")
        print(f"metallicity L1       : {np.sum(np.abs(metal_delta)):.8e}")
        print(f"alpha L1             : {np.sum(np.abs(alpha_delta)):.8e}")
        print(f"age-metallicity L1   : {np.sum(np.abs(delta_am)):.8e}")
        print(f"age-alpha L1         : {np.sum(np.abs(delta_aa)):.8e}")
        print(f"metallicity-alpha L1 : {np.sum(np.abs(delta_za)):.8e}")

        # --------------------------------------------------------------
        # Comparison figure: distributions, correlations, and components.
        # --------------------------------------------------------------
        comparison_figure = plt.figure(figsize=(16.0, 12.0))
        cgs = comparison_figure.add_gridspec(
            3, 4, hspace=0.42, wspace=0.34)

        def _plot_distribution(ax, coords, raw_dist, final_dist,
            xlabel, title):

            ax.plot(coords, raw_dist, "o-", lw=1.0, label="pure KKT")
            ax.plot(coords, final_dist, "s--", lw=1.0,
                label="minimum-L2")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Coefficient fraction")
            ax.set_title(title)

        def _plot_redistribution(ax, coords, values, xlabel, title):
            ax.axhline(0.0, color="0.4", lw=0.7)
            ax.plot(coords, values, "o-", lw=1.0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(r"$f_{\rm minL2}-f_{\rm KKT}$")
            ax.set_title(title)

        # Row 1: global marginal distributions.
        ax = comparison_figure.add_subplot(cgs[0, 0])
        _plot_distribution(ax, ages, raw["age_distribution"],
            final["age_distribution"], "Age [Gyr]", "Global SFH")
        ax.legend(frameon=False, fontsize=8)

        ax = comparison_figure.add_subplot(cgs[0, 1])
        _plot_redistribution(ax, ages, age_delta,
            "Age [Gyr]", "Age redistribution")

        ax = comparison_figure.add_subplot(cgs[0, 2])
        _plot_distribution(ax, alphas, raw["alpha_distribution"],
            final["alpha_distribution"],
            r"$[\alpha/{\rm Fe}]$", "Alpha distribution")

        ax = comparison_figure.add_subplot(cgs[0, 3])
        _plot_redistribution(ax, alphas, alpha_delta,
            r"$[\alpha/{\rm Fe}]$", "Alpha redistribution")

        # Row 2: all three pairwise SSP redistribution maps.
        vmax_delta = max(
            float(np.max(np.abs(delta_am))),
            float(np.max(np.abs(delta_aa))),
            float(np.max(np.abs(delta_za))))

        vmax_delta = max(vmax_delta, 1e-15)
        delta_norm = mcolors.TwoSlopeNorm(
            vmin=-vmax_delta, vcenter=0.0, vmax=vmax_delta)

        maps = (
            (delta_am, age_edges, metal_edges,
                "Age [Gyr]", r"$[Z/H]$",
                r"$\Delta$ age--metallicity"),
            (delta_aa.T, age_edges, alpha_edges,
                "Age [Gyr]", r"$[\alpha/{\rm Fe}]$",
                r"$\Delta$ age--alpha"),
            (delta_za.T, metal_edges, alpha_edges,
                r"$[Z/H]$", r"$[\alpha/{\rm Fe}]$",
                r"$\Delta$ metallicity--alpha"),
        )

        map_axes = []
        delta_mesh = None

        for jj, (values, xedges, yedges, xlabel, ylabel,
            title) in enumerate(maps):

            ax = comparison_figure.add_subplot(cgs[1, jj])
            delta_mesh = ax.pcolormesh(
                xedges, yedges, values, cmap="coolwarm",
                norm=delta_norm, shading="flat")

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            map_axes.append(ax)

        cax = comparison_figure.add_subplot(cgs[1, 3])
        cax.set_axis_off()
        cbax = cax.inset_axes([0.05, 0.05, 0.10, 0.90])
        cb = comparison_figure.colorbar(delta_mesh, cax=cbax)
        cb.set_label(r"$f_{\rm minL2}-f_{\rm KKT}$")

        # Row 3: component-level redistribution.
        components = np.arange(C, dtype=np.int64)+1

        ax = comparison_figure.add_subplot(cgs[2, 0])
        ax.plot(components, comp_delta, lw=0.9)
        ax.axhline(0.0, color="0.4", lw=0.7)
        ax.set_xlabel("Physical component")
        ax.set_ylabel(r"$\Delta$ mass fraction")
        ax.set_title("Component mass redistribution")

        ax = comparison_figure.add_subplot(cgs[2, 1])
        ax.semilogy(components, np.maximum(comp_delta_l2, 1e-300),
            lw=0.9)
        ax.set_xlabel("Physical component")
        ax.set_ylabel(r"$||\Delta x_c||_2$")
        ax.set_title("Component coefficient change")

        ax = comparison_figure.add_subplot(cgs[2, 2])
        good = np.isfinite(comp_cosine)

        if np.any(good):
            ax.plot(components[good], comp_cosine[good],
                ".", markersize=4)
            ax.set_ylim(
                min(0.95, float(np.min(comp_cosine[good]))-0.01),
                1.002)

        ax.axhline(1.0, color="0.4", lw=0.7)
        ax.set_xlabel("Physical component")
        ax.set_ylabel("Cosine similarity")
        ax.set_title("Component population similarity")

        ax = comparison_figure.add_subplot(cgs[2, 3])
        ax.axhline(0.0, color="0.4", lw=0.7)
        ax.plot(components, comp_mean_alpha_delta, "o-",
            lw=0.8, ms=2.5, label=r"$\Delta\langle\alpha\rangle$")
        ax.plot(components, comp_mean_metal_delta, "s--",
            lw=0.8, ms=2.5, label=r"$\Delta\langle Z/H\rangle$")
        ax.set_xlabel("Physical component")
        ax.set_ylabel("Change in mean abundance [dex]")
        ax.set_title("Component chemical redistribution")
        ax.legend(frameon=False, fontsize=8)

        comparison_figure.suptitle(
            "Pure KKT versus minimum-L2 population solution",
            fontsize=12, y=0.995)

        comparison = {
            "X_pure_kkt": X_compare,
            "delta": delta,
            "relative_l2_change": rel_l2,
            "relative_l1_change": rel_l1,
            "cosine_similarity": cosine,
            "raw_l2_norm": norm_raw,
            "final_l2_norm": norm_final,
            "norm_reduction": 1.0-norm_final/norm_raw,
            "raw_positive_support": raw_nz,
            "final_positive_support": final_nz,
            "age_distribution_pure_kkt": raw["age_distribution"],
            "age_distribution_delta": age_delta,
            "metallicity_distribution_pure_kkt":
                raw["metallicity_distribution"],
            "metallicity_distribution_delta": metal_delta,
            "alpha_distribution_pure_kkt": raw["alpha_distribution"],
            "alpha_distribution_delta": alpha_delta,
            "age_metallicity_delta": delta_am,
            "age_alpha_delta": delta_aa,
            "metallicity_alpha_delta": delta_za,
            "component_mass_delta": comp_delta,
            "component_delta_l2": comp_delta_l2,
            "component_cosine_similarity": comp_cosine,
            "component_mean_age_pure_kkt": raw_mean_age,
            "component_mean_metallicity_pure_kkt": raw_mean_metal,
            "component_mean_alpha_pure_kkt": raw_mean_alpha,
            "component_mean_age_delta": comp_mean_age_delta,
            "component_mean_metallicity_delta": comp_mean_metal_delta,
            "component_mean_alpha_delta": comp_mean_alpha_delta,
            "youngest_age": young_age,
            "young_fraction_pure_kkt": young_raw,
            "young_fraction_minimum_l2": young_final,
            "young_fraction_delta": young_delta,
        }

    if save_path is not None:
        save_path = plp.Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
            pad_inches=0.03)

        if comparison_figure is not None:
            comparison_path = save_path.with_name(
                f"{save_path.stem}_comparison{save_path.suffix}")
            comparison_figure.savefig(
                comparison_path, dpi=300, bbox_inches="tight",
                pad_inches=0.03)

    if show:
        plt.show()

    return {
        "figure": fig,
        "comparison_figure": comparison_figure,
        "X_global": X,
        "solution": arSOL,
        "metals": metals,
        "ages": ages,
        "alphas": alphas,
        "age_metallicity": final["age_metallicity"],
        "age_alpha": final["age_alpha"],
        "metallicity_alpha": final["metallicity_alpha"],
        "age_distribution": final["age_distribution"],
        "metallicity_distribution": final["metallicity_distribution"],
        "alpha_distribution": final["alpha_distribution"],
        "component_age": final["component_age"],
        "component_metallicity": final["component_metallicity"],
        "component_alpha": final["component_alpha"],
        "component_mass_fraction": final["component_mass_fraction"],
        "mean_age": mean_age,
        "mean_metallicity": mean_metal,
        "mean_alpha": mean_alpha,
        "comparison": comparison,
    }

# ------------------------------------------------------------------------------

def plot_aperture_diagnostics(apertures, arSOL, aperMass, umetals, uages,
    ualphas, data_cube, model_cube, obs, mask, figDir, nComp, pred,
    fit_metric=None, nzComp=None, cmap="inferno", log_floor=1e-4):
    """
    Plot the complete fitted solution in one spatial aperture.

    The global stellar-population distribution fitted to each dynamical
    component is normalized within that component and then weighted by the
    component's fractional dynamical contribution to the selected aperture.
    The resulting aperture population is used consistently for the
    age-metallicity SFH and pairwise stellar-population correlations.

    Each diagnostic is written as an independent figure.

    Parameters
    ----------
    apertures : array_like
        One or more spatial aperture indices.
    arSOL : ndarray
        Global fitted population solution with shape
        ``(nComp, nMetals, nAges, nAlphas)``.
    aperMass : ndarray
        Aperture-by-component dynamical mass array with shape
        ``(nSpat, nComp)``.
    umetals : ndarray
        SSP metallicities.
    uages : ndarray
        SSP ages in Gyr.
    ualphas : ndarray
        SSP alpha enhancements.
    data_cube : ndarray
        Observed spectra with shape ``(nSpat, nLambda)``.
    model_cube : ndarray
        Reconstructed model spectra with shape ``(nSpat, nLambda)``.
    obs : ndarray
        Observed natural-logarithmic wavelength grid.
    mask : ndarray
        Boolean spectral mask.
    figDir : str or pathlib.Path
        Parent figure directory.
    nComp : int
        Number of fitted dynamical components.
    pred : str
        Component-number formatting specification.
    fit_metric : ndarray, optional
        Per-aperture median absolute symmetric fractional residual in percent.
    nzComp : ndarray, optional
        Original dynamical component numbers. If None, components are numbered
        from one to ``nComp``.
    cmap : str, optional
        Population colormap. Default is ``"inferno"``.
    log_floor : float, optional
        Minimum displayed population fraction relative to the maximum positive
        population fraction. Default is ``1e-4``.

    Returns
    -------
    out : dict
        Aperture population, component fractions, pairwise population
        projections, fractional spectral residual, and output paths.

    Raises
    ------
    ValueError
        If the aperture index, dimensions, SSP coordinates, or plotting
        parameters are invalid.
    RuntimeError
        If the selected aperture has no positive dynamical contribution or
        produces no positive stellar-population mass.

    Examples
    --------
    >>> out = plot_aperture_diagnostics(
    ...     [1264, 1266], arSOL, aperMass, umetals, uages, ualphas,
    ...     data_cube, model_cube, obs, mask_arr, figDir, nComp, pred,
    ...     fit_metric=fit_metric, nzComp=nzComp)
    """
    apertures = np.asarray(apertures, dtype=np.int64).ravel(order="C")
    if apertures.size < 1:
        raise ValueError('apertures must contain at least one aperture index.')
    if np.unique(apertures).size != apertures.size:
        raise ValueError('apertures contains duplicate aperture indices.')
    arSOL = np.asarray(arSOL, dtype=np.float64)
    aperMass = np.ma.asarray(aperMass, dtype=np.float64)
    umetals = np.asarray(umetals, dtype=np.float64).ravel(order="C")
    uages = np.asarray(uages, dtype=np.float64).ravel(order="C")
    ualphas = np.asarray(ualphas, dtype=np.float64).ravel(order="C")
    data_cube = np.asarray(data_cube, dtype=np.float64)
    model_cube = np.asarray(model_cube, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64).ravel(order="C")
    wave = np.exp(obs)
    mask = np.asarray(mask, dtype=bool).ravel(order="C")
    log_floor = float(log_floor)

    if arSOL.ndim != 4:
        raise ValueError('arSOL must have shape '
            '(nComp, nMetals, nAges, nAlphas).')
    if data_cube.ndim != 2:
        raise ValueError("data_cube must have shape (nSpat, nLambda).")

    C, nMetals, nAges, nAlphas = map(int, arSOL.shape)
    nSpat, nLambda = map(int, data_cube.shape)

    if C != int(nComp):
        raise ValueError('arSOL component count is inconsistent with nComp.')
    if model_cube.shape != data_cube.shape:
        raise ValueError('data_cube and model_cube must have identical shapes.')
    if aperMass.shape != (nSpat, C):
        raise ValueError(f"aperMass must have shape {(nSpat, C)}.")
    invalid = apertures[(apertures < 0) | (apertures >= nSpat)]
    if invalid.size:
        raise ValueError(f"Invalid aperture indices {invalid.tolist()}; "
            f"valid range is [0, {nSpat-1}].")
    if obs.size != nLambda:
        raise ValueError('obs is inconsistent with the spectral dimension.')
    if mask.size != nLambda:
        raise ValueError('mask is inconsistent with the spectral dimension.')
    if umetals.size != nMetals:
        raise ValueError('umetals is inconsistent with arSOL.')
    if uages.size != nAges:
        raise ValueError('uages is inconsistent with arSOL.')
    if ualphas.size != nAlphas:
        raise ValueError('ualphas is inconsistent with arSOL.')
    if log_floor <= 0.0 or log_floor > 1.0:
        raise ValueError('log_floor must lie in the interval (0, 1].')

    if nzComp is None:
        nzComp = np.arange(1, C+1, dtype=np.int64)
    else:
        nzComp = np.asarray(nzComp, dtype=np.int64).ravel(order="C")
        if nzComp.size != C:
            raise ValueError('nzComp is inconsistent with arSOL.')

    def _edges(values):
        """
        Construct cell edges around strictly increasing SSP coordinates.

        Parameters
        ----------
        values : ndarray
            One-dimensional SSP coordinate array.

        Returns
        -------
        edges : ndarray
            Cell edges with one more element than ``values``.

        Raises
        ------
        ValueError
            If the coordinates are empty, non-finite, or not strictly
            increasing.

        Examples
        --------
        >>> _edges(np.array([0.0, 1.0]))
        array([-0.5,  0.5,  1.5])
        """
        values = np.asarray(
            values, dtype=np.float64).ravel(order="C")

        if values.size == 0:
            raise ValueError("SSP coordinate array is empty.")

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "SSP coordinates contain non-finite values.")

        if values.size > 1 and np.any(np.diff(values) <= 0.0):
            raise ValueError(
                "SSP coordinates must be strictly increasing.")

        if values.size == 1:
            return np.array(
                [values[0]-0.5, values[0]+0.5],
                dtype=np.float64)

        edges = np.empty(values.size+1, dtype=np.float64)
        edges[1:-1] = 0.5*(values[:-1]+values[1:])
        edges[0] = values[0]-0.5*(values[1]-values[0])
        edges[-1] = values[-1]+0.5*(values[-1]-values[-2])

        return edges

    outputs = {}

    for aperture in apertures:
        aperture = int(aperture)
        outDir = plp.Path(figDir) / f"C_{nComp}_aperture_{aperture:05d}"
        outDir.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------------------
        # Aperture dynamical weights.
        # --------------------------------------------------------------
        ap_mass = np.asarray(np.ma.filled(aperMass[aperture], 0.0),
            dtype=np.float64)

        ap_mass[~np.isfinite(ap_mass)] = 0.0
        ap_mass = np.maximum(ap_mass, 0.0)

        total_ap_mass = float(np.sum(ap_mass))

        if total_ap_mass <= 0.0:
            raise RuntimeError(
                f"Aperture {aperture} has no positive component mass.")

        component_fraction = ap_mass/total_ap_mass

        # --------------------------------------------------------------
        # Construct the local aperture population.
        #
        # arSOL[c] describes the population distribution assigned to
        # dynamical component c. Normalize that distribution internally
        # before applying the component's local aperture contribution.
        # --------------------------------------------------------------
        component_total = np.sum(arSOL, axis=(1, 2, 3))

        component_population = np.divide(arSOL,
            component_total[:, None, None, None],
            out=np.zeros_like(arSOL),
            where=component_total[:, None, None, None] > 0.0)

        aperture_components = (component_population
            * component_fraction[:, None, None, None])

        aperture_population = np.sum(aperture_components, axis=0)
        population_total = float(np.sum(aperture_population))

        if not np.isfinite(population_total) or population_total <= 0.0:
            raise RuntimeError(
                f"Aperture {aperture} has no positive population mass.")

        aperture_population /= population_total
        aperture_components /= population_total

        # --------------------------------------------------------------
        # Pairwise population projections.
        # --------------------------------------------------------------
        age_metal = np.sum(aperture_population, axis=2)
        age_alpha = np.sum(aperture_population, axis=0)
        metal_alpha = np.sum(aperture_population, axis=1)

        age_edges = _edges(uages)
        metal_edges = _edges(umetals)
        alpha_edges = _edges(ualphas)

        positive = np.concatenate((age_metal[age_metal > 0.0],
            age_alpha[age_alpha > 0.0],
            metal_alpha[metal_alpha > 0.0]))

        if positive.size == 0:
            raise RuntimeError('No positive aperture population exists.')

        vmax = float(np.max(positive))
        vmin = max(vmax*log_floor, float(np.min(positive)))
        population_norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

        paths = {}

        # --------------------------------------------------------------
        # Spectral fit.
        # --------------------------------------------------------------
        dat = data_cube[aperture, :]
        mod = model_cube[aperture, :]
        denom = 0.5*(dat+mod)

        valid = (mask & np.isfinite(dat) & np.isfinite(mod) & np.isfinite(denom)
            & (denom > 0.0))
        frac_resid = np.full(nLambda, np.nan, dtype=np.float64)

        if np.any(valid):
            positive_denom = denom[valid]
            rel_floor = max(float(np.percentile(positive_denom, 1.0))*1e-6,
                1e-30)

            frac_resid[valid] = (100.0*(dat[valid]-mod[valid])
                / np.maximum(denom[valid], rel_floor))

        fig = plt.figure(figsize=(8.0, 4.5))
        gs = fig.add_gridspec(2, 1, height_ratios=(3.0, 1.0), hspace=0.0)

        ax_spec = fig.add_subplot(gs[0])
        ax_resid = fig.add_subplot(gs[1], sharex=ax_spec)

        ax_spec.plot(wave[mask], dat[mask], lw=0.8, color="k", label="Data")
        ax_spec.plot(wave[mask], mod[mask], lw=0.8, color="tab:red",
            label="Model")

        ax_spec.set_ylabel(r"$F_\lambda$ (arb. units)")
        ax_spec.tick_params(axis="x", labelbottom=False)
        ax_spec.legend(loc="upper right", frameon=False)

        annotation = rf"$s={aperture:d}$"

        if fit_metric is not None:
            fit_metric = np.asarray(fit_metric, dtype=np.float64
                ).ravel(order="C")

            if fit_metric.size != nSpat:
                raise ValueError('fit_metric is inconsistent with data_cube.')

            annotation += rf"$\qquad Q_s={fit_metric[aperture]:.2f}\%$"

        ax_spec.text(0.015, 0.94, annotation, transform=ax_spec.transAxes,
            ha="left", va="top")

        ax_resid.scatter(wave[valid], frac_resid[valid],
            s=2.0, color="tab:green", marker="^")

        ax_resid.axhline(0.0, lw=0.55, color="tab:green", alpha=0.7)

        ax_resid.set_ylabel(r"$100\,r_{s,\lambda}\,[\%]$")
        ax_resid.set_xlabel(r"$\lambda\ [{\rm \AA}]$")
        ax_resid.set_xlim(float(np.nanmin(wave[mask])),
            float(np.nanmax(wave[mask])))

        finite_resid = np.abs(frac_resid[np.isfinite(frac_resid)])

        if finite_resid.size > 0:
            resid_lim = max(float(np.percentile(finite_resid, 99.5)), 1e-3)

            ax_resid.set_ylim(-1.10*resid_lim, +1.10*resid_lim)

        path = outDir/"spectrum.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        paths["spectrum"] = path

        # --------------------------------------------------------------
        # Age-metallicity SFH.
        # --------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.0, 4.5))

        mesh = ax.pcolormesh(age_edges, metal_edges, age_metal, cmap=cmap,
            norm=population_norm, shading="flat")

        cb = fig.colorbar(mesh, ax=ax)
        cb.set_label('Aperture population fraction')

        ax.set_xlabel(r"$t\ [{\rm Gyr}]$")
        ax.set_ylabel(r"$[Z/H]$")
        ax.set_title(rf"Aperture ${aperture:d}$")

        path = outDir/"sfh_age_metallicity.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        paths["sfh"] = path

        # --------------------------------------------------------------
        # Age-alpha correlation.
        # --------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.0, 4.5))

        mesh = ax.pcolormesh(age_edges, alpha_edges, age_alpha.T, cmap=cmap,
            norm=population_norm, shading="flat")

        cb = fig.colorbar(mesh, ax=ax)
        cb.set_label('Aperture population fraction')

        ax.set_xlabel(r"$t\ [{\rm Gyr}]$")
        ax.set_ylabel(r"$[\alpha/{\rm Fe}]$")
        ax.set_title(rf"Aperture ${aperture:d}$")

        path = outDir/"correlation_age_alpha.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        paths["age_alpha"] = path

        # --------------------------------------------------------------
        # Metallicity-alpha correlation.
        # --------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.0, 4.5))

        mesh = ax.pcolormesh(metal_edges, alpha_edges, metal_alpha.T, cmap=cmap,
            norm=population_norm,shading="flat")

        cb = fig.colorbar(mesh, ax=ax)
        cb.set_label('Aperture population fraction')

        ax.set_xlabel(r"$[Z/H]$")
        ax.set_ylabel(r"$[\alpha/{\rm Fe}]$")
        ax.set_title(rf"Aperture ${aperture:d}$")

        path = outDir/"correlation_metallicity_alpha.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        paths["metal_alpha"] = path

        # --------------------------------------------------------------
        # Dynamical-component contribution.
        # --------------------------------------------------------------
        order = np.argsort(component_fraction)[::-1]
        order = order[component_fraction[order] > 0.0]

        fig, ax = plt.subplots(figsize=(7.0, 4.0))

        xpos = np.arange(order.size, dtype=np.int64)

        ax.bar(xpos, component_fraction[order])
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{int(nzComp[cc]):{pred}d}" for cc in order
            ], rotation=90)

        ax.set_xlabel('Dynamical component')
        ax.set_ylabel('Aperture mass fraction')
        ax.set_ylim(bottom=0.0)

        path = outDir/"components.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        paths["components"] = path

        outputs[aperture] = {
            "aperture": aperture,
            "component_fraction": component_fraction,
            "aperture_components": aperture_components,
            "aperture_population": aperture_population,
            "age_metallicity": age_metal,
            "age_alpha": age_alpha,
            "metallicity_alpha": metal_alpha,
            "fractional_residual": frac_resid,
            "paths": paths,
        }

    return outputs

# ------------------------------------------------------------------------------
