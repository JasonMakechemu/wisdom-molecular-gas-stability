"""
figstyle.py -- figure geometry for the WISDOM Toomre-Q paper.

Rule: every figure, and every panel of a multi-panel figure, has a 5:4 (width:height)
aspect ratio. Single figures are 5 x 4 in, or 10 x 8 in where a large figure was
requested; panels of multi-panel figures are 5 x 4 in each.

    import figstyle; figstyle.enforce_5x4()

patches matplotlib so that every later plt.figure / plt.subplots / Figure.add_subplot
call obeys the rule (sky maps keep square pixels: their data limits widen to fill the
5:4 box). Figures with hand-built layouts (combined_plot below) set their geometry
explicitly in inches and are not affected.

combined_plot() draws the 'Combined_plot_<NGC>' figures (Q_g versus R with a marginal
histogram, and the Q_g map) for every galaxy:
  * both main panels are exactly 5:4;
  * the y-axis shows the whole plot: scatter (to its 99.5th percentile), the 16-84
    per cent band, the running median, the binned medians, and the error bar;
  * the representative error bar is placed, after the limits are fixed, in the emptiest
    region of the panel away from the legend.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

PANEL = (5.0, 4.0)
LARGE = (10.0, 8.0)
ASPECT = PANEL[1] / PANEL[0]          # height / width = 0.8

_orig_figure = plt.figure
_orig_subplots = plt.subplots
_orig_add_subplot = Figure.add_subplot
_enabled = False


def _size_for(requested, ncols=1, nrows=1):
    """5x4 per panel; 10x8 per panel if a large figure (width >= 8 in per panel) was asked for."""
    large = False
    if requested is not None:
        try:
            large = float(requested[0]) / max(ncols, 1) >= 8.0
        except Exception:
            large = False
    w, h = LARGE if large else PANEL
    return (w * ncols, h * nrows)


def _box(ax):
    """Fix the axes box to 5:4; images keep square pixels by widening their data limits."""
    try:
        ax.set_box_aspect(ASPECT)
        if ax.get_aspect() != "auto":
            ax.set_adjustable("datalim")
    except Exception:
        pass
    return ax


ROOM = (1.3, 1.15)   # figure allowance per panel for labels and colorbars (multi-panel)


def _figure(*args, **kw):
    if kw.pop("_figstyle_raw", False):
        return _orig_figure(*args, **kw)
    req = kw.get("figsize")
    kw["figsize"] = _size_for(req)
    fig = _orig_figure(*args, **kw)
    fig._fs_requested = req
    return fig


def _geometry(args):
    """(nrows, ncols) of a subplot specification, or None."""
    try:
        if len(args) == 1 and isinstance(args[0], int) and args[0] >= 111:
            return args[0] // 100, (args[0] // 10) % 10
        if len(args) == 3 and all(isinstance(a, int) for a in args):
            return args[0], args[1]
        if len(args) == 1 and hasattr(args[0], "get_gridspec"):
            return args[0].get_gridspec().get_geometry()
    except Exception:
        pass
    return None


def _subplots(nrows=1, ncols=1, **kw):
    w, h = _size_for(kw.get("figsize"), ncols, nrows)
    kw["figsize"] = (w * ROOM[0], h * ROOM[1]) if nrows * ncols > 1 else (w, h)
    fig, axs = _orig_subplots(nrows, ncols, **kw)
    for a in np.atleast_1d(axs).ravel():
        _box(a)
    return fig, axs


def _add_subplot(self, *args, **kw):
    ax = _orig_add_subplot(self, *args, **kw)
    if not getattr(self, "_figstyle_raw", False):
        geo = _geometry(args)
        if geo and geo[0] * geo[1] > 1 and not getattr(self, "_fs_grid", None) == geo:
            nr, nc = geo
            pw, ph = _size_for(getattr(self, "_fs_requested", None), nc, nr)
            self.set_size_inches(pw * ROOM[0], ph * ROOM[1], forward=False)
            self._fs_grid = geo
        _box(ax)
    return ax


def enforce_5x4():
    """Make every subsequent figure and panel 5:4 (idempotent)."""
    global _enabled
    if _enabled:
        return
    plt.figure = _figure
    plt.subplots = _subplots
    Figure.add_subplot = _add_subplot
    _enabled = True


def raw_figure(figsize):
    """A figure whose layout the caller controls exactly (no automatic resizing)."""
    fig = _orig_figure(figsize=figsize)
    fig._figstyle_raw = True
    return fig


def add_axes_inches(fig, left, bottom, width, height, **kw):
    """Add axes at a position given in inches."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, width / W, height / H], **kw)


# ---------------------------------------------------------------------------------
# Representative error bar: emptiest region of the panel, away from the legend
# ---------------------------------------------------------------------------------
def place_errorbar(ax, err, x_pts, y_pts, curves=(), avoid_upper_right=True, **style):
    """Draw a vertical error bar of half-length err (data units) where the panel is
    emptiest. Candidates span the panel; the upper-right corner (legend) is excluded."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx, sy = x1 - x0, y1 - y0
    half = float(err)
    if not np.isfinite(half) or half <= 0:
        return None
    half = min(half, 0.4 * sy)
    pad = 0.04 * sy
    xs = np.concatenate([np.asarray(x_pts, float)] + [np.asarray(c[0], float) for c in curves])
    ys = np.concatenate([np.asarray(y_pts, float)] + [np.asarray(c[1], float) for c in curves])
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    best, best_n = None, np.inf
    for fx in (0.08, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92):
        for where in ("top", "bottom", "middle"):
            if avoid_upper_right and fx >= 0.5 and where == "top":
                continue
            yc = {"top": y1 - pad - half, "bottom": y0 + pad + half, "middle": y0 + 0.5 * sy}[where]
            xc = x0 + fx * sx
            n = np.sum((np.abs(xs - xc) < 0.05 * sx) & (np.abs(ys - yc) < half + pad))
            if n < best_n:
                best, best_n = (xc, yc), n
    eb = ax.errorbar(best[0], best[1], yerr=half, capsize=3, marker="", color="black",
                     zorder=6, **style)
    return eb


def _ylim_all(*arrays, scatter=None, pct=99.5, floor=0.0, headroom=0.08):
    vals = [np.nanmax(np.asarray(a, float)) for a in arrays
            if np.size(a) and np.isfinite(np.asarray(a, float)).any()]
    if scatter is not None and np.isfinite(np.asarray(scatter, float)).any():
        vals.append(np.nanpercentile(np.asarray(scatter, float), pct))
    top = max(vals) if vals else 1.0
    return floor, top * (1 + headroom)


# ---------------------------------------------------------------------------------
# Combined_plot_<NGC>
# ---------------------------------------------------------------------------------
def combined_plot(name, flat_gc, flat_q, lowpercentile, highpercentile, medians,
                  bin_centers, median_bin_data, err, R_soi, Q_map, map_wcs,
                  distance_pc, pix_arcsec, out_png, out_svg=None, bar_len_pc=500,
                  color_range=None):
    """Left: Q_g versus R (scatter, 16-84 band, running median, binned medians, R_SoI,
    representative error bar) with a marginal histogram. Right: Q_g map with a scale bar
    and a parsec axis. Both main panels are exactly 5 x 4 in."""
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import AutoMinorLocator

    gc = np.asarray(flat_gc, float); q = np.asarray(flat_q, float)
    lo = np.asarray(lowpercentile, float); hi = np.asarray(highpercentile, float)
    med = np.asarray(medians, float)
    bc = np.asarray(bin_centers, float); bm = np.asarray(median_bin_data, float)
    n = min(gc.size, lo.size, hi.size, med.size)

    # geometry (inches): margins, 5x4 panels, histogram strip, colorbar
    PW, PH = PANEL
    L, B, T = 0.85, 0.65, 0.85
    HIST, GAP_H, GAP = 0.9, 0.05, 1.45
    CB_GAP, CB_W, R_M = 0.08, 0.18, 0.95
    W = L + PW + GAP_H + HIST + GAP + PW + CB_GAP + CB_W + R_M
    H = B + PH + T
    fig = raw_figure((W, H))
    ax1 = add_axes_inches(fig, L, B, PW, PH)
    axh = add_axes_inches(fig, L + PW + GAP_H, B, HIST, PH, sharey=ax1)
    x2 = L + PW + GAP_H + HIST + GAP
    ax2 = add_axes_inches(fig, x2, B, PW, PH, projection=map_wcs)
    cax = add_axes_inches(fig, x2 + PW + CB_GAP, B, CB_W, PH)

    # ---- left panel
    ax1.grid(zorder=0, alpha=0.5)
    ax1.scatter(gc, q, marker="o", color="black", s=1.25, edgecolors="none", zorder=1,
                label=r"$Q_{\rm g}$")
    ax1.fill_between(gc[:n], lo[:n], hi[:n], alpha=0.1, color="green", zorder=2)
    ax1.plot(gc[:n], med[:n], color="green", zorder=3, label=r"Running median of $Q_{\rm g}$")
    ax1.scatter(bc, bm, color="red", zorder=4, label=r"$Q_{\rm g}$ beam")
    ax1.axvline(R_soi, color="black", ls="--", lw=2, zorder=5, label=r"$R_{\rm SoI}$")
    good = np.isfinite(gc) & np.isfinite(q)
    xmax = float(np.nanmax(gc[good])) if good.any() else 1.0
    ax1.set_xlim(0, xmax)
    ylo, yhi = _ylim_all(hi[:n], med[:n], bm, scatter=q[good])
    ax1.set_ylim(ylo, yhi)
    leg = ax1.legend(loc="upper right", fontsize=10, framealpha=1, facecolor="white")
    # Raise the top of the axis until the legend sits above everything plotted in its
    # x-range (scatter to the same percentile, band, medians).
    fig.canvas.draw()
    lb = leg.get_window_extent().transformed(ax1.transAxes.inverted())   # axes fractions
    xl0 = ax1.get_xlim()[0] + lb.x0 * xmax
    def _peak(x, y):
        s = np.isfinite(x) & np.isfinite(y) & (x >= xl0)
        return np.nanmax(y[s]) if s.any() else ylo
    q_in = q[good & (gc >= xl0)]
    under = max(_peak(gc[:n], hi[:n]), _peak(gc[:n], med[:n]), _peak(bc, bm),
                np.nanpercentile(q_in, 99.5) if q_in.size else ylo)
    frac = max(lb.y0 - 0.02, 0.3)                 # legend bottom as a fraction of the axis
    if under > ylo + frac * (yhi - ylo):
        ax1.set_ylim(ylo, ylo + (under - ylo) / frac)
    place_errorbar(ax1, err, gc[good], q[good], curves=[(gc[:n], med[:n]), (bc, bm)])
    ax1.set_xlabel(r"$R$ (pc)", fontsize=13)
    ax1.set_ylabel(r"$Q_{\rm g}$", fontsize=13)
    ax1.xaxis.set_minor_locator(AutoMinorLocator()); ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.tick_params(which="major", direction="in", length=6, top=True, right=True)
    ax1.tick_params(which="minor", direction="in", length=3, top=True, right=True)

    # ---- marginal histogram (shares the y-axis, so it covers the same range)
    yl = ax1.get_ylim()
    axh.hist(q[good & (q >= yl[0]) & (q <= yl[1])], bins=40, range=yl,
             orientation="horizontal", color="black", alpha=0.6)
    axh.set_ylim(yl)
    axh.set_xlabel(r"$N$", fontsize=12)
    axh.tick_params(axis="y", labelleft=False)
    axh.tick_params(which="both", direction="in", top=True, right=True)
    axh.xaxis.set_minor_locator(AutoMinorLocator())

    # ---- right panel: Q_g map, cropped to the data and expanded to 5:4
    data = np.asarray(getattr(Q_map, "data", Q_map), float)
    kw = dict(color_range) if color_range else {}
    im = ax2.imshow(data, cmap="inferno", origin="lower", **kw)
    ax2.set_box_aspect(ASPECT)
    ny, nx = data.shape
    yy, xx = np.where(np.isfinite(data))
    if yy.size:
        p = 6
        xa, xb = xx.min() - p, xx.max() + p
        ya, yb = yy.min() - p, yy.max() + p
        w_, h_ = xb - xa, yb - ya
        if w_ / h_ > 1.0 / ASPECT:
            e = (w_ * ASPECT - h_) / 2; ya, yb = ya - e, yb + e
        else:
            e = (h_ / ASPECT - w_) / 2; xa, xb = xa - e, xb + e
        ax2.set_xlim(xa, xb); ax2.set_ylim(ya, yb)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$Q_{\rm g}$", size=13, labelpad=14, rotation=-90)
    try:
        ax2.coords[0].set_axislabel("RA (J2000)")
        ax2.coords[1].set_axislabel("Dec (J2000)")
        ax2.coords[0].set_ticks(number=3); ax2.coords[1].set_ticks(number=4)
        ax2.coords[0].set_ticks_position("b"); ax2.coords[1].set_ticks_position("l")
        ax2.coords[0].display_minor_ticks(True); ax2.coords[1].display_minor_ticks(True)
    except Exception:
        pass
    ax2.text(0.04, 0.95, name, transform=ax2.transAxes, fontsize=12, va="top",
             bbox=dict(boxstyle="square", facecolor="white", alpha=0.6))
    pc_per_pix = distance_pc * pix_arcsec / 206265.0
    bar_pix = bar_len_pc / pc_per_pix
    x0_, x1_ = ax2.get_xlim(); y0_, y1_ = ax2.get_ylim()
    bx, by = x0_ + 0.05 * (x1_ - x0_), y0_ + 0.06 * (y1_ - y0_)
    ax2.add_patch(Rectangle((bx, by), bar_pix, 0.012 * (y1_ - y0_), color="black", zorder=10))
    ax2.text(bx + bar_pix / 2, by + 0.03 * (y1_ - y0_), f"{bar_len_pc} pc", ha="center",
             fontsize=11, zorder=11)
    try:
        sec = ax2.secondary_xaxis("top", functions=(lambda v: np.asarray(v) * pc_per_pix,
                                                     lambda v: np.asarray(v) / pc_per_pix))
        sec.set_xlabel("Parsec (pc)", fontsize=11, labelpad=8)
        sec.tick_params(direction="in", which="both")
    except Exception:
        pass

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_svg:
        fig.savefig(out_svg, format="svg", dpi=300, bbox_inches="tight")
    return fig, ax1, ax2
