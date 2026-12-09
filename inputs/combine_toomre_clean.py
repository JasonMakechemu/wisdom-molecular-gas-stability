#!/usr/bin/env python3
"""Combine the seven existing galaxy JSON results; produce thesis-ready Fig. 2.7.

Run from the same directory as toomre_clean_NGC*.json after the galaxy runs.
Scientific calculations are unchanged for valid input; only the plot layout,
galaxy marker identification and export formats are revised for examiner comment 2.18.
"""
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from toomre_corrections import (combine_galaxies, PRIMARY_Q, PAPER_RC,
                                style_axes, GALAXY_PARAMS, INNER_CUT_TOLERANCE)

SFR_ERR = 0.2
N_MC = 10000
PANELS = [
    ("sigma", r"Median $\sigma_{\mathrm{EW}}$ ($\mathrm{km\,s^{-1}}$)"),
    ("Sigma", r"Median $\Sigma_{\mathrm{g}}$ ($\mathrm{M_\odot\,pc^{-2}}$)"),
    ("kappa", r"Median $\kappa$ ($\mathrm{km\,s^{-1}\,pc^{-1}}$)"),
    ("sfr", r"$\log(\mathrm{SFR}/\mathrm{M_\odot\,yr^{-1}})$"),
]
THESIS_RC = {**PAPER_RC, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
             "font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12.5,
             "ytick.labelsize": 12.5, "legend.fontsize": 12.5,
             "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": False}


def _xy(rows, key):
    if key == "sfr":
        x = np.array([GALAXY_PARAMS[r["galaxy"]]["log_sfr"] for r in rows], dtype=float)
        return x, np.full_like(x, SFR_ERR)
    return (np.array([r["medians"][key]["median"] for r in rows], dtype=float),
            np.array([r["medians"][key]["err"] for r in rows], dtype=float))


# One unique visual style per galaxy in every panel. Using both marker shape
# and colour makes neighbouring points easier to distinguish in print and on screen.
# NGC 4429 uses a transparent diamond at the standard marker size.
GALAXY_STYLES = {
    "0383": dict(marker="o", color="#1f77b4", mfc="#1f77b4"),
    "0524": dict(marker="s", color="#ff7f0e", mfc="#ff7f0e"),
    "1574": dict(marker="^", color="#2ca02c", mfc="#2ca02c", size=6.2, edge=1.0, z=8),
    "3607": dict(marker="v", color="#a02070", mfc="#a02070"),
    "4429": dict(marker="D", color="#9467bd", mfc="none", size=7.2, edge=1.6, z=9),
    "4435": dict(marker="P", color="#8c564b", mfc="#8c564b"),
    "4697": dict(marker="X", color="#17becf", mfc="#17becf"),
}


def _galaxy_number(name):
    number = str(name).upper().replace("NGC", "").strip().zfill(4)
    if number not in GALAXY_STYLES:
        raise ValueError(f"Unrecognised galaxy identifier: {name}")
    return number


def fig7_panel(ax, rows, yq, yqe, names, key, xlabel, rng, show_ylabel=True):
    x, xe = _xy(rows, key)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xe)) and np.all(np.isfinite(yq))
            and np.all(np.isfinite(yqe)) and np.all(xe >= 0) and np.all(yqe >= 0)):
        raise ValueError(f"{key}: non-finite or negative-error input; inspect the seven JSON results.")
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(yq) == 0:
        raise ValueError(f"{key}: insufficient variation for a correlation.")
    # Same Monte Carlo calculation and seed sequence as the original script.
    r_mc = [np.corrcoef(rng.normal(x, xe), rng.normal(yq, yqe))[0, 1] for _ in range(N_MC)]
    r_mean, r_std = np.nanmean(r_mc), np.nanstd(r_mc)
    coeffs = np.polyfit(x, yq, 1)
    x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
    # Error bars behind the distinct markers, with the red fit in front.
    ax.errorbar(x, yq, xerr=xe, yerr=yqe, fmt="none", ecolor="black",
                alpha=1.0, capsize=1.5, elinewidth=1.0, zorder=2)
    for xi, yi, name in zip(x, yq, names):
        style = GALAXY_STYLES[_galaxy_number(name)]
        ax.plot(xi, yi, linestyle="none", marker=style["marker"],
                markersize=style.get("size", 7.2), markerfacecolor=style["mfc"],
                markeredgecolor=style["color"], markeredgewidth=style.get("edge", 1.1),
                color=style["color"], zorder=style.get("z", 8))
    ax.plot(x_line, np.poly1d(coeffs)(x_line), color="red", lw=2.2, zorder=10)
    ax.set_xlabel(xlabel, fontsize=13, labelpad=5)
    if show_ylabel:
        ax.set_ylabel(r"Median $Q_{\mathrm{g}}$", fontsize=14, labelpad=5)
    # Put fit and r above the axes, leaving the plotted data unobscured.
    ax.text(0.5, 1.035, f"$y={coeffs[0]:.2f}x{coeffs[1]:+.2f}$\n"
                         rf"$r={r_mean:.2f}\pm{r_std:.2f}$",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=13, linespacing=1.15)
    lo, hi = np.min(x-xe), np.max(x+xe)
    span = hi-lo
    ax.set_xlim(lo-0.11*span, hi+0.12*span)
    yl, yh = np.min(yq-yqe), np.max(yq+yqe)
    ys = yh-yl
    ax.set_ylim(yl-0.11*ys, yh+0.11*ys)
    style_axes(ax)
    # Override any smaller defaults applied by the legacy style function.
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.tick_params(axis="both", which="major", labelsize=12.5, pad=3,
                   labelleft=show_ylabel, direction="in", top=True, right=True)
    ax.tick_params(which="minor", direction="in", top=True, right=True)
    ax.set_box_aspect(None)
    return r_mean, r_std


def _make_plot(rows, yq, yqe, names, panels, rng, stem):
    n = len(panels)
    # Explicit axes geometry avoids any global figstyle resize. A fixed 8-inch
    # canvas matches a typical rotated thesis text block, not a 15-inch poster.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    with plt.rc_context(THESIS_RC):
        fig = Figure(figsize=(8.0, 4.15) if n > 1 else (5.5, 4.7))
        FigureCanvasAgg(fig)
        left, right, gap = (0.095, 0.985, 0.047) if n > 1 else (0.15, 0.96, 0.0)
        width = (right-left-(n-1)*gap)/n
        bottom, height = (0.16, 0.55) if n > 1 else (0.15, 0.49)
        axs = []
        for i, (key, xlabel) in enumerate(panels):
            ax = fig.add_axes([left+i*(width+gap), bottom, width, height],
                              sharey=axs[0] if axs else None)
            fig7_panel(ax, rows, yq, yqe, names, key, xlabel, rng, show_ylabel=(i==0))
            axs.append(ax)
        # Only one key, outside all three axes; no labels, white boxes or
        # connecting lines obscure the data or regression. Matplotlib fills
        # columns first, so transpose the order to read left-to-right.
        handles = [Line2D([], [], marker=GALAXY_STYLES[number]["marker"],
                          color=GALAXY_STYLES[number]["color"], linestyle="none",
                          markersize=GALAXY_STYLES[number].get("size", 7.2),
                          markeredgewidth=GALAXY_STYLES[number].get("edge", 1.1),
                          markerfacecolor=GALAXY_STYLES[number]["mfc"],
                          markeredgecolor=GALAXY_STYLES[number]["color"],
                          label=f"NGC {number}")
                   for number in sorted(_galaxy_number(name) for name in names)]
        handles.append(Line2D([], [], color="red", lw=2.2, label="Linear fit"))
        ncol = 4 if n > 1 else 3
        handles = [h for col in range(ncol) for h in handles[col::ncol]]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                   ncol=ncol, frameon=False, fontsize=12.5, columnspacing=1.15,
                   handlelength=1.5, handletextpad=0.45, labelspacing=0.35,
                   borderaxespad=0.15)
        fig.savefig(f"{stem}.png", dpi=600)
        fig.savefig(f"{stem}.pdf", dpi=600)
        if stem == "toomre_clean_fig7":
            fig.savefig("fig2_7_readable.pdf", dpi=600)  # latest thesis LaTeX filename
        fig.clear()


def main():
    rows, tests = combine_galaxies("toomre_clean_NGC*.json", out_prefix="toomre_clean_summary")
    if len(rows) != 7 or len({r['galaxy'] for r in rows}) != 7:
        raise ValueError("Expected seven distinct galaxy JSON results before producing Figure 2.7.")
    names = [r["galaxy"].replace("NGC", "NGC ") for r in rows]
    yq = np.array([r["medians"][PRIMARY_Q]["median"] for r in rows], dtype=float)
    yqe = np.array([r["medians"][PRIMARY_Q]["err"] for r in rows], dtype=float)
    rng = np.random.default_rng(42)
    _make_plot(rows, yq, yqe, names, PANELS[:3], rng, "toomre_clean_fig7")
    for key, lbl in PANELS:
        _make_plot(rows, yq, yqe, names, [(key, lbl)], rng, f"toomre_clean_q_vs_{key}")
    print("Wrote Figure 2.7 and the four single-panel plots as PNG (600 dpi) and PDF.")

    # Existing scientific checks, unchanged.
    print("\nR_disc check (CO disc edge from the filling-fraction profile vs adopted R_disc; tolerance one beam)")
    for r in rows:
        rc = r.get("R_disc_check", {})
        print(f"  {r['galaxy']}: R_disc = {r['R_disc']:.1f} pc, measured edge = {rc.get('R_edge_pc', float('nan')):.1f} pc,"
              f" noise-speck filling {rc.get('f_bg', float('nan'))} -> {rc.get('status', 'n/a')}")
    def _edge_uncertain(r):
        return str(r.get("R_disc_check", {}).get("edge_status", "")).startswith("no background")
    bad = [r['galaxy'] for r in rows if r.get('R_disc_check', {}).get('status', 'OK') != 'OK' and not _edge_uncertain(r)]
    soft = [r['galaxy'] for r in rows if r.get('R_disc_check', {}).get('status', 'OK') != 'OK' and _edge_uncertain(r)]
    if bad:
        print("  ACTION: inspect the R_disc discrepancy for " + ", ".join(bad) + "; do not change an adopted radius automatically.")
    if soft:
        print("  NOTE: " + ", ".join(soft) + ": field of view ends near the disc, so the edge is measured "
              "relative to the disc's own filling and shifts with R_disc; quote it as a range, no rerun needed.")
    if glob.glob("robust_inner_beam/toomre_clean_NGC*.json"):
        rb, tb = combine_galaxies("robust_inner_beam/toomre_clean_NGC*.json", out_prefix="robust_inner_beam/toomre_clean_summary")
        print(f"\nInner-cut robustness: median {PRIMARY_Q}, nominal (R > R_SoI) vs innermost beam excluded "
              f"(flag if |change| > {100*INNER_CUT_TOLERANCE:.0f}%)")
        base = {r['galaxy']: r for r in rows}
        changes = {}
        for r in rb:
            q0 = base[r['galaxy']]['medians'][PRIMARY_Q]['median']
            q1 = r['medians'][PRIMARY_Q]['median']
            changes[r['galaxy']] = q1/q0-1
            flag = "  <-- innermost beam matters" if abs(changes[r['galaxy']]) > INNER_CUT_TOLERANCE else ""
            print(f"  {r['galaxy']}: {q0:.3g} -> {q1:.3g} ({100*changes[r['galaxy']]:+.1f}%){flag}")
        worst = max(changes.values(), key=abs) if changes else 0.0
        if abs(worst) > INNER_CUT_TOLERANCE:
            print("  RECOMMENDATION: adopt R > max(R_SoI, beam FWHM) as the nominal cut (use robust_inner_beam/"
                  " outputs for the tables) and state this in Section 3.1.")
        else:
            print(f"  RECOMMENDATION: keep R > R_SoI. Section 3.1 sentence: excluding the innermost beam changes "
                  f"median {PRIMARY_Q} by at most {100*abs(worst):.0f} per cent.")
        with open("inner_cut_robustness.json", "w") as fh:
            json.dump(dict(fractional_change_median_QT=changes, tolerance=INNER_CUT_TOLERANCE), fh, indent=2)


if __name__ == "__main__":
    main()
