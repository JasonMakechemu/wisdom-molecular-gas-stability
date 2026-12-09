#!/usr/bin/env python3
"""
histogram_phangs_etg.py

Regenerates histogram_comparison_side_by_side.png (paper Fig. 8): per-galaxy
median molecular gas velocity dispersion and surface density of PHANGS
star-forming galaxies (Sun et al. 2022) compared with the seven WISDOM ETGs.

ETG values come from toomre_clean_summary.csv (written by combine_toomre_clean.py),
columns sigma_EW and Sigma_g: medians over R_SoI < R <= R_disc.

PHANGS input. Recommended: the PHANGS multiwavelength "mega-tables" v4.0
(Sun et al. 2022, AJ 164, 43; Sun et al. 2023, ApJL 945, L19), one file per galaxy,
[GALAXYNAME]_hexagon_1p5kpc.ecsv, all in PHANGS_DIR. Each row is a 1.5 kpc hexagonal
aperture holding mass-weighted averages of cloud-scale (60-150 pc) Sigma_mol and
sigma_mol, already corrected for inclination. The script picks the RES_PC columns,
takes the median over each galaxy's apertures, and prints the columns it used.

Alternatively (PHANGS_DIR = None), a single table in PHANGS_FILE, either of:
  (a) the Sun et al. (2022) sight-line / region table (CSV, ECSV or FITS), with one
      row per measurement: a galaxy name column, a resolution column (pc), a
      surface-density column (Msun pc^-2) and a velocity-dispersion column (km/s).
      The script takes the per-galaxy median at the resolution RES_PC.
  (b) a per-galaxy summary table with columns galaxy, sigma, Sigma (one row per galaxy).
Column names are detected automatically; override them below if detection fails.

Run from the folder holding toomre_clean_summary.csv and toomre_corrections.py.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from astropy.table import Table

from toomre_corrections import GALAXY_COLORS, PAPER_RC, style_axes

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
PHANGS_DIR = "phangs_megatables_v4p0"      # folder with the *_hexagon_1p5kpc.ecsv files (None: use PHANGS_FILE)
PHANGS_PATTERN = "*_hexagon_1p5kpc.ecsv"
PHANGS_FILE = "phangs_sun2022.csv"          # single-table alternative
ETG_FILE = "toomre_clean_summary.csv"
RES_PC = 60.0          # PHANGS resolution to use for format (a); 60 pc is closest to WISDOM
ALPHA_RESCALE = 1.0    # multiply PHANGS Sigma by this to match our alpha_CO (see printout and notes)
OUR_ALPHA_CO21 = 4.35 / 0.7   # our alpha_CO(2-1), Msun pc^-2 (K km/s)^-1
# Per-aperture rescaling to our alpha_CO: set to the name of an alpha_CO(2-1) column in the
# mega-tables (the script lists candidate alpha columns); None = no per-aperture rescaling.
ALPHA_COL = None
OUT = "histogram_comparison_side_by_side.png"

# Set to a column name to override automatic detection (None = auto)
COL_GAL, COL_RES, COL_SURF, COL_DISP = None, None, None, None

CANDIDATES = {
    "gal":  ["galaxy", "gal", "name", "id", "object", "obj"],
    "res":  ["resolution", "res", "res_pc", "beam", "scale", "fwhm"],
    "surf": ["sigma_mol", "surfdens", "surf_dens", "sigma_gas", "sigmamol",
             "surface_density", "sigma_mol_pix", "Sigma"],
    "disp": ["vdisp_mol", "vdisp", "sigma_v", "veldisp", "vel_disp", "disp",
             "sigma_vel", "sigma"],
}


def _find(colnames, key, override):
    if override:
        return override
    low = {c.lower(): c for c in colnames}
    for cand in CANDIDATES[key]:
        if cand in colnames:          # exact (case-sensitive) first: Sigma vs sigma
            return cand
        if cand.lower() in low and key not in ("surf", "disp"):
            return low[cand.lower()]
    # substring match as a last resort
    for c in colnames:
        cl = c.lower()
        if key == "surf" and ("surf" in cl or ("sigma" in cl and "mol" in cl and "v" not in cl)):
            return c
        if key == "disp" and ("disp" in cl or "vdisp" in cl):
            return c
        if key == "res" and ("res" in cl or "beam" in cl):
            return c
    return None


def load_phangs(path):
    t = Table.read(path)
    cols = t.colnames
    g = _find(cols, "gal", COL_GAL)
    s = _find(cols, "surf", COL_SURF)
    d = _find(cols, "disp", COL_DISP)
    r = _find(cols, "res", COL_RES)
    if g is None or s is None or d is None:
        raise KeyError(f"could not identify columns in {path}: {cols}. "
                       "Set COL_GAL / COL_SURF / COL_DISP at the top of the script.")
    names = np.array([str(x).strip().upper().replace(" ", "") for x in t[g]])
    surf = np.asarray(t[s], dtype=float) * ALPHA_RESCALE
    disp = np.asarray(t[d], dtype=float)
    if r is not None and len(np.unique(names)) < len(names):
        res = np.asarray(t[r], dtype=float)
        avail = np.unique(res[np.isfinite(res)])
        use = avail[np.argmin(np.abs(avail - RES_PC))]
        keep = res == use
        print(f"PHANGS: per-measurement table; using resolution {use:g} pc "
              f"(available: {', '.join(f'{a:g}' for a in avail)})")
        names, surf, disp = names[keep], surf[keep], disp[keep]
    ok = np.isfinite(surf) & np.isfinite(disp) & (surf > 0) & (disp > 0)
    names, surf, disp = names[ok], surf[ok], disp[ok]
    gals = np.unique(names)
    med_s = np.array([np.median(disp[names == n]) for n in gals])
    med_S = np.array([np.median(surf[names == n]) for n in gals])
    print(f"PHANGS: {len(gals)} galaxies (columns: galaxy={g}, Sigma={s}, sigma={d}, res={r})")
    return gals, med_s, med_S


def _pick(cols, must, avoid=("e_", "err", "unc")):
    """Column containing every string in `must` (case-insensitive); prefer sight-line ('pix')
    measurements over cloud-catalogue ones, and shorter names."""
    c = [n for n in cols if all(m in n.lower() for m in must)
         and not any(n.lower().lstrip("<").startswith(a) or a in n.lower() for a in avoid)]
    c.sort(key=lambda n: (0 if "pix" in n.lower() else 1, len(n)))
    return c


def load_phangs_dir(folder):
    import glob, os, re
    files = sorted(glob.glob(os.path.join(folder, PHANGS_PATTERN)))
    if not files:
        raise SystemExit(f"no {PHANGS_PATTERN} files in {folder}")
    res = f"{int(RES_PC)}pc"
    gals, med_s, med_S, chosen = [], [], [], None
    for f in files:
        t = Table.read(f)
        cols = t.colnames
        surf = COL_SURF or (_pick(cols, ("sigma_mol", res)) or [None])[0]
        disp = COL_DISP or (_pick(cols, ("vdisp_mol", res)) or [None])[0]
        if surf is None or disp is None:
            print(f"  {os.path.basename(f)}: no {res} Sigma_mol / vdisp_mol columns, skipped")
            continue
        if chosen is None:
            chosen = (surf, disp)
            print(f"PHANGS mega-tables: Sigma column '{surf}' [{t[surf].unit}], "
                  f"dispersion column '{disp}' [{t[disp].unit}]")
            print("  other candidates: Sigma " + str(_pick(cols, ("sigma_mol", res))[1:4])
                  + ", dispersion " + str(_pick(cols, ("vdisp_mol", res))[1:4]))
            alph = [n for n in cols if "alpha" in n.lower() and "co" in n.lower()]
            print(f"  alpha_CO columns present: {alph if alph else 'none'}"
                  + (f" (median in first table: " + ", ".join(
                      f"{n}={np.nanmedian(np.asarray(t[n], float)):.3g}" for n in alph) + ")" if alph else ""))
        S = np.asarray(t[surf], float) * ALPHA_RESCALE
        if ALPHA_COL:
            S = S * OUR_ALPHA_CO21 / np.asarray(t[ALPHA_COL], float)
        s = np.asarray(t[disp], float)
        ok = np.isfinite(S) & np.isfinite(s) & (S > 0) & (s > 0)
        if ok.sum() == 0:
            continue
        name = re.sub(r"_hexagon_1p5kpc\.ecsv$", "", os.path.basename(f)).upper()
        gals.append(name); med_s.append(np.median(s[ok])); med_S.append(np.median(S[ok]))
    print(f"PHANGS: {len(gals)} galaxies with {res} cloud-scale measurements")
    return np.array(gals), np.array(med_s), np.array(med_S)


def load_etg(path):
    t = Table.read(path, format="ascii.csv")
    return (list(t["galaxy"]), np.asarray(t["sigma_EW"], float), np.asarray(t["Sigma_g"], float),
            np.asarray(t["sigma_EW_err"], float), np.asarray(t["Sigma_g_err"], float))


def panel(ax, phangs_vals, etg_vals, etg_names, xlabel):
    lo = np.log10(min(phangs_vals.min(), etg_vals.min())) - 0.1
    hi = np.log10(max(phangs_vals.max(), etg_vals.max())) + 0.1
    bins = np.logspace(lo, hi, 18)
    ax.hist(phangs_vals, bins=bins, color="0.6", alpha=0.6,
            label=f"PHANGS (N = {len(phangs_vals)})")
    ax.hist(etg_vals, bins=bins, histtype="step", color="k", lw=2,
            label=f"WISDOM ETGs (N = {len(etg_vals)})")
    ymax = ax.get_ylim()[1]
    for v, n in zip(etg_vals, etg_names):
        ax.plot([v, v], [0, 0.12 * ymax], color=GALAXY_COLORS.get(n, "k"), lw=2.5)
    ax.axvline(np.median(phangs_vals), color="0.3", ls="--", lw=1.5)
    ax.axvline(np.median(etg_vals), color="k", ls=":", lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Number of galaxies", fontsize=14)
    style_axes(ax, grid=False)


def main():
    pg, p_sig, p_Sig = load_phangs_dir(PHANGS_DIR) if PHANGS_DIR else load_phangs(PHANGS_FILE)
    eg, e_sig, e_Sig, _, _ = load_etg(ETG_FILE)

    for lab, a, b in (("sigma_g", p_sig, e_sig), ("Sigma_g", p_Sig, e_Sig)):
        u, p = stats.mannwhitneyu(b, a, alternative="two-sided")
        frac = [np.mean(a < v) for v in b]
        print(f"{lab}: median PHANGS {np.median(a):.3g}, ETG {np.median(b):.3g}; "
              f"Mann-Whitney two-sided p = {p:.3g}; ETG percentiles within PHANGS: "
              + ", ".join(f"{n} {100*f:.0f}%" for n, f in zip(eg, frac)))

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        panel(axes[0], p_sig, e_sig, eg, r"Median $\rm \sigma_{g}$ ($\rm km\,s^{-1}$)")
        panel(axes[1], p_Sig, e_Sig, eg, r"Median $\rm \Sigma_{g}$ ($\rm M_\odot\,pc^{-2}$)")
        axes[0].legend(frameon=False, fontsize=11, loc="upper right")
        handles = [plt.Line2D([], [], color=GALAXY_COLORS[g], lw=2.5) for g in eg]
        axes[1].legend(handles, [g.replace("NGC", "NGC ") for g in eg], frameon=False,
                       fontsize=9, ncol=2, loc="upper right")
        fig.tight_layout()
        fig.savefig(OUT, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
