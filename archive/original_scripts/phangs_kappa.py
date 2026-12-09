#!/usr/bin/env python3
"""
phangs_kappa.py : ETG vs PHANGS epicyclic frequency comparison (original item 6).

Tests the claim that the high Q_T of the ETGs is set by a high kappa, by computing
kappa for the PHANGS-ALMA star-forming galaxies from their published CO rotation
curves and comparing at matched galactocentric radius.

Input
-----
1. Lang et al. (2020, ApJ 897, 122) Table D1, the tabulated rotation curves of 67
   PHANGS galaxies (150 pc bins). Download the machine-readable table from
   https://www.phangs.org/data (or the ApJ article page) and save it next to this
   script as  phangs_rotation_curves.txt  (MRT/CDS, CSV or whitespace table all work).
   If the column names are not recognised, set COLUMNS below.
2. toomre_clean_NGC*_spaxels.npz written by the seven Call scripts (analyse_galaxy).

Output
------
phangs_kappa_comparison.csv    per ETG: median kappa of ETG and PHANGS in the same window
phangs_kappa_comparison.json   galaxy-level Mann-Whitney test in a fixed common window
phangs_kappa_profiles.png      kappa(R) for the 7 ETGs over the PHANGS distribution

Method
------
kappa = sqrt(2) V/R sqrt(1 + dlnV/dlnR), the same expression used for the ETGs.
dlnV/dlnR is taken from the tabulated curve with np.gradient; bins with
1 + dlnV/dlnR <= 0 (noise, bar streaming) are dropped.

Caveats to state in the paper
-----------------------------
* PHANGS curves are azimuthally averaged gas tangential velocities, not model
  circular velocities; ETG kappa comes from the MGE mass model. Asymmetric drift in
  cold molecular gas is small, but bar streaming in the PHANGS inner kpc is not.
* The PHANGS curves are sampled in 150 pc bins, so kappa inside ~300 pc is
  resolution-limited. The fixed comparison window starts at 150 pc for that reason.
"""
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

PHANGS_FILE = "phangs_rotation_curves.txt"
# Override the automatic column detection if needed, e.g.
# COLUMNS = dict(galaxy="ID", radius="Rad", vrot="Vrot", radius_unit="kpc")
COLUMNS = None
WINDOW_PC = (150.0, 500.0)      # fixed common window for the galaxy-level test
MIN_BINS = 2                    # minimum kappa values in a window to use a galaxy
ETG_BIN_PC = 25.0               # radial binning of the ETG spaxel kappa


def read_phangs(path, columns=None):
    """Return {galaxy: (R_pc, V_kms)} from the Lang+20 table."""
    from astropy.table import Table
    tab = None
    for fmt in ("ascii.mrt", "ascii.cds", "ascii.csv", "ascii"):
        try:
            tab = Table.read(path, format=fmt)
            if len(tab.colnames) >= 3:
                break
        except Exception:
            tab = None
    if tab is None:
        raise IOError(f"could not read {path}")

    names = tab.colnames
    if columns:
        cg, cr, cv = columns["galaxy"], columns["radius"], columns["vrot"]
        runit = columns.get("radius_unit")
    else:
        low = {n: n.lower() for n in names}
        cg = next(n for n in names if tab[n].dtype.kind in "US")
        cr = next(n for n in names if re.match(r"^(r|rad|radius|rgal|r_?kpc|r_?pc)", low[n]))
        cv = next(n for n in names if re.match(r"^v", low[n]) and not low[n].startswith("e_"))
        runit = None
    unit = str(tab[cr].unit or runit or "").lower()
    R = np.asarray(tab[cr], dtype=float)
    if "kpc" in unit or (unit == "" and np.nanmax(R) < 100):
        R = R * 1e3                                   # kpc -> pc
    elif "arcsec" in unit:
        raise ValueError("radius column is in arcsec; convert with the PHANGS distances first")
    V = np.asarray(tab[cv], dtype=float)
    gal = np.asarray(tab[cg]).astype(str)
    print(f"PHANGS table: {len(tab)} rows, galaxy='{cg}', radius='{cr}' "
          f"(interpreted as pc after conversion), vrot='{cv}'")
    out = {}
    for g in np.unique(gal):
        s = (gal == g) & np.isfinite(R) & np.isfinite(V) & (R > 0) & (V > 0)
        if s.sum() >= 3:
            o = np.argsort(R[s])
            out[g] = (R[s][o], V[s][o])
    return out


def kappa_from_curve(R, V):
    """kappa in km/s/pc, NaN where 1 + dlnV/dlnR <= 0."""
    beta = np.gradient(np.log(V), np.log(R))
    with np.errstate(invalid="ignore"):
        k = np.sqrt(2.0) * V / R * np.sqrt(1.0 + beta)
    k[~np.isfinite(k) | (1.0 + beta <= 0)] = np.nan
    return k


def median_in(R, y, lo, hi):
    s = (R >= lo) & (R <= hi) & np.isfinite(y)
    return (float(np.median(y[s])) if s.sum() >= MIN_BINS else np.nan), int(s.sum())


def curve_median_in(R, k, lo, hi, n=25, min_cover=0.5):
    """
    Median of a tabulated kappa(R) curve over [lo, hi], evaluated on a log grid by
    log-log interpolation between the 150 pc bins (no extrapolation). Needed because
    some ETG windows (NGC 1574: 150-231 pc) are narrower than the PHANGS bin spacing.
    """
    ok = np.isfinite(k) & (k > 0)
    if ok.sum() < 2:
        return np.nan, 0
    Rk, kk = R[ok], k[ok]
    grid = np.geomspace(lo, hi, n)
    grid = grid[(grid >= Rk.min()) & (grid <= Rk.max())]
    if grid.size < max(2, int(np.ceil(min_cover * n))):   # curve must cover the window
        return np.nan, 0
    vals = np.exp(np.interp(np.log(grid), np.log(Rk), np.log(kk)))
    return float(np.median(vals)), int(grid.size)


def etg_profile(R, k, bin_pc=ETG_BIN_PC, min_n=3):
    """ETG kappa(R) as the median kappa in bin_pc-wide radial bins, so that ETG and
    PHANGS medians are taken the same way (over radius, not over spaxels)."""
    ok = np.isfinite(R) & np.isfinite(k) & (k > 0)
    R, k = R[ok], k[ok]
    edges = np.arange(np.floor(R.min() / bin_pc) * bin_pc, R.max() + bin_pc, bin_pc)
    rc, km = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (R >= a) & (R < b)
        if s.sum() >= min_n:
            rc.append(np.median(R[s])); km.append(np.median(k[s]))
    return np.array(rc), np.array(km)


def irwin_hall_p(u):
    """One-sided p that the mean of n uniform percentiles is >= the observed mean."""
    from math import comb, factorial, floor
    u = np.asarray(u, float)
    n_u, xs = u.size, u.size - u.sum()
    return float(sum((-1) ** j * comb(n_u, j) * (xs - j) ** n_u
                     for j in range(0, floor(xs) + 1)) / factorial(n_u))


def resolution_matched(phangs, etg):
    """Repeat the per-ETG comparison with ETG kappa(R) measured from a 150 pc rotation
    curve of the forward-modelled disc (forward_model_smearing.py), i.e. at the PHANGS
    resolution and sampling. Returns the rows and the matched-window test."""
    rows = []
    for g, e in etg.items():
        f = f"toomre_clean_{g}_kappa150.npz"
        if not os.path.exists(f):
            continue
        d = np.load(f)
        lo, hi = max(e["R_soi"], WINDOW_PC[0]), e["R_disc"]
        ke, ne = curve_median_in(d["R"], d["kappa150"], lo, hi)
        kp = np.array([x for x in (curve_median_in(R, k, lo, hi)[0] for R, k in phangs.values())
                       if np.isfinite(x)])
        rows.append(dict(galaxy=g, window_lo_pc=lo, window_hi_pc=hi, kappa_ETG_150pc=ke,
                         N_grid=ne, N_PHANGS=len(kp),
                         kappa_PHANGS_median=float(np.median(kp)) if len(kp) else np.nan,
                         ratio=ke / np.median(kp) if len(kp) else np.nan,
                         frac_PHANGS_below=float(np.mean(kp < ke)) if len(kp) and np.isfinite(ke) else np.nan))
    if not rows:
        return rows, None
    with open("phangs_kappa_comparison_150pc.csv", "w") as fh:
        keys = list(rows[0])
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    u = np.array([min(r["frac_PHANGS_below"], r["N_PHANGS"] / (r["N_PHANGS"] + 1.0))
                  for r in rows if np.isfinite(r["frac_PHANGS_below"])])
    test = dict(N_ETG=int(u.size), mean_percentile=float(u.mean()) if u.size else np.nan,
                min_percentile=float(u.min()) if u.size else np.nan,
                p_one_sided=irwin_hall_p(u) if u.size else np.nan,
                excluded=[r["galaxy"] for r in rows if not np.isfinite(r["frac_PHANGS_below"])])
    json.dump(dict(rows=rows, matched_window_test=test),
              open("phangs_kappa_comparison_150pc.json", "w"), indent=2, default=float)
    return rows, test


def load_etgs():
    etg = {}
    for f in sorted(glob.glob("toomre_clean_NGC*_spaxels.npz")):
        g = re.search(r"(NGC\d{4})", f).group(1)
        d = np.load(f)
        meta = json.load(open(f"toomre_clean_{g}.json"))
        etg[g] = dict(R=d["R"], kappa=d["kappa"], R_soi=meta["R_soi"], R_disc=meta["R_disc"])
    if not etg:
        raise IOError("no toomre_clean_NGC*_spaxels.npz found: run the Call scripts first")
    return etg


def main():
    if not os.path.exists(PHANGS_FILE):
        raise SystemExit(f"{PHANGS_FILE} not found. Download Lang et al. (2020) Table D1 from "
                         "https://www.phangs.org/data and save it under that name.")
    phangs = {g: (R, kappa_from_curve(R, V)) for g, (R, V) in read_phangs(PHANGS_FILE, COLUMNS).items()}
    etg = load_etgs()

    # 1. Per ETG: its own window [max(R_SoI, 150 pc), R_disc]
    rows = []
    for g, e in etg.items():
        lo, hi = max(e["R_soi"], WINDOW_PC[0]), e["R_disc"]
        Re, kpe = etg_profile(e["R"], e["kappa"])
        ke, ne = curve_median_in(Re, kpe, lo, hi)
        kp = [curve_median_in(R, k, lo, hi)[0] for R, k in phangs.values()]
        kp = np.array([x for x in kp if np.isfinite(x)])
        rows.append(dict(galaxy=g, window_lo_pc=lo, window_hi_pc=hi, kappa_ETG=ke, N_grid=ne,
                         N_PHANGS=len(kp),
                         kappa_PHANGS_median=float(np.median(kp)) if len(kp) else np.nan,
                         kappa_PHANGS_p16=float(np.percentile(kp, 16)) if len(kp) else np.nan,
                         kappa_PHANGS_p84=float(np.percentile(kp, 84)) if len(kp) else np.nan,
                         ratio=ke / np.median(kp) if len(kp) else np.nan,
                         frac_PHANGS_below=float(np.mean(kp < ke)) if len(kp) else np.nan))
    with open("phangs_kappa_comparison.csv", "w") as fh:
        keys = list(rows[0])
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

    # 2a. Galaxy-level test with matched windows: under the null hypothesis that the ETGs
    # are drawn from the PHANGS kappa distribution, each ETG's percentile u_i within PHANGS
    # (in its own window) is uniform on [0, 1]. Test statistic: the mean percentile.
    # An empirical percentile of exactly 1 has zero probability under the uniform null, so
    # each is capped at N/(N+1), the largest value the rank among N PHANGS galaxies allows.
    u = np.array([min(r["frac_PHANGS_below"], r["N_PHANGS"] / (r["N_PHANGS"] + 1.0))
                  for r in rows if np.isfinite(r["frac_PHANGS_below"])])
    p_matched = irwin_hall_p(u)
    n_u = u.size
    matched = dict(N_ETG=int(n_u), mean_percentile=float(u.mean()),
                   min_percentile=float(u.min()), p_one_sided=p_matched, p_is_upper_limit=False)

    # 2b. Fixed common window, only ETGs whose CO disc covers >= 90% of it (in log R)
    lo, hi = WINDOW_PC
    ke = {g: curve_median_in(*etg_profile(e["R"], e["kappa"]), lo, hi, min_cover=0.9)[0]
          for g, e in etg.items()}
    kp = {g: curve_median_in(R, k, lo, hi, min_cover=0.9)[0] for g, (R, k) in phangs.items()}
    a = np.array([v for v in ke.values() if np.isfinite(v)])
    b = np.array([v for v in kp.values() if np.isfinite(v)])
    test = dict(window_pc=WINDOW_PC, N_ETG=len(a), N_PHANGS=len(b),
                median_kappa_ETG=float(np.median(a)) if len(a) else np.nan,
                median_kappa_PHANGS=float(np.median(b)) if len(b) else np.nan,
                ETG_used=[g for g, v in ke.items() if np.isfinite(v)], matched_window_test=matched)
    if len(a) >= 3 and len(b) >= 3:
        u, p = mannwhitneyu(a, b, alternative="greater")
        test.update(mannwhitney_U=float(u), p_one_sided_ETG_greater=float(p),
                    ratio_of_medians=float(np.median(a) / np.median(b)))
    json.dump(test, open("phangs_kappa_comparison.json", "w"), indent=2, default=float)
    rows150, test150 = resolution_matched(phangs, etg)

    # 3. Figure (kappa(R) paper style: galaxy colours, 16-84 per cent bands)
    from toomre_corrections import GALAXY_COLORS, PAPER_RC, style_axes, binned_profile
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(10, 8))
        # PHANGS: median and 16-84 per cent envelope across galaxies on a common log grid
        grid = np.geomspace(75.0, 5000.0, 60)
        stack = []
        for R, k in phangs.values():
            ok = np.isfinite(k) & (k > 0)
            if ok.sum() < 2:
                continue
            v = np.full(grid.size, np.nan)
            inr = (grid >= R[ok].min()) & (grid <= R[ok].max())
            v[inr] = np.exp(np.interp(np.log(grid[inr]), np.log(R[ok]), np.log(k[ok])))
            stack.append(v)
        stack = np.array(stack)
        enough = np.sum(np.isfinite(stack), axis=0) >= 5
        with np.errstate(all="ignore"):
            p16, p50, p84 = (np.nanpercentile(stack, q, axis=0) for q in (16, 50, 84))
        ax.fill_between(grid[enough], p16[enough], p84[enough], color="0.6", alpha=0.25)
        ax.plot(grid[enough], p50[enough], color="0.3", lw=2, ls="--",
                label=f"PHANGS (N = {len(stack)})")
        for g, e in etg.items():
            col = GALAXY_COLORS.get(g, "k")
            edges = np.geomspace(max(e["R_soi"], 1.0), e["R_disc"], 25)
            rc, med, p_lo, p_hi = binned_profile(e["R"], e["kappa"], edges)
            if rc.size:
                ax.plot(rc, med, color=col, lw=2, label=g)
                ax.fill_between(rc, p_lo, p_hi, color=col, alpha=0.25)
        ax.axvspan(*WINDOW_PC, color="k", alpha=0.05, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("R (pc)")
        ax.set_ylabel(r"$\kappa$ (km s$^{-1}$ pc$^{-1}$)")
        ax.legend(frameon=False, ncol=2)
        style_axes(ax, grid=False)
        fig.tight_layout()
        fig.savefig("phangs_kappa_profiles.png", dpi=300)
        plt.close(fig)

    print("\nPer-ETG window [max(R_SoI,150 pc), R_disc]: kappa_ETG / median kappa_PHANGS")
    for r in rows:
        print(f"  {r['galaxy']}: {r['kappa_ETG']:.3g} vs {r['kappa_PHANGS_median']:.3g} "
              f"(ratio {r['ratio']:.2f}; above {100 * r['frac_PHANGS_below']:.0f}% of {r['N_PHANGS']} PHANGS)")
    print(f"\nMatched-window test (all ETGs): mean percentile within PHANGS {matched['mean_percentile']:.3f} "
          f"(minimum {matched['min_percentile']:.2f}, N = {matched['N_ETG']}); one-sided p "
          f"{'<' if matched['p_is_upper_limit'] else '='} {matched['p_one_sided']:.2g}")
    if "p_one_sided_ETG_greater" in test:
        print(f"\nFixed window {lo:.0f}-{hi:.0f} pc: median kappa ETG {test['median_kappa_ETG']:.3g}, "
              f"PHANGS {test['median_kappa_PHANGS']:.3g} (x{test['ratio_of_medians']:.2f}); "
              f"Mann-Whitney one-sided p = {test['p_one_sided_ETG_greater']:.3g} "
              f"(N = {test['N_ETG']} vs {test['N_PHANGS']}; ETGs covering >= 90% of the window: "
              f"{', '.join(test['ETG_used'])})")
    print("Wrote phangs_kappa_comparison.csv, phangs_kappa_comparison.json, phangs_kappa_profiles.png")
    if test150 is None:
        print("\n(No toomre_clean_<NGC>_kappa150.npz: run forward_model_smearing.py for the "
              "150 pc resolution-matched comparison.)")
    else:
        print("\nResolution-matched (ETG kappa from a 150 pc rotation curve of the forward model):")
        for r in rows150:
            if np.isfinite(r["kappa_ETG_150pc"]):
                print(f"  {r['galaxy']}: {r['kappa_ETG_150pc']:.3g} vs {r['kappa_PHANGS_median']:.3g} "
                      f"(ratio {r['ratio']:.2f}; above {100 * r['frac_PHANGS_below']:.0f}% of "
                      f"{r['N_PHANGS']} PHANGS)")
            else:
                print(f"  {r['galaxy']}: window {r['window_lo_pc']:.0f}-{r['window_hi_pc']:.0f} pc not "
                      "covered by the 150 pc rotation curve (disc too small at this resolution)")
        if test150["N_ETG"]:
            print(f"  Matched-window test: mean percentile {test150['mean_percentile']:.3f} "
                  f"(minimum {test150['min_percentile']:.2f}, N = {test150['N_ETG']}); "
                  f"one-sided p = {test150['p_one_sided']:.2g}")
        print("Wrote phangs_kappa_comparison_150pc.csv and phangs_kappa_comparison_150pc.json")


if __name__ == "__main__":
    main()
