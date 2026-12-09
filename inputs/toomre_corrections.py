#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
toomre_corrections.py
=====================

Shared, galaxy-independent fixes and the *authoritative* per-galaxy analysis
for the WISDOM Toomre-Q paper. Every Functions_For_Q_*.py imports the map
helpers from here, and every Call_Functions_For_Q_*.py finishes by calling
``analyse_galaxy``. The numbers for Tables 2-6 and Fig. 7 should be taken from
the files written by ``analyse_galaxy`` / ``combine_galaxies`` (not from the
legacy prints in the Functions files).

Why a separate analysis
-----------------------
The legacy pipeline builds its statistics from flattened arrays that were
cut out, sorted and NaN-filtered in different ways, so arrays that are later
correlated with each other did not always refer to the same spaxels. Here all
statistics are computed from full-frame, pixel-aligned 2D maps with ONE joint
mask:

    R_SoI < R <= R_disc  and  sigma_EW, Sigma_g, kappa, Q_g all finite and > 0
    Stellar quantities are evaluated on their finite subset.

Conventions
-----------
* R maps are deprojected galactocentric radii in pc.
* Sigma_g is the face-on molecular gas surface density [Msun pc^-2]
  (moment 0 x alpha_CO x cos i).
* kappa in km s^-1 pc^-1.
* Beam FWHM and spaxel size are sky-plane lengths in pc.
"""

import json
import glob
import os

import numpy as np
from scipy import stats
import figstyle
figstyle.enforce_5x4()   # every figure and panel 5:4 (10:8 for large figures)

# ----------------------------------------------------------------------
# Galaxy parameters used for the joint mask and the cross-galaxy tests.
# R_soi from Table 1, R_disc from Table 4, log SFR from Table 1.
# ----------------------------------------------------------------------
# R_disc: measured CO disc edge from the filling-fraction profile (co_edge_profile,
# full run Sep 2026). Previous Table 4 values in comments.
GALAXY_PARAMS = {
    # chan_kms: channel width |CDELT3| of the cube (from the FITS headers); used by
    # forward_model_smearing.py. NGC0524 is assumed equal to the other 12m+7m CO(2-1)
    # cubes; the script reads the true value from the cube if it can find the file.
    "NGC0383": dict(R_soi=82.0,  R_disc=1061.1, log_sfr=0.001, chan_kms=1.905),
    "NGC0524": dict(R_soi=73.0,  R_disc=903.6,  log_sfr=-0.56, chan_kms=1.905),
    "NGC1574": dict(R_soi=12.0,  R_disc=187.1,  log_sfr=-0.10, chan_kms=1.905),
    "NGC3607": dict(R_soi=10.66, R_disc=1268.4, log_sfr=-0.54, chan_kms=1.905),
    "NGC4429": dict(R_soi=15.0,  R_disc=467.9,  log_sfr=-0.84, chan_kms=2.117),
    "NGC4435": dict(R_soi=1.33,  R_disc=332.2,  log_sfr=-0.84, chan_kms=1.905),
    "NGC4697": dict(R_soi=27.1,  R_disc=326.2,  log_sfr=-1.08, chan_kms=1.905),
}

G_PC = 0.004301  # pc (km/s)^2 / Msun


# ======================================================================
# Intrinsic stellar radial dispersion sigma_R(R, z=0) from JAM (round 3)
# ======================================================================

class _JamSigmaR:
    """Minimal stand-in for a jampy result: ``.model`` holds sigma_R in km/s."""
    def __init__(self, model, jam):
        self.model = model
        self.jam = jam


def mge_deproject(surf_lsun_pc2, sigma_arcsec, qobs, inc_deg, pc_per_arcsec):
    """
    Deproject an observed MGE (Cappellari 2002, eqs. 12-14).

    Returns (dens [Lsun/pc^3], sigma [pc], q_intr). Raises if any Gaussian is
    flatter than cos(i), where no intrinsic shape exists.
    """
    surf = np.asarray(surf_lsun_pc2, dtype=float)
    sig_pc = np.asarray(sigma_arcsec, dtype=float) * pc_per_arcsec
    q = np.asarray(qobs, dtype=float)
    inc = np.radians(inc_deg)
    q2 = q ** 2 - np.cos(inc) ** 2
    if np.any(q2 <= 0):
        raise ValueError(f"MGE not deprojectable at i = {inc_deg} deg: "
                         f"min q_obs = {q.min():.3f} <= cos i = {np.cos(inc):.3f}")
    qintr = np.sqrt(q2) / np.sin(inc)
    dens = surf * q / (qintr * sig_pc * np.sqrt(2 * np.pi))
    return dens, sig_pc, qintr


def jam_sigma_R(surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot,
                inc_deg, mbh, pc_per_arcsec, R_pc, ml, beta=None):
    """
    Intrinsic radial stellar velocity dispersion sigma_R in the equatorial plane
    (z = 0) at radii R_pc, from jampy.jam_axi_intr with align='sph'.

    Inputs follow the jam_axi_proj convention already used in the pipeline:
    observed MGE (Lsun/pc^2, arcsec, q_obs), mbh = M_BH / (M/L) and ml = M/L
    (jampy scales mbh by ml). With align='sph' at z = 0 the spherical r
    direction is the cylindrical R direction, so model[0] = sigma_R^2.
    Returns an object whose ``.model`` is sigma_R in km/s.
    """
    from jampy.jam_axi_intr import jam_axi_intr
    d_l, s_l, q_l = mge_deproject(surf_lum, sigma_lum, qobs_lum, inc_deg, pc_per_arcsec)
    d_p, s_p, q_p = mge_deproject(surf_pot, sigma_pot, qobs_pot, inc_deg, pc_per_arcsec)
    R_pc = np.asarray(R_pc, dtype=float)
    jam = jam_axi_intr(d_l, s_l, q_l, d_p, s_p, q_p, mbh, R_pc, np.zeros_like(R_pc),
                       align="sph", beta=beta, ml=ml, plot=False, quiet=True)
    return _JamSigmaR(np.sqrt(np.asarray(jam.model)[0]), jam)


# Primary stability diagnostic (round 5). The bulge enters through kappa (full
# potential); the naive two-fluid Q_T is kept for reference only, because for a
# pressure-supported spheroid Q_* -> 4/3.36 = 1.19 by construction.
PRIMARY_Q = "Qg"
# Legacy Functions_* figures and statistics (Combined plots, Q maps, Q vs R, correlation
# plots) use Q_g when True; set False to reproduce the naive two-fluid Q_T versions.
USE_QG_FOR_LEGACY_PLOTS = True
PRIMARY_LABEL = r"Q_{\rm g}"


def midplane_stellar_density(R_pc, pc_per_arcsec, surf, sigma_arcsec, qobs, inc_deg, ml):
    """Stellar mass density rho_*(R, z=0) [Msun pc^-3] from the deprojected MGE."""
    dens, s_pc, _ = mge_deproject(surf, sigma_arcsec, qobs, inc_deg, pc_per_arcsec)
    R2 = np.asarray(R_pc, dtype=float) ** 2
    rho = np.zeros_like(R2)
    for d, s in zip(dens, s_pc):
        rho += d * np.exp(-R2 / (2.0 * s ** 2))
    return ml * rho


def midplane_Qstar(Qstar_map, R_pc, sigma_gas, mge):
    """
    Option 2 (sensitivity bound): stellar term restricted to stars inside the gas layer.

    Gas scale height in the stellar potential: h_g = sigma_g / sqrt(4 pi G rho_*0).
    Effective stellar column acting on the gas layer: Sigma_*,eff = 2 h_g rho_*0.
    Q_*,mid = Q_* * Sigma_* / Sigma_*,eff (same sigma_R and kappa as Q_*).
    Returns (Q_*,mid, h_g, Sigma_*,eff / Sigma_*).
    """
    R_pc = np.asarray(R_pc, dtype=float)
    rho0 = midplane_stellar_density(R_pc, mge["pc_per_arcsec"], mge["surf"], mge["sigma"],
                                    mge["qobs"], mge["inc"], mge["ml"])
    sig_star = mge_faceon_surface_density(R_pc, mge["pc_per_arcsec"], mge["surf"], mge["sigma"],
                                          mge["qobs"], mge["ml"])
    with np.errstate(divide="ignore", invalid="ignore"):
        h_g = np.asarray(sigma_gas, dtype=float) / np.sqrt(4.0 * np.pi * G_PC * rho0)
        sig_eff = 2.0 * h_g * rho0
        q_mid = np.asarray(Qstar_map, dtype=float) * sig_star / sig_eff
        frac = sig_eff / sig_star
    return q_mid, h_g, frac


def color_range(data, kind="linear", lo=1.0, hi=99.0):
    """
    Colour-bar limits from the data: the lo-hi percentile range of the finite values
    ('linear'), of the positive values ('log', for LogNorm), or symmetric about zero
    from the hi percentile of |data| ('diverging', velocity maps).
    """
    if hasattr(data, "value") and isinstance(data, np.ndarray):      # astropy Quantity
        data = data.value
    elif not isinstance(data, np.ndarray) and hasattr(data, "data"):  # CCDData, Cutout2D, HDU
        data = data.data
    a = np.asarray(data)
    if a.dtype == object:                                             # uncertainties arrays
        from uncertainties import unumpy
        a = unumpy.nominal_values(a)
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if kind == "log":
        a = a[a > 0]
    if a.size == 0:
        return dict(vmin=None, vmax=None)
    if kind == "diverging":
        v = float(np.percentile(np.abs(a), hi))
        return dict(vmin=-v, vmax=v)
    vmin, vmax = (float(x) for x in np.percentile(a, [lo, hi]))
    if vmax <= vmin:
        vmax = vmin + (abs(vmin) if vmin else 1.0)
    return dict(vmin=vmin, vmax=vmax)


def robust_ylim(ax=None, lo=1.0, hi=99.0, pad=0.08, floor_zero=True):
    """
    Set the y-range of a data plot from what is drawn on it (lines, scatter points,
    shaded bands): lo-hi percentiles of all finite y values, padded. Starts at 0
    for non-negative linear data; uses positive values only on a log axis.
    """
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    ys = []
    for ln in ax.get_lines():
        ys.append(np.asarray(ln.get_ydata(), dtype=float).ravel())
    for c in ax.collections:
        try:
            off = np.asarray(c.get_offsets(), dtype=float)
            if off.ndim == 2 and off.shape[0] > 1:
                ys.append(off[:, 1])
                continue
            for p in c.get_paths():
                ys.append(np.asarray(p.vertices, dtype=float)[:, 1])
        except Exception:
            pass
    y = np.concatenate(ys) if ys else np.array([])
    y = y[np.isfinite(y)]
    log = ax.get_yscale() == "log"
    if log:
        y = y[y > 0]
    if y.size == 0:
        return
    a, b = np.percentile(y, [lo, hi])
    if log:
        ax.set_ylim(a / (1 + pad), b * (1 + pad))
        return
    if b <= a:
        b = a + (abs(a) if a else 1.0)
    span = b - a
    a = 0.0 if (floor_zero and a >= 0) else a - pad * span
    ax.set_ylim(a, b + pad * span)


# ======================================================================
# Paper figure style (round 9): matches Fig. 7 (Q vs kappa script) and the
# kappa(R) figure (kappa_logR_all_galaxies.py)
# ======================================================================

# Same galaxy -> colour mapping as Figures 8, 9 and 10 in the paper.
GALAXY_COLORS = {
    "NGC0383": "tab:blue", "NGC0524": "tab:orange", "NGC1574": "tab:green",
    "NGC3607": "tab:red", "NGC4429": "tab:purple", "NGC4435": "tab:brown",
    "NGC4697": "tab:pink",
}
PAPER_RC = {"mathtext.fontset": "stix", "font.family": "STIXGeneral"}


def style_axes(ax, grid=True):
    """Fig. 7 axis style: grid, minor ticks, inward ticks on all four sides."""
    if grid:
        ax.grid(True)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax.tick_params(axis="both", which="major", length=6)
    ax.tick_params(axis="both", which="minor", length=3)


def binned_profile(R, y, edges, min_n=3):
    """Median and 16th/84th percentiles of y in radial bins (bins with >= min_n points)."""
    idx = np.digitize(R, edges)
    rc, med, lo, hi = [], [], [], []
    for j in range(1, len(edges)):
        v = y[(idx == j) & np.isfinite(y)]
        if v.size >= min_n:
            rc.append(0.5 * (edges[j - 1] + edges[j]))
            med.append(np.median(v))
            lo.append(np.percentile(v, 16))
            hi.append(np.percentile(v, 84))
    return tuple(np.array(a) for a in (rc, med, lo, hi))


# Tolerances for the automatic checks (round 3)
INNER_CUT_TOLERANCE = 0.10   # |change in median Q_g| above which the innermost beam matters
DECOMP_CROSS_LIMIT = 0.50    # |cross term| / Var(ln Q_g) above which shares are not quoted
SMEAR_ROBUST_FRACTION = 0.5  # robust sample: sigma_bs < this x sigma_EW


# ======================================================================
# Map helpers (imported by the Functions_For_Q_*.py files)
# ======================================================================

def radial_profile_to_map(R_map, r_prof, y_prof, log=True):
    """
    Map a radial profile y(r) onto a 2D radius map.

    Unlike ``np.interp`` with default arguments, radii outside the profile's
    range return NaN instead of being clamped to the end values. With
    ``log=True`` the interpolation is linear in (ln r, ln y), which follows
    power-law-like profiles (kappa ~ R^-1) far better than linear
    interpolation between sparse geomspace samples.
    """
    R_map = np.asarray(R_map, dtype=float)
    r = np.asarray(r_prof, dtype=float).ravel()
    y = np.asarray(y_prof, dtype=float).ravel()

    good = np.isfinite(r) & np.isfinite(y) & (r > 0)
    if log:
        good &= (y > 0)
    r, y = r[good], y[good]
    if r.size < 2:
        return np.full(R_map.shape, np.nan)

    order = np.argsort(r)
    r, y = r[order], y[order]

    out = np.full(R_map.shape, np.nan)
    inside = np.isfinite(R_map) & (R_map >= r[0]) & (R_map <= r[-1])
    if log:
        inside &= (R_map > 0)
        out[inside] = np.exp(np.interp(np.log(R_map[inside]), np.log(r), np.log(y)))
    else:
        out[inside] = np.interp(R_map[inside], r, y)
    return out


def match_cutout(full_map, reference):
    """
    Return ``full_map`` cut out exactly like ``reference``.

    ``reference`` is normally an astropy Cutout2D (then the same input position and
    shape are used, so the pixels line up one-to-one). Some Functions files return a
    plain full-frame array instead of a Cutout2D; in that case the full map is returned
    unchanged, which again lines up with the reference.
    """
    from astropy.nddata import Cutout2D
    full_map = np.asarray(full_map, dtype=float)
    if hasattr(reference, "input_position_original"):
        return Cutout2D(full_map, reference.input_position_original, reference.shape_input).data
    ref = np.asarray(getattr(reference, "data", reference))
    if ref.shape != full_map.shape:
        raise ValueError(f"cannot align map of shape {full_map.shape} with reference {ref.shape}")
    return full_map


def kappa_maps_from_profile(R_map, r_prof_pc, kappa_nominal, perturbed_kappa_list):
    """
    kappa map and its 1-sigma uncertainty map from the MGE kappa(R) profile.

    Replaces the legacy exponential surrogate (an exp decay through only the
    maximum and minimum of kappa) and the clamped np.interp. The error is half
    the 16th-84th percentile range of the Monte Carlo realisations at each
    radius, interpolated onto the map.
    """
    kappa_2d = radial_profile_to_map(R_map, r_prof_pc, kappa_nominal, log=True)

    pk = np.asarray(perturbed_kappa_list, dtype=float)
    with np.errstate(invalid="ignore"):
        p16 = np.nanpercentile(pk, 16, axis=0)
        p84 = np.nanpercentile(pk, 84, axis=0)
    err_prof = 0.5 * (p84 - p16)
    kappa_2d_error = radial_profile_to_map(R_map, r_prof_pc, err_prof, log=False)
    kappa_2d_error = np.where(np.isfinite(kappa_2d), np.abs(kappa_2d_error), np.nan)
    return kappa_2d, kappa_2d_error


def mge_faceon_surface_density(R_map_pc, pc_per_arcsec, surf_lsun_pc2, sigma_arcsec,
                               qobs, ml):
    """
    Face-on stellar mass surface density [Msun pc^-2] of an MGE model.

    Cappellari (2002) eq. 1: each Gaussian has total luminosity
    L_j = 2 pi I_j sigma_j^2 q'_j, with I_j the peak surface density (the
    ``surf`` column of an MGE table, Lsun pc^-2) and q'_j the observed axial
    ratio. Viewed face-on the same Gaussian is circular with width sigma_j, so
    its central surface density is L_j / (2 pi sigma_j^2) = I_j q'_j:

        Sigma_*(R) = (M/L) * sum_j I_j q'_j exp(-R^2 / (2 sigma_j^2))

    with R the deprojected radius in arcsec.
    """
    R_arcsec2 = (np.asarray(R_map_pc, dtype=float) / pc_per_arcsec) ** 2
    total = np.zeros_like(R_arcsec2)
    for I_j, s_j, q_j in zip(surf_lsun_pc2, sigma_arcsec, qobs):
        total += I_j * q_j * np.exp(-R_arcsec2 / (2.0 * s_j ** 2))
    return ml * total


def oort_A_profile(r_pc, vcirc):
    """Oort A(R) = 0.5 (V/R - dV/dR) [km s^-1 pc^-1] on the sorted profile grid."""
    r = np.asarray(r_pc, dtype=float).ravel()
    v = np.asarray(vcirc, dtype=float).ravel()
    order = np.argsort(r)
    r, v = r[order], v[order]
    dv = np.gradient(v, r)
    return r, 0.5 * (v / r - dv)


# ======================================================================
# Statistics
# ======================================================================

def _z_from_p(p, tau, n):
    """Two-sided z from a p-value; falls back to the asymptotic formula on underflow."""
    if p > 0 and np.isfinite(p):
        return float(stats.norm.isf(p / 2.0))
    # asymptotic Kendall variance without ties (only used when p underflows to 0)
    return float(abs(tau) * 3.0 * np.sqrt(n * (n - 1)) / np.sqrt(2.0 * (2 * n + 5)))


def kendall_with_neff(x, y, n_eff):
    """
    Kendall tau_b (tie-corrected, scipy default) with a nominal p-value and a
    beam-corrected p-value. The test statistic scales as sqrt(N), so
    z_eff = z_nominal * sqrt(N_eff / N).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return dict(tau=np.nan, p_nominal=np.nan, p_eff=np.nan, N=int(n), N_eff=float(n_eff))
    tau, p = stats.kendalltau(x, y)
    z = _z_from_p(p, tau, n)
    n_eff_c = float(min(max(n_eff, 3.0), n))
    z_eff = z * np.sqrt(n_eff_c / n)
    p_eff = float(2.0 * stats.norm.sf(z_eff))
    return dict(tau=float(tau), p_nominal=float(p), p_eff=p_eff, N=int(n), N_eff=n_eff_c)


def beam_corrected_median(values, n_eff, n_boot=1000, seed=0):
    """Median and bootstrap error, inflated by sqrt(N/N_eff) for correlated spaxels."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, n, size=(n_boot, n))], axis=1) if n <= 20000 else \
        np.array([np.median(v[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    err = float(np.std(meds)) * np.sqrt(n / max(min(n_eff, n), 1.0))
    return float(np.median(v)), err


def half_spread(values):
    """(P84 - P16) / 2, as reported in Table 4."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    p16, p84 = np.percentile(v, [16, 84])
    return float(0.5 * (p84 - p16))


def qg_log_variance_decomposition(sigma_g, kappa, Sigma_g):
    """
    Exact decomposition of Var(ln Q_g).

    Because sigma_EW = I_CO / (sqrt(2 pi) T_peak) and Sigma_g = alpha_CO I_CO cos i,
    I_CO cancels:  ln Q_g = ln kappa - ln T_peak + const, with
    ln T_peak = ln Sigma_g - ln sigma_EW + const. Hence

        Var(ln Q_g) = Var(ln kappa) + Var(ln T_peak) - 2 Cov(ln kappa, ln T_peak)

    The three returned shares sum to 1.
    """
    s = np.asarray(sigma_g, dtype=float)
    k = np.asarray(kappa, dtype=float)
    S = np.asarray(Sigma_g, dtype=float)
    ok = np.isfinite(s) & np.isfinite(k) & np.isfinite(S) & (s > 0) & (k > 0) & (S > 0)
    ls, lk, lS = np.log(s[ok]), np.log(k[ok]), np.log(S[ok])
    lt = lS - ls
    var_q = float(np.var(lk - lt))
    var_k = float(np.var(lk))
    var_t = float(np.var(lt))
    cross = float(-2.0 * np.cov(lk, lt, bias=True)[0, 1])
    out = dict(N=int(ok.sum()), var_lnQg=var_q, var_lnkappa=var_k, var_lnTpeak=var_t,
               cross_term=cross)
    if var_q > 0:
        out.update(share_kappa=var_k / var_q, share_Tpeak=var_t / var_q,
                   share_cross=cross / var_q)
        # Shares are only interpretable when the covariance term is modest; when kappa
        # and T_peak are strongly (anti-)correlated the individual shares exceed 100%.
        out["reliable"] = bool(abs(cross / var_q) <= DECOMP_CROSS_LIMIT)
    return out


def subunity_summary(R, qt, R_soi, beam_pc):
    """
    Fraction of spaxels with Q_T < 1, the outer edge of the last one-beam
    radial bin whose median Q_T is below 1, and the fraction below 1 beyond it.
    """
    R = np.asarray(R, dtype=float)
    q = np.asarray(qt, dtype=float)
    ok = np.isfinite(R) & np.isfinite(q)
    R, q = R[ok], q[ok]
    if R.size == 0:
        return dict(frac_below_1=np.nan, r_cross_pc=np.nan, frac_below_1_beyond=np.nan)
    edges = np.arange(R_soi, R.max() + beam_pc, beam_pc)
    below = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (R >= a) & (R < b)
        if sel.any() and np.median(q[sel]) < 1:
            below.append(b)
    r_cross = max(below) if below else float(R_soi)
    beyond = q[R > r_cross]
    return dict(frac_below_1=float(np.mean(q < 1)),
                r_cross_pc=float(r_cross),
                frac_below_1_beyond=float(np.mean(beyond < 1)) if beyond.size else np.nan)


def beam_smearing_map(mom1_kms, pixel_pc, beam_fwhm_pc):
    """
    Beam-smearing broadening per spaxel from the observed moment-1 gradient. For a
    linear velocity gradient across a Gaussian beam of FWHM B, the line-of-sight
    velocities are spread with dispersion |grad v| sigma_beam, where
    sigma_beam = B / (2 sqrt(2 ln 2)) = B / 2.355:
        sigma_bs = |grad v| B / (2 sqrt(2 ln 2)).
    (The previous B / sqrt(12) is the top-hat-beam value, 1.47 times smaller.)
    Moment 1 is itself beam-smoothed, so central gradients are underestimated.
    """
    v = np.asarray(mom1_kms, dtype=float)
    gy, gx = np.gradient(v, pixel_pc)
    return np.hypot(gx, gy) * beam_fwhm_pc / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# ======================================================================
# Per-galaxy analysis
# ======================================================================

def _rdisc_check(diag, R_disc, beam_pc):
    """
    Compare the adopted R_disc with the measured CO disc edge (co_edge_profile).
    Flags a mismatch larger than one beam.
    """
    e = diag.get("co_edge", {})
    r = e.get("R_edge_pc", np.nan)
    base = dict(R_edge_pc=r, R_disc=float(R_disc), tolerance_pc=float(beam_pc),
                f_disc=e.get("f_disc"), f_bg=e.get("f_bg"), edge_status=e.get("status"))
    if not np.isfinite(r):
        return dict(base, status="edge not measured: " + str(e.get("status")), delta_pc=np.nan)
    delta = float(r - R_disc)
    if delta > beam_pc:
        status = "R_disc too small: CO disc extends beyond it"
    elif delta < -beam_pc:
        status = "R_disc too large: CO disc ends inside it"
    else:
        status = "OK"
    return dict(base, status=status, delta_pc=delta)


def co_edge_profile(Sig, R, beam_pc, R_disc):
    """
    Measured CO disc edge from the azimuthal filling fraction f(R): the fraction
    of pixels in each one-beam annulus with finite, positive Sigma_g. Noise specks
    in the strict moment maps give a flat floor f_bg out to the field edge; the
    disc sits well above it. The edge is the outermost annulus where f exceeds the
    midpoint between the disc level (median f inside R_disc) and f_bg.
    f_bg is the median f beyond 1.5 R_disc (needs at least 3 annuli there).
    """
    co = np.isfinite(Sig) & (Sig > 0)
    ok = np.isfinite(R)
    edges = np.arange(0.0, np.nanmax(R[ok]) + beam_pc, beam_pc)
    rc, f = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ok & (R >= lo) & (R < hi)
        if sel.sum() >= 10:
            rc.append(0.5 * (lo + hi)); f.append(co[sel].mean())
    rc, f = np.array(rc), np.array(f)
    out = dict(R_edge_pc=np.nan, f_disc=np.nan, f_bg=np.nan, contrast=np.nan, status="no CO")
    if rc.size == 0:
        return out
    inside = rc <= R_disc
    f_disc = float(np.median(f[inside])) if inside.any() else float(np.max(f))
    outer = rc > 1.5 * R_disc
    f_bg = float(np.median(f[outer])) if outer.sum() >= 3 else np.nan
    out.update(f_disc=f_disc, f_bg=f_bg)
    if not np.isfinite(f_bg):
        # field of view ends near the disc: use the last annulus with f > f_disc/2
        above = np.where(f > 0.5 * f_disc)[0]
        out.update(R_edge_pc=float(rc[above[-1]] + 0.5 * beam_pc) if above.size else np.nan,
                   status="no background annuli (field edge within 1.5 R_disc); half-disc-level edge")
        return out
    out["contrast"] = f_disc - f_bg
    if f_disc - f_bg < 0.1:
        out["status"] = "no contrast between disc and background filling: inspect the moment-0 map"
        return out
    thr = f_bg + 0.5 * (f_disc - f_bg)
    above = np.where(f > thr)[0]
    out.update(R_edge_pc=float(rc[above[-1]] + 0.5 * beam_pc) if above.size else np.nan,
               status="ok")
    return out


def analyse_galaxy(galaxy, R_map_pc, sigma_ew_map, Sigma_g_faceon_map, kappa_map,
                   Qstar_map, mom1_map, pixel_pc, beam_fwhm_pc, cos_inclination,
                   r_prof_pc, vcirc_prof, R_soi=None, R_disc=None, out_dir=".",
                   make_plot=True, mge=None, kappa_err_map=None):
    """
    Authoritative per-galaxy statistics on one joint, pixel-aligned mask.

    Writes
      toomre_clean_<galaxy>.json          summary numbers (Tables 2-6, Fig. 7)
      toomre_clean_<galaxy>_spaxels.npz   aligned flat arrays for any re-plotting
      toomre_clean_<galaxy>_maps.npz      full-frame maps + V_circ(R) for the forward model
      toomre_clean_<galaxy>_QT_vs_R.png   quick-look radial profile
    and returns the summary dict.
    """
    p = GALAXY_PARAMS.get(galaxy, {})
    R_soi = float(p["R_soi"] if R_soi is None else R_soi)
    R_disc = float(p["R_disc"] if R_disc is None else R_disc)

    maps = dict(R=R_map_pc, sigma=sigma_ew_map, Sigma=Sigma_g_faceon_map,
                kappa=kappa_map, Qstar=Qstar_map, mom1=mom1_map,
                kappa_err=(np.full(np.shape(getattr(R_map_pc, "data", R_map_pc)), np.nan)
                           if kappa_err_map is None else kappa_err_map))
    maps = {k: np.asarray(getattr(v, "data", v), dtype=float) for k, v in maps.items()}
    shapes = {k: v.shape for k, v in maps.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"{galaxy}: input maps have different shapes {shapes}; "
                         "pass full-frame maps, not cutouts.")

    R, sig, Sig, kap, Qs = (maps[k] for k in ("R", "sigma", "Sigma", "kappa", "Qstar"))

    with np.errstate(divide="ignore", invalid="ignore"):
        Qg = sig * kap / (np.pi * G_PC * Sig)
        QT = 1.0 / (1.0 / Qg + 1.0 / Qs)

    # Oort A on the same radius map (NaN outside the profile range)
    r_A, A_prof = oort_A_profile(r_prof_pc, vcirc_prof)
    A_map = radial_profile_to_map(R, r_A, A_prof, log=False)

    finite_pos = lambda a: np.isfinite(a) & (a > 0)
    in_annulus = np.isfinite(R) & (R > R_soi) & (R <= R_disc)
    # Q_g needs only the gas maps and kappa; Q_* (stellar model) is not required, so a
    # spaxel without a stellar model still counts for Q_g. Stellar quantities are
    # summarised over the subset where they are finite.
    mask = (in_annulus & finite_pos(sig) & finite_pos(Sig) & finite_pos(kap) & finite_pos(Qg))

    n = int(mask.sum())
    spax_per_beam = 1.1331 * beam_fwhm_pc ** 2 / pixel_pc ** 2
    n_eff = n / spax_per_beam

    # Diagnostics on what the mask removed
    diag = dict(
        n_annulus_pixels=int(in_annulus.sum()),
        n_annulus_with_CO=int((in_annulus & finite_pos(Sig)).sum()),
        n_annulus_CO_without_kappa=int((in_annulus & finite_pos(Sig) & ~finite_pos(kap)).sum()),
        n_annulus_CO_without_Qstar=int((in_annulus & finite_pos(Sig) & finite_pos(kap) & ~finite_pos(Qs)).sum()),
        n_CO_outside_Rdisc=int((np.isfinite(R) & (R > R_disc) & finite_pos(Sig)).sum()),
        kappa_profile_range_pc=[float(np.nanmin(r_prof_pc)), float(np.nanmax(r_prof_pc))],
        # Measured deprojected extent of detected CO, to check R_disc in Table 4.
        co_edge=co_edge_profile(Sig, R, beam_fwhm_pc, R_disc),
        channel_floor_note="sigma_EW of a single-channel spike is dv/sqrt(2 pi)",
    )
    _ce = diag["co_edge"]
    # Fraction of annulus spaxels that may be noise specks (kept in the analysis; caveat).
    diag["noise_contamination_est"] = (float(min(1.0, _ce["f_bg"] / _ce["f_disc"]))
                                       if np.isfinite(_ce["f_bg"]) and _ce["f_disc"] > 0 else 0.0)

    # Option 2: stellar term from stars inside the gas layer only (needs the MGE)
    if mge is not None:
        Qs_mid, h_g, sig_frac = midplane_Qstar(Qs, R, sig, mge)
        with np.errstate(divide="ignore", invalid="ignore"):
            QT_mid = 1.0 / (1.0 / Qg + 1.0 / Qs_mid)
    else:
        Qs_mid = h_g = sig_frac = QT_mid = np.full_like(R, np.nan)

    f = {k: v[mask] for k, v in dict(R=R, sigma=sig, Sigma=Sig, kappa=kap, kappa_err=maps["kappa_err"], Qstar=Qs,
                                     Qg=Qg, QT=QT, A=A_map, Qstar_mid=Qs_mid, QT_mid=QT_mid,
                                     h_g=h_g, Sigstar_frac=sig_frac).items()}

    med = {}
    for key in ("QT", "Qg", "Qstar", "sigma", "Sigma", "kappa",
                "Qstar_mid", "QT_mid", "h_g", "Sigstar_frac"):
        if not np.isfinite(f[key]).any():
            med[key] = dict(median=np.nan, err=np.nan, half_spread=np.nan)
            continue
        m, e = beam_corrected_median(f[key][np.isfinite(f[key])], n_eff)
        med[key] = dict(median=m, err=e, half_spread=half_spread(f[key][np.isfinite(f[key])]))

    ktau = dict(
        QT_kappa=kendall_with_neff(f["QT"], f["kappa"], n_eff),
        QT_A=kendall_with_neff(f["QT"], f["A"], n_eff),
        QT_sigma=kendall_with_neff(f["QT"], f["sigma"], n_eff),
        QT_Sigma=kendall_with_neff(f["QT"], f["Sigma"], n_eff),
        Qg_kappa=kendall_with_neff(f["Qg"], f["kappa"], n_eff),
        Qg_sigma=kendall_with_neff(f["Qg"], f["sigma"], n_eff),
        Qg_Sigma=kendall_with_neff(f["Qg"], f["Sigma"], n_eff),
    )

    decomp = qg_log_variance_decomposition(f["sigma"], f["kappa"], f["Sigma"])
    subunity = subunity_summary(f["R"], f["QT"], R_soi, beam_fwhm_pc)
    subunity_gas = subunity_summary(f["R"], f["Qg"], R_soi, beam_fwhm_pc)
    subunity_mid = (subunity_summary(f["R"], f["QT_mid"], R_soi, beam_fwhm_pc)
                    if np.isfinite(f["QT_mid"]).any() else None)

    # Beam smearing: correct sigma_EW in quadrature and recompute Q
    sbs = beam_smearing_map(maps["mom1"], pixel_pc, beam_fwhm_pc)[mask]
    with np.errstate(invalid="ignore", divide="ignore"):
        sig_corr = np.sqrt(np.clip(f["sigma"] ** 2 - sbs ** 2, 0.0, None))
        Qg_corr = f["Qg"] * sig_corr / f["sigma"]
        QT_corr = 1.0 / (1.0 / Qg_corr + 1.0 / f["Qstar"])
    fin = np.isfinite(sbs)
    rob = fin & (sbs < SMEAR_ROBUST_FRACTION * f["sigma"])
    robust = dict(
        N_spax=int(rob.sum()),
        frac_of_sample=float(rob.mean()) if rob.size else np.nan,
        median_Qg=float(np.median(f["Qg"][rob])) if rob.any() else np.nan,
        frac_Qg_below_1=float(np.mean(f["Qg"][rob] < 1)) if rob.any() else np.nan,
        median_QT_mid=float(np.nanmedian(f["QT_mid"][rob])) if rob.any() and np.isfinite(f["QT_mid"][rob]).any() else np.nan,
        median_R_pc=float(np.median(f["R"][rob])) if rob.any() else np.nan,
    )
    smear = dict(
        median_sigma_bs=float(np.nanmedian(sbs)) if fin.any() else np.nan,
        frac_sigma_bs_gt_half_sigma=float(np.mean(sbs[fin] > 0.5 * f["sigma"][fin])) if fin.any() else np.nan,
        frac_fully_smeared=float(np.mean(sig_corr[fin] <= 0)) if fin.any() else np.nan,
        median_QT_corrected=float(np.nanmedian(np.where(QT_corr > 0, QT_corr, np.nan))),
        median_QT_fractional_change=float(np.nanmedian(np.where(QT_corr > 0, QT_corr, np.nan))
                                          / med["QT"]["median"] - 1.0),
        median_Qg_corrected=float(np.nanmedian(np.where(Qg_corr > 0, Qg_corr, np.nan))),
        median_Qg_fractional_change=float(np.nanmedian(np.where(Qg_corr > 0, Qg_corr, np.nan))
                                          / med["Qg"]["median"] - 1.0),
        frac_Qg_corrected_below_1=float(np.mean(Qg_corr[np.isfinite(Qg_corr)] < 1))
        if np.isfinite(Qg_corr).any() else np.nan,
    )

    # Molecular gas mass: sum over all CO within R_disc (centre included).
    # Sigma_g is face-on (x cos i); a sky spaxel covers pixel^2 / cos i of disc,
    # so M = sum(Sigma_g) * pixel^2 / cos i  (= sum(Sigma_obs) * pixel^2).
    co = finite_pos(Sig) & np.isfinite(R) & (R <= R_disc)
    m_mol = float(np.nansum(Sig[co]) * pixel_pc ** 2 / cos_inclination)
    log_sfr = p.get("log_sfr", np.nan)
    log_sfe = float(log_sfr - np.log10(m_mol)) if m_mol > 0 else np.nan

    summary = dict(
        galaxy=galaxy, R_soi=R_soi, R_disc=R_disc, N_spax=n, N_eff=float(n_eff),
        spaxels_per_beam=float(spax_per_beam), pixel_pc=float(pixel_pc),
        beam_fwhm_pc=float(beam_fwhm_pc), cos_inclination=float(cos_inclination),
        medians=med, kendall=ktau, qg_decomposition=decomp, subunity=subunity,
        subunity_gas=subunity_gas, subunity_mid=subunity_mid,
        beam_smearing=smear, smear_robust=robust, M_mol=m_mol, log_sfr=log_sfr, log_sfe=log_sfe,
        diagnostics=diag,
        R_disc_check=_rdisc_check(diag, R_disc, beam_fwhm_pc),
        check_QT_le_Qg_everywhere=bool(np.all(f["QT"][np.isfinite(f["QT"])]
                                             <= f["Qg"][np.isfinite(f["QT"])] * (1 + 1e-12))),
    )

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"toomre_clean_{galaxy}")
    with open(stem + ".json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    np.savez(stem + "_spaxels.npz", **f, sigma_bs=sbs)
    # Full-frame maps for forward_model_smearing.py (beam-smearing and 150 pc kappa tests)
    np.savez_compressed(stem + "_maps.npz", R=R, sigma=sig, Sigma=Sig, kappa=kap, Qg=Qg,
                        mom1=maps["mom1"], mask=mask, r_prof_pc=np.asarray(r_prof_pc, float),
                        vcirc_prof=np.asarray(vcirc_prof, float), pixel_pc=float(pixel_pc),
                        beam_fwhm_pc=float(beam_fwhm_pc), cos_inclination=float(cos_inclination),
                        R_soi=R_soi, R_disc=R_disc)

    if make_plot:
        _plot_qt_vs_r(galaxy, f, R_soi, beam_fwhm_pc, stem + "_Q_vs_R.png")

    _print_summary(summary)
    return summary


def _plot_qt_vs_r(galaxy, f, R_soi, beam_pc, path):
    """Q vs radius in the kappa(R) figure style: binned median lines with 16-84 per cent bands."""
    import matplotlib.pyplot as plt
    col = GALAXY_COLORS.get(galaxy, "tab:blue")
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(5, 4))
        order = np.argsort(f["R"])
        R = f["R"][order]
        edges = np.arange(R_soi, R.max() + beam_pc, beam_pc)
        for key, lab, c, ls in (("Qg", r"$Q_{\rm g}$", col, "-"),
                                ("QT_mid", r"$Q_{\rm T,mid}$", col, "--"),
                                ("QT", r"$Q_{\rm T}$ (naive)", "0.25", "-.")):
            q = f[key][order]
            if not np.isfinite(q).any():
                continue
            rc, med, lo, hi = binned_profile(R, q, edges)
            if rc.size == 0:
                continue
            ax.plot(rc, med, color=c, lw=2.6 if key == "QT" else 2, ls=ls, label=lab,
                    zorder=4 if key == "QT" else 3)
            if key == "Qg":
                ax.fill_between(rc, lo, hi, color=c, alpha=0.25)
        ax.axhline(1, c="0.6", lw=1, ls=":", zorder=1)
        ax.axvline(R_soi, c="k", ls="--", lw=1, label=r"$R_{\rm SoI}$")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("R (pc)")
        ax.set_ylabel(r"$Q$")
        ax.legend(frameon=False, ncol=2)
        style_axes(ax, grid=False)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)


def _print_summary(s):
    m = s["medians"]
    k = s["kendall"]
    d = s["qg_decomposition"]
    print("\n" + "=" * 72)
    print(f"CLEAN ANALYSIS  {s['galaxy']}   (R_SoI = {s['R_soi']} pc < R <= R_disc = {s['R_disc']} pc)")
    print("=" * 72)
    print(f"N_spax = {s['N_spax']},  N_eff = {s['N_eff']:.1f}  ({s['spaxels_per_beam']:.1f} spaxels/beam)")
    for key, lab in (("Qg", "Q_g [PRIMARY]"), ("QT_mid", "Q_T,mid"), ("Qstar_mid", "Q_*,mid"),
                     ("QT", "Q_T naive"), ("Qstar", "Q_* naive"), ("sigma", "sigma_EW"),
                     ("Sigma", "Sigma_g"), ("kappa", "kappa"), ("h_g", "h_gas (pc)"),
                     ("Sigstar_frac", "S*eff/S*")):
        print(f"  median {lab:14s} = {m[key]['median']:10.4g} +/- {m[key]['err']:.3g}"
              f"   (half 16-84 spread {m[key]['half_spread']:.3g})")
    for key, lab in (("Qg_kappa", "tau(Q_g, kappa)"), ("Qg_sigma", "tau(Q_g, sigma)"),
                     ("Qg_Sigma", "tau(Q_g, Sigma)"), ("QT_kappa", "tau(Q_T, kappa)")):
        t = k[key]
        print(f"  {lab:16s} = {t['tau']:+.3f}   p_nominal = {t['p_nominal']:.3g}   p_eff = {t['p_eff']:.3g}")
    if "share_kappa" in d:
        print(f"  Var(ln Q_g) = {d['var_lnQg']:.4f}: kappa {100*d['share_kappa']:.1f}%, "
              f"T_peak {100*d['share_Tpeak']:.1f}%, cross {100*d['share_cross']:+.1f}%"
              + ("" if d.get("reliable", True) else "  -> NOT RELIABLE (|cross| > 50%): do not quote shares"))
    su = s["subunity"]
    print(f"  Q_T < 1: {100*su['frac_below_1']:.1f}% of spaxels; median below 1 out to "
          f"{su['r_cross_pc']:.1f} pc; {100*su['frac_below_1_beyond']:.1f}% below 1 beyond that")
    rb = s.get("smear_robust")
    if rb:
        print(f"  smearing-robust sample (sigma_bs < {SMEAR_ROBUST_FRACTION} sigma_EW): N = {rb['N_spax']} "
              f"({100 * rb['frac_of_sample']:.0f}% of spaxels, median R {rb['median_R_pc']:.0f} pc), "
              f"median Q_g = {rb['median_Qg']:.3g}, Q_g < 1: {100 * rb['frac_Qg_below_1']:.1f}%, "
              f"median Q_T,mid = {rb['median_QT_mid']:.3g}")
    sm = s.get("subunity_mid")
    if sm:
        print(f"  Q_T,mid < 1: {100*sm['frac_below_1']:.1f}% of spaxels; median below 1 out to "
              f"{sm['r_cross_pc']:.1f} pc")
    sg = s["subunity_gas"]
    print(f"  Q_g < 1: {100*sg['frac_below_1']:.1f}% of spaxels; median below 1 out to "
          f"{sg['r_cross_pc']:.1f} pc; {100*sg['frac_below_1_beyond']:.1f}% below 1 beyond that")
    print(f"  (reference: a singular isothermal sphere gives Q_* = 4/3.36 = 1.19 at every radius)")
    bs = s["beam_smearing"]
    print(f"  beam smearing: median sigma_bs = {bs['median_sigma_bs']:.2f} km/s, "
          f"{100*bs['frac_sigma_bs_gt_half_sigma']:.1f}% of spaxels with sigma_bs > sigma_EW/2, "
          f"median Q_T change {100*bs['median_QT_fractional_change']:+.1f}%, "
          f"median Q_g change {100*bs['median_Qg_fractional_change']:+.1f}%, "
          f"Q_g < 1 after correction {100*bs['frac_Qg_corrected_below_1']:.1f}%")
    print(f"  M_mol = {s['M_mol']:.3e} Msun (inclination-corrected), log SFE = {s['log_sfe']:.2f}")
    print(f"  Q_T <= Q_g on every spaxel: {s['check_QT_le_Qg_everywhere']}")
    dg = s["diagnostics"]
    print(f"  diagnostics: {dg['n_annulus_CO_without_kappa']} CO spaxels in the annulus lack kappa "
          f"(profile covers {dg['kappa_profile_range_pc'][0]:.1f}-{dg['kappa_profile_range_pc'][1]:.1f} pc); "
          f"{dg['n_CO_outside_Rdisc']} CO spaxels beyond R_disc excluded; "
          f"{dg.get('n_annulus_CO_without_Qstar', 0)} lack a stellar model (kept for Q_g)")
    ce = dg["co_edge"]
    print(f"  CO filling fraction: disc {ce['f_disc']:.2f}, background (noise specks, R > 1.5 R_disc) "
          f"{ce['f_bg']:.2f} -> measured disc edge {ce['R_edge_pc']:.1f} pc ({ce['status']})")
    if np.isfinite(ce["f_bg"]) and ce["f_bg"] > 0.02:
        print(f"  WARNING: {100 * ce['f_bg']:.0f}% of pixels outside the disc carry 'CO' in the strict map: "
              f"noise specks; the same density is expected inside the annulus, so up to "
              f"{100 * dg['noise_contamination_est']:.0f}% of annulus spaxels may be noise (kept; state as caveat)")
    rc = s["R_disc_check"]
    print(f"  R_disc check: {rc['status']} (edge - R_disc = {rc['delta_pc']:+.1f} pc, "
          f"tolerance one beam = {rc['tolerance_pc']:.1f} pc)")
    print("=" * 72 + "\n")


# ======================================================================
# Cross-galaxy combination (Table 4, Table 5, Fig. 7, Q_T-SFR/SFE tests)
# ======================================================================

def _corr_block(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out = dict(N=int(x.size))
    if x.size < 4:
        return out
    r, pr = stats.pearsonr(x, y)
    rho, prho = stats.spearmanr(x, y)
    tau, ptau = stats.kendalltau(x, y)
    pos = (x > 0) & (y > 0)
    lr, plr = stats.pearsonr(np.log10(x[pos]), np.log10(y[pos])) if pos.sum() >= 4 else (np.nan, np.nan)
    loo = [stats.spearmanr(np.delete(x, i), np.delete(y, i))[0] for i in range(x.size)]
    out.update(pearson_r=float(r), pearson_p=float(pr), spearman_rho=float(rho),
               spearman_p=float(prho), kendall_tau=float(tau), kendall_p=float(ptau),
               log_pearson_r=float(lr), log_pearson_p=float(plr),
               loo_spearman_min=float(np.min(loo)), loo_spearman_max=float(np.max(loo)))
    return out


def combine_galaxies(pattern="toomre_clean_NGC*.json", out_prefix="toomre_clean_summary"):
    """Build the Table 4/5 CSV, Fig. 7 medians and cross-galaxy correlations."""
    files = sorted(f for f in glob.glob(pattern) if not f.endswith("_spaxels.npz"))
    rows = [json.load(open(f)) for f in files]
    if not rows:
        raise FileNotFoundError(f"no files match {pattern}; run the Call scripts first")

    hdr = ("galaxy,N_spax,N_eff,Qg,Qg_err,Qg_spread,frac_Qg_below_1,QT_mid,QT_mid_err,Qstar_mid,h_gas_pc,"
           "Qg_smear_corrected,frac_Qg_corr_below_1,"
           "N_robust,frac_robust,Qg_robust,frac_Qg_robust_below_1,QT_mid_robust,"
           "decomp_reliable,noise_contamination_est,R_disc_used,"
           "QT,QT_err,QT_spread,Qg_,Qg_spread_,Qstar,Qstar_spread,"
           "sigma_EW,sigma_EW_err,Sigma_g,Sigma_g_err,kappa,kappa_err,"
           "tau_QT_kappa,p_nom_kappa,p_eff_kappa,tau_QT_A,p_nom_A,p_eff_A,"
           "share_kappa,share_Tpeak,share_cross,frac_QT_below_1,r_cross_pc,"
           "M_mol,log_sfr,log_sfe,"
           "tau_Qg_kappa,p_eff_Qg_kappa,tau_Qg_sigma,p_eff_Qg_sigma,tau_Qg_Sigma,p_eff_Qg_Sigma,"
           "median_sigma_bs,frac_sigma_bs_gt_half,QT_mid_spread,Sigstar_frac,var_lnQg")
    lines = [hdr]
    for s in rows:
        m, k, d, su = s["medians"], s["kendall"], s["qg_decomposition"], s["subunity"]
        bs = s["beam_smearing"]
        vals = [s["galaxy"], s["N_spax"], s["N_eff"],
                m["Qg"]["median"], m["Qg"]["err"], m["Qg"]["half_spread"],
                s["subunity_gas"]["frac_below_1"],
                m["QT_mid"]["median"], m["QT_mid"]["err"], m["Qstar_mid"]["median"], m["h_g"]["median"],
                bs.get("median_Qg_corrected"), bs.get("frac_Qg_corrected_below_1"),
                s.get("smear_robust", {}).get("N_spax"), s.get("smear_robust", {}).get("frac_of_sample"),
                s.get("smear_robust", {}).get("median_Qg"), s.get("smear_robust", {}).get("frac_Qg_below_1"),
                s.get("smear_robust", {}).get("median_QT_mid"),
                s.get("qg_decomposition", {}).get("reliable"),
                s.get("diagnostics", {}).get("noise_contamination_est", 0.0), s.get("R_disc"),
                m["QT"]["median"], m["QT"]["err"], m["QT"]["half_spread"],
                m["Qg"]["median"], m["Qg"]["half_spread"],
                m["Qstar"]["median"], m["Qstar"]["half_spread"],
                m["sigma"]["median"], m["sigma"]["err"], m["Sigma"]["median"], m["Sigma"]["err"],
                m["kappa"]["median"], m["kappa"]["err"],
                k["QT_kappa"]["tau"], k["QT_kappa"]["p_nominal"], k["QT_kappa"]["p_eff"],
                k["QT_A"]["tau"], k["QT_A"]["p_nominal"], k["QT_A"]["p_eff"],
                d.get("share_kappa"), d.get("share_Tpeak"), d.get("share_cross"),
                su["frac_below_1"], su["r_cross_pc"], s["M_mol"], s["log_sfr"], s["log_sfe"],
                k["Qg_kappa"]["tau"], k["Qg_kappa"]["p_eff"], k["Qg_sigma"]["tau"], k["Qg_sigma"]["p_eff"],
                k["Qg_Sigma"]["tau"], k["Qg_Sigma"]["p_eff"],
                bs.get("median_sigma_bs"), bs.get("frac_sigma_bs_gt_half_sigma"),
                m["QT_mid"]["half_spread"], m["Sigstar_frac"]["median"], d.get("var_lnQg")]
        lines.append(",".join(str(v) for v in vals))
    with open(out_prefix + ".csv", "w") as fh:
        fh.write("\n".join(lines) + "\n")

    qp = [s["medians"][PRIMARY_Q]["median"] for s in rows]
    tests = {
        "Q_vs_sigma_EW": _corr_block([s["medians"]["sigma"]["median"] for s in rows], qp),
        "Q_vs_Sigma_g": _corr_block([s["medians"]["Sigma"]["median"] for s in rows], qp),
        "Q_vs_kappa": _corr_block([s["medians"]["kappa"]["median"] for s in rows], qp),
        "Q_vs_SFR": _corr_block([10 ** s["log_sfr"] for s in rows], qp),
        "Q_vs_SFE": _corr_block([10 ** s["log_sfe"] for s in rows], qp),
        "primary_Q": PRIMARY_Q,
    }
    with open(out_prefix + "_cross_galaxy.json", "w") as fh:
        json.dump(tests, fh, indent=2, default=float)

    print(f"\nWrote {out_prefix}.csv and {out_prefix}_cross_galaxy.json ({len(rows)} galaxies)")
    for name, t in tests.items():
        if isinstance(t, dict) and "pearson_r" in t:
            print(f"  {name:16s} Pearson r = {t['pearson_r']:+.2f} (p = {t['pearson_p']:.3f}) | "
                  f"Spearman rho = {t['spearman_rho']:+.2f} (p = {t['spearman_p']:.3f}) | "
                  f"Kendall tau = {t['kendall_tau']:+.2f} (p = {t['kendall_p']:.3f}) | "
                  f"leave-one-out rho in [{t['loo_spearman_min']:+.2f}, {t['loo_spearman_max']:+.2f}]")
    return rows, tests


if __name__ == "__main__":
    combine_galaxies()
