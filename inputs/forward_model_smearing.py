#!/usr/bin/env python3
"""
forward_model_smearing.py

Two robustness tests that replace analytic estimates with a forward model of each
galaxy's CO data. Run after the seven Call scripts (it reads the
toomre_clean_<NGC>_maps.npz files they write).

TASK 1. Beam smearing, forward-modelled
  For each galaxy a noiseless model cube is built on the observed pixel grid and
  channel width: the observed CO distribution (moment 0) is placed in a thin disc
  rotating on the mass-model circular velocity curve V_circ(R) (the same curve that
  gives kappa), projected with the observed geometry, convolved with the synthesised
  beam and binned into the cube channels. Each spaxel's effective width,
  sigma_EW = I / (sqrt(2 pi) T_peak), is measured exactly as for the data, for a grid
  of intrinsic dispersions sigma_int. Inverting sigma_EW,model(sigma_int) = sigma_EW,obs
  spaxel by spaxel gives the intrinsic dispersion with beam smearing and the channel
  response removed, and hence a smearing-corrected Q_g = Q_g * sigma_int / sigma_EW.
  Spaxels whose observed sigma_EW is at or below the model floor (sigma_int = 0) are
  unresolved; they are assigned sigma_int = SIGMA_INT_FLOOR, which makes the corrected
  Q_g a lower bound.

TASK 2. Epicyclic frequency at the PHANGS resolution
  The same model disc is observed with a 150 pc beam (the PHANGS rotation-curve
  resolution), its moment-1 map is fitted in 150 pc rings, and kappa(R) is computed
  from that rotation curve with the same function used for PHANGS
  (phangs_kappa.kappa_from_curve). phangs_kappa.py then repeats the PHANGS
  comparison with these resolution-matched ETG curves.

Noise. T_peak is the maximum over noisy channels, so it is biased high (and sigma_EW low)
at low signal-to-noise. The model is therefore scaled to the observed flux and given
beam-correlated Gaussian noise at the rms of the unmasked cube before it is masked,
averaged over N_NOISE realisations.

Strict mask. The observed sigma_EW comes from strict-masked cubes, which clip the faint
line wings. Each noisy model cube is therefore masked with the same recipe as the data
(PHANGS-ALMA strict mask: S/N >= MASK_HI in >= MASK_NCHAN consecutive channels, grown
into connected S/N >= MASK_LO regions) before sigma_EW is measured. Re-deriving the mask
for every model (rather than reusing the observed mask) lets the masked region grow with
the trial dispersion, as it does in real data. The observed strict cube sets the flux
scale and the unmasked cube the noise rms. The printout compares the masked channels per
spaxel in model and data at the solution as a check of the mask emulation.

Geometry. The major-axis direction and centre are measured from the pipeline's own
deprojected-radius map (the ellipse R < R_disc/2), so they follow the same convention
as every other quantity; cos i is the pipeline value. The receding side and systemic
velocity come from a fit of the model to the observed moment-1 map, whose amplitude is
reported as a check that the mass-model V_circ matches the observed rotation.

Outputs per galaxy
  forward_model_<NGC>.json           summary (printed as a table at the end)
  forward_model_<NGC>_spaxels.npz    sigma_int, sigma_floor, Q_g,fm per analysed spaxel
  toomre_clean_<NGC>_kappa150.npz    R, V_rot(150 pc), kappa(150 pc) for phangs_kappa.py
and forward_model_summary.csv for all galaxies.

Units: pc, km/s, Msun. Requires numpy and scipy (astropy only to read cube headers).
"""
import glob
import json
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from toomre_corrections import GALAXY_PARAMS, beam_smearing_map

# ----------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------
SIGMA_INT_GRID = np.array([0., 0.5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 12., 15.,
                           20., 25., 30.])    # km/s; larger values by quadrature extrapolation
SIGMA_INT_FLOOR = 0.5      # km/s assigned to unresolved spaxels (Q_g,fm is then a lower bound)
N_SUB = 4                  # sub-samples per pixel side for the velocity field
V_OVERSAMPLE = 3           # fine velocity channels per cube channel
RMAX_SOURCES = 1.2         # include CO out to RMAX_SOURCES * R_disc as model emission
BEAM_150 = 150.0           # pc, PHANGS rotation-curve resolution
RING_150 = 150.0           # pc, ring width for the 150 pc rotation curve
N_NOISE = 3                # noise realisations averaged in the smearing model
MASK_HI, MASK_LO = 4.0, 2.0   # PHANGS-style strict mask: S/N core and growth thresholds,
MASK_NCHAN = 2                # each required in >= MASK_NCHAN consecutive channels
MIN_ABS_COS = 0.3          # exclude pixels near the minor axis from the ring fits
DETECT_FRAC_150 = 0.02     # 150 pc moment-1 only where smeared intensity > this x peak
# Cube files for reading the true channel widths (optional; falls back to GALAXY_PARAMS)
CUBE_GLOB = "*{name}*co*kms*.fits"


# ----------------------------------------------------------------------------------
# Geometry and rotation model
# ----------------------------------------------------------------------------------
def geometry_from_rmap(R, R_disc, pixel_pc):
    """Centre (x0, y0) and major-axis unit vector from the ellipse R < R_disc/2 of the
    pipeline's deprojected-radius map, plus the axis ratio of that ellipse (= cos i)."""
    yy, xx = np.indices(R.shape, dtype=float)
    sel = np.isfinite(R) & (R < 0.5 * R_disc)
    if sel.sum() < 20:
        sel = np.isfinite(R) & (R < np.nanpercentile(R, 5))
    x, y = xx[sel], yy[sel]
    x0, y0 = x.mean(), y.mean()
    cov = np.cov(np.vstack([x - x0, y - y0]))
    w, v = np.linalg.eigh(cov)
    e_maj = v[:, np.argmax(w)]
    cos_i_ellipse = float(np.sqrt(w.min() / w.max()))
    return x0, y0, e_maj, cos_i_ellipse


def disc_coords(x, y, x0, y0, e_maj, cos_i, pixel_pc):
    """Disc-plane coordinates (pc) of sky positions (pixels)."""
    dx, dy = x - x0, y - y0
    u = (dx * e_maj[0] + dy * e_maj[1]) * pixel_pc            # along the major axis
    w = (-dx * e_maj[1] + dy * e_maj[0]) * pixel_pc           # along the minor axis
    xd, yd = u, w / cos_i
    return xd, yd, np.hypot(xd, yd)


def vcirc_of(R, r_prof, v_prof):
    """V_circ(R) from the mass-model profile; Keplerian inside the profile, flat beyond."""
    ok = np.isfinite(r_prof) & np.isfinite(v_prof) & (r_prof > 0) & (v_prof > 0)
    rp, vp = r_prof[ok], v_prof[ok]
    o = np.argsort(rp); rp, vp = rp[o], vp[o]
    Rc = np.clip(R, 1e-3, None)
    V = np.exp(np.interp(np.log(Rc), np.log(rp), np.log(vp)))
    inner = Rc < rp[0]
    V[inner] = vp[0] * (Rc[inner] / rp[0]) ** -0.5
    return V


_PRODUCT_TAGS = ("mom", "_ew", "tpeak", "peak", "emom", "err", "noise", "rms", "coverage")


def _is_3d(path):
    try:
        from astropy.io import fits
        h = fits.getheader(path)
        return int(h.get("NAXIS", 0)) >= 3 and sum(int(h.get(f"NAXIS{k}", 1)) > 1
                                                   for k in range(1, int(h["NAXIS"]) + 1)) >= 3
    except Exception:
        return False


def _cubes(name):
    """3D FITS files for this galaxy, excluding moment maps and other 2D products."""
    files = sorted(glob.glob(CUBE_GLOB.format(name=name.lower())))
    return [f for f in files
            if not any(tag in os.path.basename(f).lower() for tag in _PRODUCT_TAGS) and _is_3d(f)]


def find_cube(name):
    cubes = _cubes(name)
    strict = [f for f in cubes if "strict" in os.path.basename(f).lower()]
    return (strict or cubes or [None])[0], bool(strict)


def find_plain_cube(name):
    plain = [f for f in _cubes(name) if "strict" not in os.path.basename(f).lower()]
    return plain[0] if plain else None


def cube_rms(path, mask3d):
    """Robust rms of the unmasked cube outside the strict mask (K)."""
    from astropy.io import fits
    d = np.squeeze(fits.getdata(path)).astype(np.float32)
    h = fits.getheader(path)
    if float(h.get("CDELT3", 1.0)) < 0:
        d = d[::-1]
    if d.shape != mask3d.shape:
        return np.nan
    vals = d[~mask3d & np.isfinite(d)]
    if vals.size > 2_000_000:
        vals = vals[np.random.default_rng(0).choice(vals.size, 2_000_000, replace=False)]
    return float(1.4826 * np.median(np.abs(vals - np.median(vals))))


def _spectral_axis(h, n):
    scale = 1e-3 if str(h.get("CUNIT3", "m/s")).strip().lower() in ("m/s", "m s-1") else 1.0
    return (h["CRVAL3"] + (np.arange(n) + 1 - h["CRPIX3"]) * h["CDELT3"]) * scale


def _velocity_axis_any(h, n):
    """Velocity axis (km/s, radio convention) for VRAD/VELO or FREQ spectral axes."""
    ctype = str(h.get("CTYPE3", "VRAD")).upper()
    pix = np.arange(n) + 1 - h["CRPIX3"]
    if ctype.startswith("FREQ"):
        f = h["CRVAL3"] + pix * h["CDELT3"]
        return 2.99792458e5 * (1 - f / h["RESTFRQ"])
    return _spectral_axis(h, n)


class CoarseMask(Exception):
    pass


MAX_MASK_CHAN_RATIO = 1.5    # reprojected masks with coarser channels than this are not used


def reproject_mask(mask_path, plain_path):
    """Nearest-neighbour reprojection of a 3D strict mask onto the unmasked cube's grid
    (sky position via the celestial WCS, channel via velocity). Returns mask[c, y, x] on the
    plain grid, in the plain cube's native channel order."""
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(mask_path) as hdul:
        m = np.squeeze(hdul[0].data); mh = hdul[0].header
    with fits.open(plain_path) as hdul:
        pshape = np.squeeze(hdul[0].data).shape; ph = hdul[0].header
    mm = np.isfinite(m) & (m != 0)
    wm, wp = WCS(mh).celestial, WCS(ph).celestial
    yy, xx = np.indices(pshape[1:])
    sky = wp.pixel_to_world(xx, yy)
    mx, my = wm.world_to_pixel(sky)
    mx, my = np.rint(mx).astype(int), np.rint(my).astype(int)
    ok_xy = (mx >= 0) & (mx < m.shape[2]) & (my >= 0) & (my < m.shape[1])
    vm = _velocity_axis_any(mh, m.shape[0])
    vp = _velocity_axis_any(ph, pshape[0])
    dvm = abs(vm[1] - vm[0])
    o = np.argsort(vm)
    k = np.clip(np.searchsorted(vm[o], vp), 1, len(vm) - 1)
    near = np.where(np.abs(vm[o][k] - vp) < np.abs(vm[o][k - 1] - vp), o[k], o[k - 1])
    ok_v = np.abs(vm[near] - vp) <= 0.5 * dvm + 1e-6
    ratio = dvm / abs(vp[1] - vp[0])
    if ratio > MAX_MASK_CHAN_RATIO:
        raise CoarseMask(f"{os.path.basename(mask_path)} has {dvm:.2f} km/s channels, {ratio:.1f}x the "
                         f"cube's {abs(vp[1] - vp[0]):.2f} km/s; a coarser mask is broader than the "
                         "strict mask behind sigma_EW")
    out = np.zeros(pshape, bool)
    for c in np.nonzero(ok_v)[0]:
        plane = mm[near[c]]
        out[c][ok_xy] = plane[my[ok_xy], mx[ok_xy]]
    pix_m = abs(mh.get("CDELT2", np.nan)) * 3600; pix_p = abs(ph.get("CDELT2", np.nan)) * 3600
    print(f"  strict mask reprojected: {m.shape} at {pix_m:.3f}\"/pix, {dvm:.2f} km/s -> "
          f"{pshape} at {pix_p:.3f}\"/pix, {abs(vp[1] - vp[0]):.2f} km/s"
          + ("; mask channels are coarser than the cube's (approximate)" if dvm > 1.05 * abs(vp[1] - vp[0]) else ""))
    return out


def read_strict_cube(path, plain_path=None):
    """(data[c, y, x] with zeros outside the mask, mask, v_axis ascending km/s, dv).

    Accepts either a strict-masked intensity cube or a 0/1 strict-mask cube. If the strict
    file lacks a spectral WCS, or holds only the mask, the unmasked cube supplies the
    velocity axis and the intensities (data = unmasked cube x mask)."""
    from astropy.io import fits
    with fits.open(path) as hdul:
        sdat = np.squeeze(hdul[0].data).astype(np.float32)
        sh = hdul[0].header
    if sdat.ndim != 3:
        raise ValueError(f"{path} has {sdat.ndim} dimensions; a 3D strict mask or cube is needed")
    mask = np.isfinite(sdat) & (sdat != 0)
    vals = np.unique(sdat[mask][:100000]) if mask.any() else np.array([])
    is_mask_only = vals.size <= 2 and np.all(np.isin(vals, [1.0, -1.0]))
    has_wcs = "CRVAL3" in sh and "CDELT3" in sh and "CRPIX3" in sh
    pdat = ph = None
    if plain_path:
        with fits.open(plain_path) as hdul:
            pdat = np.squeeze(hdul[0].data).astype(np.float32)
            ph = hdul[0].header
        if pdat.shape != sdat.shape:
            if not ("CRVAL3" in sh and "CTYPE1" in sh):
                raise ValueError(f"strict {sdat.shape} and unmasked {pdat.shape} cubes differ in "
                                 "shape and the strict file has no WCS to reproject it")
            mask = reproject_mask(path, plain_path)
            sdat = np.where(mask, 1.0, 0.0).astype(np.float32)
            is_mask_only, has_wcs = True, False      # use the plain cube's axis and intensities
    if not has_wcs and ph is None:
        raise ValueError(f"{path} has no spectral WCS and no unmasked cube was found")
    h = sh if has_wcs else ph
    v = _spectral_axis(h, sdat.shape[0])
    data = np.where(mask, pdat if is_mask_only and pdat is not None else sdat, 0.0).astype(np.float32)
    print(f"  strict mask: {'0/1 mask' if is_mask_only else 'masked cube'} from {os.path.basename(path)}"
          f"{'' if has_wcs else ' (velocity axis from the unmasked cube)'}; "
          f"{100 * mask.mean():.2f}% of voxels")
    if v[1] < v[0]:
        v, mask, data = v[::-1], mask[::-1], data[::-1]
    return data, mask, v, float(abs(v[1] - v[0]))


def read_strict_mask(path, plain_path=None):
    """(mask[c, y, x], v_axis ascending km/s, dv)."""
    _, mask, v, dv = read_strict_cube(path, plain_path)
    return mask, v, dv

def read_chan_kms(name, default):
    for f in [x for x in (find_plain_cube(name), find_cube(name)[0]) if x]:
        try:
            from astropy.io import fits
            h = fits.getheader(f)
            cd = abs(float(h["CDELT3"]))
            unit = str(h.get("CUNIT3", "m/s")).strip().lower()
            return cd / 1e3 if unit in ("m/s", "m s-1") else cd, f
        except Exception:
            continue
    return default, None


# ----------------------------------------------------------------------------------
# Model cube
# ----------------------------------------------------------------------------------
class DiscModel:
    def __init__(self, maps, chan_kms):
        self.m = maps
        self.R = maps["R"]
        self.Sig = maps["Sigma"]
        self.pix = float(maps["pixel_pc"])
        self.beam = float(maps["beam_fwhm_pc"])
        self.cos_i = float(maps["cos_inclination"])
        self.sin_i = float(np.sqrt(1.0 - self.cos_i ** 2))
        self.R_disc = float(maps["R_disc"])
        self.chan = float(chan_kms)
        self.x0, self.y0, self.e_maj, self.cos_i_ellipse = geometry_from_rmap(
            self.R, self.R_disc, self.pix)
        # check the geometry reproduces the pipeline radius map
        yy, xx = np.indices(self.R.shape, dtype=float)
        _, _, Rg = disc_coords(xx, yy, self.x0, self.y0, self.e_maj, self.cos_i, self.pix)
        ok = np.isfinite(self.R) & (self.R > 0) & (self.R < self.R_disc)
        self.R_geom_check = float(np.median(np.abs(Rg[ok] - self.R[ok]) / self.R[ok]))
        self._fit_sign()

    def los_template(self, x, y):
        xd, yd, Rd = disc_coords(x, y, self.x0, self.y0, self.e_maj, self.cos_i, self.pix)
        V = vcirc_of(Rd, self.m["r_prof_pc"], self.m["vcirc_prof"])
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_t = np.where(Rd > 0, xd / Rd, 0.0)
        return V * self.sin_i * cos_t, Rd, cos_t

    def _fit_sign(self):
        """Receding side and systemic velocity from the observed moment-1 map."""
        mom1 = self.m["mom1"]
        yy, xx = np.indices(self.R.shape, dtype=float)
        t, Rd, _ = self.los_template(xx, yy)
        s = (np.isfinite(mom1) & np.isfinite(t) & (Rd > 0.2 * self.R_disc)
             & (Rd < self.R_disc) & np.isfinite(self.Sig) & (self.Sig > 0))
        keep = s.copy()
        for _ in range(5):                                  # iterative 3-sigma (MAD) clipping
            A = np.vstack([np.ones(keep.sum()), t[keep]]).T
            (vsys, amp), *_ = np.linalg.lstsq(A, mom1[keep], rcond=None)
            resid = mom1 - (vsys + amp * t)
            mad = 1.4826 * np.nanmedian(np.abs(resid[keep]))
            new = s & (np.abs(resid) < 3 * mad)
            if new.sum() == keep.sum():
                break
            keep = new
        self.vsys, self.amp = float(vsys), float(amp)
        self.sign = 1.0 if amp >= 0 else -1.0
        self.vel_rms = float(np.sqrt(np.mean(resid[keep] ** 2)))
        self.frac_clipped = float(1 - keep.sum() / max(s.sum(), 1))
        # Position-angle check: rotate the major axis by dPA and refit the amplitude.
        best = (0.0, abs(self.amp), self.vel_rms)
        e0 = self.e_maj.copy()
        for dpa in np.arange(-90, 91, 2.0):
            c, sn = np.cos(np.radians(dpa)), np.sin(np.radians(dpa))
            self.e_maj = np.array([c * e0[0] - sn * e0[1], sn * e0[0] + c * e0[1]])
            tt, _, _ = self.los_template(xx, yy)
            A = np.vstack([np.ones(keep.sum()), tt[keep]]).T
            (v0, a), *_ = np.linalg.lstsq(A, mom1[keep], rcond=None)
            r = float(np.sqrt(np.mean((mom1[keep] - v0 - a * tt[keep]) ** 2)))
            if r < best[2]:
                best = (float(dpa), float(abs(a)), r)
        self.e_maj = e0
        self.pa_offset_best, self.amp_at_best_pa, self.rms_at_best_pa = best

    def sources(self):
        """Sub-sampled emission sources: sky pixel (iy, ix), LOS velocity, weight."""
        R, Sig = self.R, self.Sig
        em = np.isfinite(Sig) & (Sig > 0) & np.isfinite(R) & (R <= RMAX_SOURCES * self.R_disc)
        iy, ix = np.nonzero(em)
        wts = Sig[em] / N_SUB ** 2
        off = (np.arange(N_SUB) + 0.5) / N_SUB - 0.5
        ox, oy = np.meshgrid(off, off)
        ox, oy = ox.ravel(), oy.ravel()
        X = (ix[:, None] + ox[None, :]).ravel()
        Y = (iy[:, None] + oy[None, :]).ravel()
        t, _, _ = self.los_template(X, Y)
        v = self.sign * t
        return (np.repeat(iy, N_SUB ** 2), np.repeat(ix, N_SUB ** 2), v,
                np.repeat(wts, N_SUB ** 2))

    def cube(self, beam_fwhm_pc, sigma_pad):
        """Beam-convolved, zero-dispersion cube on a fine velocity grid, cropped to the
        emission. Returns (cube, (y_lo, x_lo), v_fine, dv_fine)."""
        iy, ix, v, w = self.sources()
        sig_pix = beam_fwhm_pc / (2.0 * np.sqrt(2.0 * np.log(2.0))) / self.pix
        pad = int(np.ceil(4 * sig_pix)) + 2
        y_lo = max(iy.min() - pad, 0); x_lo = max(ix.min() - pad, 0)
        y_hi = min(iy.max() + pad + 1, self.R.shape[0]); x_hi = min(ix.max() + pad + 1, self.R.shape[1])
        dvf = self.chan / V_OVERSAMPLE
        vpad = 4.0 * sigma_pad + 2 * self.chan
        nch = int(np.ceil((v.max() - v.min() + 2 * vpad) / self.chan)) + 1
        nfine = nch * V_OVERSAMPLE
        v0 = v.min() - vpad
        k = np.floor((v - v0) / dvf).astype(int)
        cube = np.zeros((y_hi - y_lo, x_hi - x_lo, nfine), dtype=np.float32)
        np.add.at(cube, (iy - y_lo, ix - x_lo, k), w.astype(np.float32))
        cube = gaussian_filter(cube, sigma=(sig_pix, sig_pix, 0), mode="constant")
        v_fine = v0 + (np.arange(nfine) + 0.5) * dvf
        return cube, (y_lo, x_lo), v_fine, dvf

    @staticmethod
    def to_channels(cube_fine, sigma_int, dvf):
        c = cube_fine if sigma_int <= 0 else gaussian_filter1d(
            cube_fine, sigma_int / dvf, axis=2, mode="constant")
        ny, nx, nf = c.shape
        return c.reshape(ny, nx, nf // V_OVERSAMPLE, V_OVERSAMPLE).sum(axis=3)


def strict_mask(cube, rms):
    """PHANGS-style strict mask on cube[y, x, v]."""
    from scipy.ndimage import binary_propagation
    snr = cube / rms

    def consec(m):
        out = np.zeros_like(m)
        for s in range(MASK_NCHAN):
            run = m.copy()
            for k in range(1, MASK_NCHAN):
                run[..., :-k] &= m[..., k:]
                run[..., -k:] = False
            out |= np.roll(run, s, axis=-1) if s else run
        return out

    core = consec(snr >= MASK_HI)
    edge = consec(snr >= MASK_LO)
    return binary_propagation(core, mask=edge)


def sigma_ew_from_cube(cube_ch, chan):
    I = cube_ch.sum(axis=2) * chan
    T = cube_ch.max(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = I / (np.sqrt(2 * np.pi) * T)
    s[~(T > 0)] = np.nan
    return s


# ----------------------------------------------------------------------------------
# Task 1
# ----------------------------------------------------------------------------------
def model_cube_on_axis(model, v_axis, dv):
    """Beam-convolved zero-dispersion cube on a fine grid aligned with the observed channel
    edges (OVS sub-channels per channel). Returns cube[y, x, fine], (y_lo, x_lo)."""
    iy, ix, v, w = model.sources()
    sig_pix = model.beam / (2.0 * np.sqrt(2.0 * np.log(2.0))) / model.pix
    pad = int(np.ceil(4 * sig_pix)) + 2
    y_lo = max(iy.min() - pad, 0); x_lo = max(ix.min() - pad, 0)
    y_hi = min(iy.max() + pad + 1, model.R.shape[0]); x_hi = min(ix.max() + pad + 1, model.R.shape[1])
    dvf = dv / V_OVERSAMPLE
    e0 = v_axis[0] - dv / 2
    k = np.floor((model.vsys + v - e0) / dvf).astype(int)
    ok = (k >= 0) & (k < v_axis.size * V_OVERSAMPLE)
    cube = np.zeros((y_hi - y_lo, x_hi - x_lo, v_axis.size * V_OVERSAMPLE), dtype=np.float32)
    np.add.at(cube, (iy[ok] - y_lo, ix[ok] - x_lo, k[ok]), w[ok].astype(np.float32))
    cube = gaussian_filter(cube, sigma=(sig_pix, sig_pix, 0), mode="constant")
    return cube, (y_lo, x_lo), dvf


def smearing_test(name, model, maps):
    mask = maps["mask"].astype(bool)
    sig_obs = maps["sigma"]
    path, is_strict = find_cube(name)
    mask3d = None
    rms = np.nan
    if path and is_strict:
        plain = find_plain_cube(name)
        try:
            d3, m3, v_axis, dv = read_strict_cube(path, plain)
        except CoarseMask as err:
            print(f"  strict mask not used: {err}; rebuilding it from the unmasked cube instead")
            path, is_strict, m3 = None, False, None
    if path and is_strict:
        if m3.shape[1:] == model.R.shape:
            mask3d = m3
            rms = cube_rms(plain, m3) if plain else np.nan
            if not np.isfinite(rms):
                print(f"  WARNING: no unmasked cube for {name}: noise not modelled (floor biased high)")
        else:
            print(f"  WARNING: strict cube {m3.shape[1:]} and maps {model.R.shape} differ; "
                  "model left unmasked")
    if mask3d is None and (not path or not is_strict):
        plain = find_plain_cube(name)
        if plain:
            from astropy.io import fits
            with fits.open(plain) as hdul:
                pd = np.squeeze(hdul[0].data).astype(np.float32)
                ph = hdul[0].header
            v_axis = _spectral_axis(ph, pd.shape[0]); dv = float(abs(v_axis[1] - v_axis[0]))
            if v_axis[1] < v_axis[0]:
                v_axis, pd = v_axis[::-1], pd[::-1]
            pd = np.nan_to_num(pd)
            vals = pd[np.isfinite(pd)].ravel()
            vals = vals[np.random.default_rng(0).choice(vals.size, min(vals.size, 2_000_000), replace=False)]
            rms = float(1.4826 * np.median(np.abs(vals - np.median(vals))))
            m3 = np.moveaxis(strict_mask(np.moveaxis(pd, 0, -1), rms), -1, 0)
            if m3.shape[1:] == model.R.shape:
                mask3d, d3 = m3, np.where(m3, pd, 0.0).astype(np.float32)
                # The observed sigma_EW map was made with the original (unavailable) 3D strict
                # mask; compare the model instead with sigma_EW of the same cube through the
                # same recipe mask, so that data and model are masked identically.
                I3 = d3.sum(axis=0) * dv
                T3 = d3.max(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    sig_recipe = I3 / (np.sqrt(2 * np.pi) * T3)
                sig_recipe[~(T3 > 0)] = np.nan
                m2 = maps["mask"].astype(bool)
                print(f"  strict mask: no 3D mask found; built from {os.path.basename(plain)} with "
                      f"the PHANGS recipe (rms {rms:.3g} K); {100 * m3.mean():.2f}% of voxels. "
                      f"sigma_EW through this mask {np.nanmedian(sig_recipe[m2]):.2f} km/s vs "
                      f"strict-map {np.nanmedian(sig_obs[m2]):.2f} km/s; the model is compared with "
                      "the former")
                sig_obs = np.where(np.isfinite(sig_recipe), sig_recipe, np.nan)
            del pd
    if mask3d is None:
        print(f"  WARNING: no strict-masked cube for {name}; the model is not masked like the "
              "data and its floor will be biased high")
        cube_f, (y_lo, x_lo), _, dvf = model.cube(model.beam, SIGMA_INT_GRID.max())
        m_crop = None
    else:
        cube_f, (y_lo, x_lo), dvf = model_cube_on_axis(model, v_axis, dv)
        ny_, nx_ = cube_f.shape[:2]
        m_crop = np.moveaxis(mask3d[:, y_lo:y_lo + ny_, x_lo:x_lo + nx_], 0, -1)
        d_crop = np.moveaxis(d3[:, y_lo:y_lo + ny_, x_lo:x_lo + nx_], 0, -1)
        del d3
        # flux scale (set per trial sigma below): model masked flux matched to the observed
        # strict-masked flux, so model and data have the same signal-to-noise
        I_obs_tot = float(d_crop.sum())
        nchan_obs = m_crop.sum(axis=2)
        noises = []
        if np.isfinite(rms):
            sp = model.beam / (2.0 * np.sqrt(2.0 * np.log(2.0))) / model.pix
            rng = np.random.default_rng(12345)
            for _ in range(N_NOISE):
                nz = gaussian_filter(rng.normal(size=m_crop.shape).astype(np.float32), (sp, sp, 0))
                noises.append(nz * (rms / nz.std()))
    ny, nx, _ = cube_f.shape
    iy, ix = np.nonzero(mask)
    inside = (iy >= y_lo) & (iy < y_lo + ny) & (ix >= x_lo) & (ix < x_lo + nx)
    iy, ix = iy[inside], ix[inside]
    curves = np.empty((SIGMA_INT_GRID.size, iy.size))
    nchan_model = []
    per_real = []          # per trial sigma: list over realisations of spaxel widths
    for j, s_int in enumerate(SIGMA_INT_GRID):
        ch = model.to_channels(cube_f, s_int, dvf)
        if m_crop is None:
            sew = sigma_ew_from_cube(ch, model.chan)
        elif not noises:                             # no noise estimate: use the observed mask
            flux_scale = I_obs_tot / max(float((ch * m_crop).sum()), 1e-30)
            sew = sigma_ew_from_cube(ch * flux_scale * m_crop, model.chan)
        else:
            flux_scale = I_obs_tot / max(float((ch * m_crop).sum()), 1e-30)
            for _ in range(3):        # converge: noisy model's masked flux = observed masked flux
                noisy0 = ch * flux_scale + noises[0]
                mm = strict_mask(noisy0, rms)
                flux_scale *= I_obs_tot / max(float((noisy0 * mm).sum()), 1e-30)
            reals, nch = [], []
            for nz in noises:
                noisy = ch * flux_scale + nz
                mm = strict_mask(noisy, rms)
                reals.append(sigma_ew_from_cube(noisy * mm, model.chan))
                nch.append(mm.sum(axis=2))
            sew = np.nanmedian(reals, axis=0)
            per_real.append([r_[iy - y_lo, ix - x_lo] for r_ in reals])
            nchan_model.append(np.mean(nch, axis=0))
        curves[j] = sew[iy - y_lo, ix - x_lo]
    curves = np.maximum.accumulate(curves, axis=0)              # enforce monotonicity
    obs = sig_obs[iy, ix]
    floor = curves[0]
    Rk = maps["R"][iy, ix]

    # Intrinsic dispersion per radial bin (one beam wide): match the median observed sigma_EW
    # to the median model sigma_EW over the bin's spaxels. Per-spaxel inversion is avoided
    # because, where sigma_int is below the smearing floor, noise scatters individual spaxels
    # below the floor. Bins whose median observed width is at or below the model floor are
    # unresolved and get SIGMA_INT_FLOOR (Q_g,fm is then a lower bound there).
    edges = np.arange(float(maps["R_soi"]), float(maps["R_disc"]) + model.beam, model.beam)
    sig_int = np.full(obs.size, np.nan)
    corr = np.full(obs.size, np.nan)
    unresolved = np.zeros(obs.size, bool)
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        s = (Rk > lo_) & (Rk <= hi_) & np.isfinite(obs)
        if s.sum() < 10:
            continue
        med_obs = np.nanmedian(obs[s])
        if per_real:          # pool spaxels and noise realisations (data are one realisation)
            med_mod = np.array([np.nanmedian(np.concatenate([r_[s] for r_ in pr])) for pr in per_real])
        else:
            med_mod = np.nanmedian(curves[:, s], axis=1)
        med_mod = np.maximum.accumulate(med_mod)
        if med_obs <= med_mod[0]:
            sb = SIGMA_INT_FLOOR; unresolved[s] = True
        elif med_obs >= med_mod[-1]:
            sb = float(np.sqrt(max(med_obs ** 2 - med_mod[0] ** 2, SIGMA_INT_FLOOR ** 2)))
        else:
            sb = float(np.interp(med_obs, med_mod, SIGMA_INT_GRID))
        sb = max(sb, SIGMA_INT_FLOOR)
        # each spaxel's model width at sb (linear interpolation along the grid)
        j = int(np.clip(np.searchsorted(SIGMA_INT_GRID, sb) - 1, 0, SIGMA_INT_GRID.size - 2))
        f = (min(sb, SIGMA_INT_GRID[-1]) - SIGMA_INT_GRID[j]) / (SIGMA_INT_GRID[j + 1] - SIGMA_INT_GRID[j])
        mod_at = curves[j, s] * (1 - f) + curves[j + 1, s] * f
        sig_int[s] = sb
        corr[s] = sb / mod_at                       # intrinsic / instrumental width at sb
    Qg = maps["Qg"][iy, ix]
    Q_fm = Qg * corr
    # mask-emulation check: masked channels per spaxel, data vs model at the median solution
    chan_check = None
    if nchan_model and m_crop is not None:
        jsol = int(np.argmin(np.abs(SIGMA_INT_GRID - np.nanmedian(sig_int))))
        chan_check = (float(np.median(nchan_obs[iy - y_lo, ix - x_lo])),
                      float(np.median(nchan_model[jsol][iy - y_lo, ix - x_lo])))
    sbs_eq12 = beam_smearing_map(maps["mom1"], model.pix, model.beam)[iy, ix]
    # smearing part of the floor: remove the zero-smearing (channel-only) width in quadrature
    chan_only = model.chan / np.sqrt(2 * np.pi)
    sbs_model = np.sqrt(np.maximum(floor ** 2 - chan_only ** 2, 0))
    res = ~unresolved
    out = dict(
        N_spax=int(obs.size),
        median_sigma_EW_obs=float(np.nanmedian(obs)),
        median_sigma_floor_model=float(np.nanmedian(floor)),
        median_sigma_bs_model=float(np.nanmedian(sbs_model)),
        median_sigma_bs_eq12=float(np.nanmedian(sbs_eq12)),
        frac_unresolved=float(np.mean(unresolved)),
        median_correction_factor=float(np.nanmedian(corr)),
        median_sigma_int=float(np.nanmedian(sig_int)),
        median_sigma_int_resolved=float(np.nanmedian(sig_int[res])) if res.any() else np.nan,
        median_Qg=float(np.nanmedian(Qg)),
        median_Qg_fm=float(np.nanmedian(Q_fm)),
        median_Qg_fm_resolved=float(np.nanmedian(Q_fm[res])) if res.any() else np.nan,
        frac_Qg_fm_below_1=float(np.mean(Q_fm[np.isfinite(Q_fm)] < 1)) if np.isfinite(Q_fm).any() else np.nan,
        N_finite_Qg_fm=int(np.isfinite(Q_fm).sum()),
        frac_finite_Qg_fm=float(np.mean(np.isfinite(Q_fm))),
        frac_Qg_fm_below_1_all_fiducial=float(np.mean(Q_fm < 1)),
        model_masked_like_data=bool(m_crop is not None),
        cube_rms_K=float(rms) if np.isfinite(rms) else None,
        masked_channels_data_vs_model=chan_check,
        Qg_fm_is_lower_bound_where_unresolved=True,
    )
    np.savez(f"forward_model_{name}_spaxels.npz", iy=iy, ix=ix, sigma_obs=obs,
             sigma_floor=floor, sigma_bs_model=sbs_model, sigma_bs_eq12=sbs_eq12,
             sigma_int=sig_int, Qg=Qg, Qg_fm=Q_fm, R=maps["R"][iy, ix],
             curves=curves, sigma_int_grid=SIGMA_INT_GRID)
    return out


# ----------------------------------------------------------------------------------
# Task 2
# ----------------------------------------------------------------------------------
def kappa_150(name, model, sigma_int):
    from phangs_kappa import kappa_from_curve
    cube_f, (y_lo, x_lo), v_fine, dvf = model.cube(BEAM_150, max(sigma_int, 1.0))
    c = gaussian_filter1d(cube_f, max(sigma_int, 0.5) / dvf, axis=2, mode="constant")
    I = c.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mom1 = (c * v_fine[None, None, :]).sum(axis=2) / I
    det = I > DETECT_FRAC_150 * np.nanmax(I)
    ny, nx = I.shape
    yy, xx = np.indices((ny, nx), dtype=float)
    xd, yd, Rd = disc_coords(xx + x_lo, yy + y_lo, model.x0, model.y0, model.e_maj,
                             model.cos_i, model.pix)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_t = np.where(Rd > 0, xd / Rd, 0.0)
    use = det & np.isfinite(mom1) & (np.abs(cos_t) >= MIN_ABS_COS) & (Rd <= model.R_disc)
    edges = np.arange(0.0, model.R_disc + RING_150, RING_150)
    Rr, Vr = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if a >= model.R_disc:
            break
        s = use & (Rd >= a) & (Rd < b)
        if s.sum() < 10:
            continue
        w = I[s]
        vr = np.sum(w * model.sign * mom1[s] * cos_t[s]) / (model.sin_i * np.sum(w * cos_t[s] ** 2))
        Rr.append(np.sum(w * Rd[s]) / np.sum(w)); Vr.append(vr)
    Rr, Vr = np.array(Rr), np.array(Vr)
    good = Vr > 0
    Rr, Vr = Rr[good], Vr[good]
    k150 = kappa_from_curve(Rr, Vr) if Rr.size >= 2 else np.full(Rr.size, np.nan)
    # native-resolution mass-model kappa on the same radii, for reference
    rp, vp = model.m["r_prof_pc"], model.m["vcirc_prof"]
    Vn = vcirc_of(Rr, rp, vp) if Rr.size else Rr
    kn = kappa_from_curve(Rr, Vn) if Rr.size >= 2 else np.full(Rr.size, np.nan)
    np.savez(f"toomre_clean_{name}_kappa150.npz", R=Rr, V150=Vr, kappa150=k150,
             V_model=Vn, kappa_model_same_R=kn, beam_pc=BEAM_150, ring_pc=RING_150)
    return dict(n_rings=int(Rr.size), R_rings=Rr.round(1).tolist(),
                V150=np.round(Vr, 1).tolist(), V_model=np.round(Vn, 1).tolist(),
                kappa150=np.round(k150, 3).tolist())


# ----------------------------------------------------------------------------------
def main():
    files = sorted(glob.glob("toomre_clean_NGC*_maps.npz"))
    files = [f for f in files if os.path.dirname(f) in ("", ".")]
    if not files:
        raise SystemExit("no toomre_clean_NGC*_maps.npz: rerun the Call scripts with the "
                         "current toomre_corrections.py first")
    rows = []
    for f in files:
        name = re.search(r"(NGC\d{4})", f).group(1)
        maps = dict(np.load(f))
        chan, src = read_chan_kms(name, GALAXY_PARAMS.get(name, {}).get("chan_kms", np.nan))
        if not np.isfinite(chan):
            print(f"{name}: unknown channel width; set chan_kms in GALAXY_PARAMS"); continue
        model = DiscModel(maps, chan)
        print(f"\n{name}: channel {chan:.3f} km/s ({'header ' + src if src else 'GALAXY_PARAMS'}); "
              f"beam {model.beam:.1f} pc; cos i {model.cos_i:.3f} (R-map ellipse {model.cos_i_ellipse:.3f}); "
              f"geometry reproduces R map to {100 * model.R_geom_check:.1f}% (median)")
        print(f"  moment-1 fit: V_sys {model.vsys:.1f} km/s, amplitude {model.amp:+.2f} "
              f"(1 = mass-model V_circ; sign gives the receding side), rms {model.vel_rms:.1f} km/s, "
              f"{100 * model.frac_clipped:.0f}% of pixels clipped")
        flag = abs(model.pa_offset_best) > 10 and model.rms_at_best_pa < 0.7 * model.vel_rms
        print(f"  PA check: best kinematic major axis at {model.pa_offset_best:+.0f} deg from the "
              f"R-map axis (amplitude {model.amp_at_best_pa:.2f}, rms {model.rms_at_best_pa:.1f} km/s)"
              + ("  <-- the radius map's PA looks wrong: check position_angle in the Call script"
                 if flag else ""))
        s1 = smearing_test(name, model, maps)
        s2 = kappa_150(name, model, s1["median_sigma_int"])
        out = dict(galaxy=name, chan_kms=chan, cos_i=model.cos_i, cos_i_ellipse=model.cos_i_ellipse,
                   vsys=model.vsys, vel_amplitude=model.amp, vel_rms=model.vel_rms,
                   pa_offset_best=model.pa_offset_best, amp_at_best_pa=model.amp_at_best_pa,
                   smearing=s1, kappa150=s2)
        json.dump(out, open(f"forward_model_{name}.json", "w"), indent=2, default=float)
        print("  smearing: median sigma_EW obs {median_sigma_EW_obs:.2f}, model floor "
              "{median_sigma_floor_model:.2f}, sigma_bs model {median_sigma_bs_model:.2f} vs eq.12 "
              "{median_sigma_bs_eq12:.2f} km/s; unresolved {frac_unresolved:.0%}".format(**s1))
        if s1.get("masked_channels_data_vs_model"):
            a_, b_ = s1["masked_channels_data_vs_model"]
            print(f"  mask check: median masked channels per spaxel, data {a_:.1f} vs model {b_:.1f}")
        print("  intrinsic sigma median {median_sigma_int:.2f} km/s (resolved only "
              "{median_sigma_int_resolved:.2f}); median Q_g {median_Qg:.3g} -> forward-modelled "
              "{median_Qg_fm:.3g} (resolved only {median_Qg_fm_resolved:.3g}); "
              "Q_g,fm < 1: {frac_Qg_fm_below_1:.1%}".format(**s1))
        print(f"  150 pc rotation curve: {s2['n_rings']} rings at R = {s2['R_rings']} pc; "
              f"V150 = {s2['V150']} vs V_circ = {s2['V_model']} km/s")
        rows.append(out)

    if rows:
        keys = ["median_sigma_EW_obs", "median_sigma_floor_model", "median_sigma_bs_model",
                "median_sigma_bs_eq12", "frac_unresolved", "median_sigma_int", "median_Qg",
                "median_Qg_fm", "median_Qg_fm_resolved", "frac_Qg_fm_below_1"]
        with open("forward_model_summary.csv", "w") as fh:
            fh.write("galaxy,chan_kms,vel_amplitude,n_rings_150pc," + ",".join(keys) + "\n")
            for r in rows:
                fh.write(",".join([r["galaxy"], f"{r['chan_kms']:.3f}", f"{r['vel_amplitude']:.3f}",
                                   str(r["kappa150"]["n_rings"])]
                                  + [f"{r['smearing'][k]:.4g}" for k in keys]) + "\n")
        print("\nForward-modelled smearing (Q_g,fm is a lower bound where sigma_EW is unresolved)")
        print(f"{'galaxy':8s} {'sEW':>6s} {'floor':>6s} {'sbs_mod':>7s} {'sbs_eq12':>8s} "
              f"{'unres':>6s} {'s_int':>6s} {'Qg':>7s} {'Qg_fm':>7s} {'f<1':>6s}")
        for r in rows:
            s = r["smearing"]
            print(f"{r['galaxy']:8s} {s['median_sigma_EW_obs']:6.2f} {s['median_sigma_floor_model']:6.2f} "
                  f"{s['median_sigma_bs_model']:7.2f} {s['median_sigma_bs_eq12']:8.2f} "
                  f"{s['frac_unresolved']:6.0%} {s['median_sigma_int']:6.2f} {s['median_Qg']:7.3g} "
                  f"{s['median_Qg_fm']:7.3g} {s['frac_Qg_fm_below_1']:6.1%}")
        print("Wrote forward_model_summary.csv, forward_model_<NGC>.json, "
              "forward_model_<NGC>_spaxels.npz, toomre_clean_<NGC>_kappa150.npz")
        print("Next: run phangs_kappa.py to repeat the PHANGS comparison at 150 pc resolution.")


if __name__ == "__main__":
    main()
