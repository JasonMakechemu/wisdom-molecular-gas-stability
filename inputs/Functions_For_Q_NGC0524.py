#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  4 14:52:07 2023

@author: husmak
"""


import math
import numpy
import datetime
import numpy as np
from toomre_corrections import (kappa_maps_from_profile as _kappa_maps_from_profile,
                                radial_profile_to_map as _radial_profile_to_map,
                                match_cutout as _match_cutout,
                                jam_sigma_R as _jam_sigma_R,
                                color_range as _color_range,
                                robust_ylim as _robust_ylim,
                                USE_QG_FOR_LEGACY_PLOTS as _USE_QG)  # FIX Sep 2026
import uncertainties #python package for error propagation
import photutils.utils #detects and performs photometry of astronomical sources
import jampy as jampy_package
import matplotlib.pyplot as plt
import figstyle
figstyle.enforce_5x4()   # every figure and panel 5:4 (10:8 for large figures)
from astropy.nddata import CCDData
from scipy.stats import pearsonr
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import stats
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from astropy.nddata import Cutout2D

#allows for dealing with coordinate systems in Python
import astropy.units as u #imports astronomical units
from astropy.coordinates import SkyCoord  # High-level coordinates
from astropy.coordinates import Angle, Latitude, Longitude  # Angles

from statistics import median
from scipy.stats import gaussian_kde

from jampy.mge_vcirc import mge_vcirc
from jampy.jam_axi_proj import jam_axi_proj

from spectral_cube import SpectralCube


from uncertainties import ufloat
from uncertainties.umath import *
from uncertainties import unumpy
from uncertainties import unumpy as unp
from uncertainties import umath

import matplotlib
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['font.size'] = 14








def _bootstrap_kendalltau(x, y, n_boot=1000, seed=0):
    """
    Kendall-tau with a simple Monte-Carlo (bootstrap-resampling) 1-sigma
    uncertainty, so every correlation panel (sigma_EW, Sigma_g, kappa) reports
    tau in the same way instead of some being hardcoded by hand.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    tau0, p0 = stats.kendalltau(x, y, nan_policy="omit")

    rng = np.random.default_rng(seed)
    n = len(x)
    taus = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        taus[i] = stats.kendalltau(x[idx], y[idx], nan_policy="omit")[0]
    tau_std = np.nanstd(taus)
    return tau0, tau_std, p0


def _apply_four_side_ticks(ax, minor_subdivisions=2, major_len=6, minor_len=3):
    """Enable inward major/minor ticks on all four sides of a standard Matplotlib axis."""
    ax.minorticks_on()
    ax.tick_params(
        axis='both',
        which='major',
        direction='in',
        top=True,
        bottom=True,
        left=True,
        right=True,
        length=major_len
    )
    ax.tick_params(
        axis='both',
        which='minor',
        direction='in',
        top=True,
        bottom=True,
        left=True,
        right=True,
        length=minor_len
    )

    if minor_subdivisions is not None:
        ax.xaxis.set_minor_locator(AutoMinorLocator(minor_subdivisions))
        ax.yaxis.set_minor_locator(AutoMinorLocator(minor_subdivisions))



# ======================================================================
# FITS I/O + Masking
# ======================================================================

def open_fits_file(filename):
    """
    Opens the FITS file and returns (hdu, data, header).
    """
    hdu = fits.open(filename)
    data = hdu[0].data
    header = hdu[0].header
    hdu.info()
    return hdu, data, header


def create_masks(data):
    """
    Generates a basic 3.1-sigma mask using the first few channels as noise proxy.
    """
    std = np.nanstd(data[:3, :, :])
    mask = data > 3.1 * std
    return std, mask


# ======================================================================
# Spectral cube moments
# ======================================================================

inclination_of_galaxy = 23.7
cos_inclination = np.cos(np.radians(inclination_of_galaxy))


def generate_cubes(filename):
    cube = SpectralCube.read(filename)

    moment_0 = cube.with_spectral_unit(u.km / u.s).moment(order=0)
    moment_1 = cube.with_spectral_unit(u.km / u.s).moment(order=1)
    moment_2 = cube.with_spectral_unit(u.km / u.s).moment(order=2)

    return cube, moment_0, moment_1, moment_2


# ======================================================================
# Galaxy coordinate helpers
# ======================================================================

def galaxy_coordinates(moment_0, center_ra, center_dec):
    """
    Convert RA/Dec (ICRS) to pixel coordinates using moment0 WCS.
    """
    mom0header = moment_0.header
    wcs = WCS(mom0header)

    coord = SkyCoord(center_ra, center_dec)
    pixelx, pixely = wcs.world_to_pixel(coord)

    x_cen = pixelx
    y_cen = pixely
    position = (x_cen, y_cen)

    return position, x_cen, y_cen


# ======================================================================
# Moment map plotting (reads strict-mask products from disk)
# ======================================================================

def moment_0_image(position, size_of_cutout, moment_0, cos_inclination):
    """
    Reads the strict-mask moment-0 map (line-of-sight integrated intensity
    in K km/s) and multiplies by cos(i) to convert to face-on surface density.
    PHANGS-ALMA moment maps are delivered in projected (line-of-sight) units
    and are NOT corrected to face-on, so multiplying by cos(i) is required.
    """
    moment_0_data = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_mom0.fits")
    moment_0_data = moment_0_data.multiply(cos_inclination)  # FIX: face-on Sigma = Sigma_obs * cos i (was divided)

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(111, projection=moment_0_data.wcs)
    ax.set_facecolor("black")

    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec (J2000)")

    ra = ax.coords["ra"]
    dec = ax.coords["dec"]
    ra.set_ticks(number=2, direction="in", color="white")
    dec.set_ticks(number=3, direction="in", color="white")

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)
    ax.text(
        0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment="top", bbox=props
    )

    im = plt.imshow(moment_0_data, cmap="inferno", **_color_range(moment_0_data, 'linear'))
    plt.xlim(0, 181)
    plt.ylim(0, 181)

    cbar = plt.colorbar(im, fraction=0.046, pad=0)
    cbar.set_label("Integrated intensity ($\\mathrm{ K km\\,s^{-1}}$)", size=12, labelpad=20)

    fig.savefig("Integrated intensity of CO in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    fig.savefig("Integrated intensity of CO in NGC 0524 (strict mask).png", format="png", dpi=300, bbox_inches="tight")

    return moment_0_data


def moment_1_image(position, size_of_cutout, cube):
    moment_1_data = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_mom1.fits")

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection=moment_1_data.wcs)

    hdu = moment_1_data.to_hdu()
    mean_velocity = numpy.nanmean(hdu[0].data)

    im2 = plt.imshow((moment_1_data - mean_velocity), cmap="RdBu_r", **_color_range((moment_1_data - mean_velocity), 'diverging'))
    cbar = plt.colorbar(im2, pad=.07)
    cbar.set_label("Intensity weighted velocity (km/s)", size=16)

    cutout = Cutout2D((hdu[0].data - mean_velocity), position, size_of_cutout, wcs=moment_1_data.wcs)

    fig2 = plt.figure(figsize=(8, 8))
    ax2 = fig2.add_subplot(projection=cutout.wcs)

    the_image = plt.imshow(cutout.data, cmap="RdBu_r", origin="lower", **_color_range(cutout.data, 'diverging'))
    cbar = plt.colorbar(the_image, fraction=0.046, pad=0.25)
    cbar.set_label("Intensity weighted velocity (km/s)", size=12, labelpad=10)

    overlay2 = ax2.get_coords_overlay("fk5")
    overlay2[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay2[1].set_axislabel("Declination (J2000)", fontsize=16)

    fig2.savefig("Intensity weighted velocity of CO in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    fig2.savefig("Intensity weighted velocity of CO in NGC 0524 (strict mask).png", format="png", dpi=600)

    return moment_1_data, mean_velocity


def moment_2_image(position, size_of_cutout, cube):
    moment_2_data = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_mom2.fits")

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection=moment_2_data.wcs)

    im3 = plt.imshow(moment_2_data, cmap="inferno", **_color_range(moment_2_data, 'linear'))
    cbar = plt.colorbar(im3, pad=.07)
    cbar.set_label("Velocity (km/s)", size=16)

    hdu = moment_2_data.to_hdu()
    cutout = Cutout2D(hdu[0].data, position, size_of_cutout, wcs=moment_2_data.wcs)

    fig3 = plt.figure(figsize=(8, 8))
    ax3 = fig3.add_subplot(projection=cutout.wcs)

    the_image = plt.imshow(cutout.data, cmap="inferno", origin="lower", **_color_range(cutout.data, 'linear'))
    cbar = plt.colorbar(the_image, fraction=0.046, pad=0.25)
    cbar.set_label("Velocity Dispersion (km^2/s^2)", size=12, labelpad=10)

    overlay3 = ax3.get_coords_overlay("fk5")
    overlay3[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay3[1].set_axislabel("Declination (J2000)", fontsize=16)

    fig3.savefig("Effective Width of CO in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    fig3.savefig("Effective Width of CO in NGC 052 (strict mask).png", format="png", dpi=600)

    return moment_2_data


def linewidth_image(position, size_of_cutout, cube):
    sigma_map_data = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_ew.fits")

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(111, projection=sigma_map_data.wcs)
    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec (J2000)")

    ra = ax.coords["ra"]
    dec = ax.coords["dec"]
    ra.set_ticks(number=1)
    dec.set_ticks(number=3)

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)
    ax.text(
        0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment="top", bbox=props
    )

    im4 = plt.imshow(sigma_map_data, cmap="inferno", **_color_range(sigma_map_data, 'linear'))
    plt.xlim(0, 181)
    plt.ylim(0, 181)

    cbar = plt.colorbar(im4, pad=0)
    cbar.set_label("CO Effective Width ($\\mathrm{km\\,s^{-1}}$)", size=14, labelpad=10)

    fig.savefig("Effective Width of CO in NGC 0524 (strict mask).svg", format="svg", dpi=300)
    fig.savefig("Effective Width of CO in NGC 0524 (strict mask).png", format="png", dpi=300, bbox_inches="tight")

    return sigma_map_data


# ======================================================================
# Moment map error products (reads strict-mask error maps from disk)
# ======================================================================

def error_for_moment_0():
    mom0_error = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_emom0.fits")
    return mom0_error


def error_for_moment_1():
    mom1_error = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_emom1.fits")
    return mom1_error


def error_for_moment_2():
    mom2_error = CCDData.read("ngc0524_12m+7m_co21_2p5kms_strict_eew.fits")
    return mom2_error


# ======================================================================
# Angular to physical conversion
# ======================================================================

def arcsec_to_rad(distance_to_galaxy, arcsec_to_radian, inclination_of_galaxy, cos_inclination):
    """
    Convert 1 arcsec to pc at distance_to_galaxy (Mpc).
    """
    distance = distance_to_galaxy
    arcsec_to_rad_conversion_factor = arcsec_to_radian
    actual_size = (2 * distance * math.tan(arcsec_to_rad_conversion_factor / 2)) * 10**6
    return actual_size


# ======================================================================
# Galactocentric radius maps
# ======================================================================

def meshgrid_galactocentric_radius(cube, x_cen, y_cen, moment_2_data):
    moment_2 = moment_2_data
    xi, yi = np.meshgrid(
        (np.arange(moment_2.shape[1]) - x_cen),
        (np.arange(moment_2.shape[0]) - y_cen),
    )
    return xi, yi


def values_for_galactocentric_radius(xi, yi, position_angle, inclination_of_galaxy, cos_inclination):
    angle = position_angle
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    inc = inclination_of_galaxy
    cos_inc = cos_inclination

    x_proj = (xi * cos_a + yi * sin_a)
    x_proj /= cos_inc
    y_proj = (-xi * sin_a + yi * cos_a)

    return cos_a, sin_a, x_proj, y_proj


def get_gcradius(x_proj, y_proj, moment_2, position, size_of_cutout, BMAJ_projected, actual_size):
    scale_factor = actual_size * 0.146

    x_squared = np.square(x_proj * scale_factor)
    y_squared = np.square(y_proj * scale_factor)
    galactocentric_radius = np.sqrt(x_squared + y_squared)

    radius_min = 73.0  # FIX: R_SoI (Table 1)
    radius_max = 903.6  # FIX: R_disc (measured CO disc edge)

    bin_width = BMAJ_projected
    max_radius = 903.6  # FIX: R_disc (measured CO disc edge)

    num_bins = int(np.ceil(max_radius / bin_width))
    bin_edges = np.arange(0, (num_bins + 1) * bin_width, bin_width)

    gcr_mask = (galactocentric_radius >= radius_min) & (galactocentric_radius <= radius_max)
    selected_pixels = np.where(gcr_mask, galactocentric_radius, np.nan)

    gal_cutout_selected_pixels = Cutout2D(selected_pixels.data, position, size_of_cutout, wcs=moment_2.wcs)

    plt.imshow(selected_pixels.data, origin="lower", **_color_range(selected_pixels.data, 'linear'))
    plt.show()

    hdu = fits.ImageHDU(data=galactocentric_radius, header=moment_2.hdu.header)
    gal_cutout = Cutout2D(hdu.data, position, size_of_cutout, wcs=moment_2.wcs)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection=gal_cutout.wcs)

    im = plt.imshow(gal_cutout.data, origin="lower", **_color_range(gal_cutout.data, 'linear'))
    cbar = plt.colorbar(im, fraction=0.046, pad=0.25)
    cbar.set_label("Radius in arcsec from galaxy center", size=12, labelpad=10)

    overlay = ax.get_coords_overlay("fk5")
    overlay[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay[1].set_axislabel("Declination (J2000)", fontsize=16)

    fig.savefig("Galactocentric Radius Map of CO in NGC 0524 s(trict mask).svg", format="svg", dpi=600)
    fig.savefig("Galactocentric Radius Map of CO in NGC 0524 (strict mask).png", format="png", dpi=600)

    plt.show()

    return (
        x_squared, y_squared, galactocentric_radius, gal_cutout,
        gcr_mask, selected_pixels, gal_cutout_selected_pixels,
        bin_width, max_radius, num_bins, bin_edges
    )


# ======================================================================
# Circular velocity, beta, and derivatives
# ======================================================================

def mge_vcirc_example(
    arcsec_to_radian, inclination_of_galaxy, distance_to_galaxy,
    actual_size, gravitational_constant, galaxy_black_hole_mass,
    radius_range, mass_to_light_ratio, mass_to_light_ratio_error,
    galaxy_inclination_error, black_hole_mass_error, black_hole_soi,
    n_mc=1000,
    out_prefix="MGE_vcirc_NGC0524"
):
    import numpy as np
    import matplotlib.pyplot as plt

    rad = radius_range * actual_size      # R in pc
    x   = np.log(rad)                     # ln(R) — used by get_kappa_values for gradient

    surf, sigma, qobs = np.loadtxt("values_0524.txt").T
    surf_ML = surf * mass_to_light_ratio

    mbh = galaxy_black_hole_mass

    # --- Nominal vcirc ---
    vcirc = mge_vcirc(
        surf_ML, sigma, qobs,
        inclination_of_galaxy, mbh,
        distance_to_galaxy, rad / actual_size
    )

    y = np.log(np.clip(vcirc, 1e-10, None))          # ln(vcirc)
    gradient_of_logs = np.gradient(y, x)              # d ln(vcirc) / d ln(R)

    # --- Monte Carlo ---
    perturbed_vcirc = []
    perturbed_y     = []

    for _ in range(n_mc):
        ml_perturb  = mass_to_light_ratio   + np.random.normal(0.0, mass_to_light_ratio_error)
        inc_perturb = inclination_of_galaxy + np.random.normal(0.0, galaxy_inclination_error)
        mbh_perturb = mbh                   + np.random.normal(0.0, black_hole_mass_error)

        surf_p = surf * ml_perturb

        vc_p = mge_vcirc(
            surf_p, sigma, qobs,
            inc_perturb, mbh_perturb,
            distance_to_galaxy, rad / actual_size
        )
        perturbed_vcirc.append(vc_p)
        perturbed_y.append(np.log(np.clip(vc_p, 1e-10, None)))

    perturbed_vcirc = np.asarray(perturbed_vcirc)
    perturbed_y     = np.asarray(perturbed_y)

    vcirc_median = np.nanmedian(perturbed_vcirc, axis=0)
    vcirc_p16    = np.nanpercentile(perturbed_vcirc, 16, axis=0)
    vcirc_p84    = np.nanpercentile(perturbed_vcirc, 84, axis=0)

    y_median = np.nanmedian(perturbed_y, axis=0)
    y_p16    = np.nanpercentile(perturbed_y, 16, axis=0)
    y_p84    = np.nanpercentile(perturbed_y, 84, axis=0)

    # errors_for_y is a uarray so that get_kappa_values can do:
    #   y_perturb = y + np.random.normal(0, unumpy.std_devs(errors_for_y))
    y_uncertainty = (y_p84 - y_p16) / 2.0
    errors_for_y  = unumpy.uarray(y_median, y_uncertainty)

    # --- Plot vcirc ---
    fig, ax = plt.subplots(figsize=(7, 5))

    if black_hole_soi is not None:
        ax.axvline(np.log10(black_hole_soi), color="purple", ls="--", lw=2,
                   label=r"$R_{\rm SoI}$")

    ax.plot(np.log10(rad), vcirc_median, lw=2, label=r"$V_{\rm circ}$ (median)")
    ax.fill_between(np.log10(rad), vcirc_p16, vcirc_p84,
                    alpha=0.25, label=r"16--84 percentile")

    ax.set_xlabel(r"$\log_{10}(R)\ \mathrm{(pc)}$")
    ax.set_ylabel(r"$V_{\rm circ}\ (\mathrm{km\,s^{-1}})$")
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(f"{out_prefix}_logR_vs_vcirc.png", dpi=600)
    fig.savefig(f"{out_prefix}_logR_vs_vcirc.svg", dpi=600)
    plt.show()

    # Return signature matches what Call_Functions unpacks:
    # vcirc, gradient_of_logs, y, errors_for_y, x = mge_vcirc_example(...)
    return vcirc, gradient_of_logs, y, errors_for_y, x


# ======================================================================
# Kappa, Q_gas, Sigma*, Vrms, Q_star, Q_total + helpers
# ======================================================================

def get_kappa_values(
    pi, CO_conversion_factor, radius_range, vcirc, gradient_of_logs, actual_size,
    galactocentric_radius, moment_0_data, sigma_map_data, gravitational_constant,
    inclination_of_galaxy, mass_to_light_ratio, distance_to_galaxy, y,
    errors_for_y, x, error, moment_2_plot, mass_to_light_ratio_error,
    galaxy_inclination_error, black_hole_mass_error
):
    moment_0_data = moment_0_data.to_hdu()
    # moment_0_data has already been multiplied by cos(i) in moment_0_image(),
    # so moment_0_data[0].data is already the face-on integrated intensity.
    surface_density = moment_0_data[0].data * CO_conversion_factor
    surface_density[surface_density == 0] = np.nan

    G = gravitational_constant

    sigma_map_data = sigma_map_data.to_hdu()
    small_sigma = sigma_map_data[0]

    big_sigma = surface_density
    big_sigma[big_sigma == 0] = np.nan

    kappa = np.sqrt(2) * (vcirc / (radius_range * actual_size)) * np.sqrt(1 + gradient_of_logs)
    rad = radius_range * actual_size

    surf, sigma, qobs = np.loadtxt("values_0524.txt").T
    mbh = 4.0e8

    perturbed_vcirc = []
    perturbed_gradient_list = []
    perturbed_kappa_list = []

    for i in range(1000):
        ml_perturb = mass_to_light_ratio + np.random.normal(loc=0, scale=mass_to_light_ratio_error)
        surf_perturb = surf * ml_perturb

        inclination_perturb = inclination_of_galaxy + np.random.normal(loc=0, scale=galaxy_inclination_error)
        perturbed_inclination = inclination_of_galaxy * (inclination_perturb / inclination_of_galaxy)

        mbh_perturb = mbh + np.random.normal(loc=0, scale=black_hole_mass_error)
        perturbed_mbh = mbh * (mbh_perturb / mbh)

        vcirc_perturb = mge_vcirc(
            surf_perturb, sigma, qobs, perturbed_inclination,
            perturbed_mbh, distance_to_galaxy, rad / actual_size
        )
        perturbed_vcirc.append(vcirc_perturb)

        y_perturb = np.log(np.asarray(vcirc_perturb, dtype=float))  # FIX: coherent with the perturbed curve
        gradient_perturb = np.gradient(y_perturb, x)
        perturbed_gradient_list.append(gradient_perturb)

        perturbed_kappa = np.sqrt(2) * (vcirc_perturb / (radius_range * actual_size)) * np.sqrt(1 + gradient_perturb)  # FIX: exact sqrt(2)
        perturbed_kappa_list.append(perturbed_kappa)

    ml_ratio_with_error = unumpy.uarray(mass_to_light_ratio, mass_to_light_ratio_error)

    kappa_median = np.nanmedian(perturbed_kappa_list, axis=0)
    sixteenth = numpy.nanpercentile(perturbed_kappa_list, 16, axis=0)
    eighty_fourth = numpy.nanpercentile(perturbed_kappa_list, 84, axis=0)
    kappa_with_error = unumpy.uarray(kappa_median, (eighty_fourth - kappa_median))

    from scipy.interpolate import interp1d
    max_radius = np.max(galactocentric_radius)

    max_kappa = np.max(kappa)
    min_kappa = np.min(kappa)

    lambda_value = -np.log(min_kappa / max_kappa) / np.max(rad)
    dec_kappa = max_kappa * np.exp(-lambda_value * rad)
    print(dec_kappa)

    interp_func = interp1d(rad, dec_kappa, kind="cubic", fill_value=0, bounds_error=False)
    kappa_2d = interp_func(galactocentric_radius)

    import matplotlib.colors as mcolors
    plt.figure(figsize=(8, 6))
    norm = mcolors.LogNorm(**_color_range(kappa_2d, 'log'))  # FIX: data-driven
    plt.imshow(
        kappa_2d, origin="lower", cmap="plasma",
        extent=[-max_radius, max_radius, -max_radius, max_radius], norm=norm
    )
    cbar = plt.colorbar(label="Interpolated Kappa")
    plt.xlabel("X-axis pc")
    plt.ylabel("Y-axis pc")
    pass  # FIX: figure title removed (titles only on Combined_plot figures)
    plt.savefig("kappa map 0524.png", dpi=300)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(radius_range, dec_kappa, color="b", linestyle="-", linewidth=2,
             label=r"$kappa = (1 - (r / r_{max})^2) \times 10^8$")
    plt.xlabel("Galactocentric Radius")
    plt.ylabel("Kappa")
    pass  # FIX: figure title removed (titles only on Combined_plot figures)
    plt.legend()
    plt.grid()

    max_kappa_error = np.max(unumpy.std_devs(kappa_with_error))
    min_kappa_error = np.min(unumpy.std_devs(kappa_with_error))

    lambda_value_error = -np.log(min_kappa_error / max_kappa_error) / np.max(rad)
    dec_kappa_error = max_kappa_error * np.exp(-lambda_value_error * rad)

    interp_func_error = interp1d(rad, dec_kappa_error, kind="cubic", fill_value="0", bounds_error=False)
    kappa_2d_error = interp_func_error(galactocentric_radius)

    # FIX (Sep 2026): map the actual MGE kappa(R) profile onto the radius map.
    # The legacy code used an exponential decay through only max(kappa) and min(kappa)
    # (or a clamped np.interp for NGC 1574), which is not the MGE profile at any radius
    # except the end points. Radii outside the computed profile are now NaN.
    kappa_2d, kappa_2d_error = _kappa_maps_from_profile(
        galactocentric_radius, radius_range * actual_size, kappa, perturbed_kappa_list)
    kappa_2d_with_error = unumpy.uarray(kappa_2d, np.abs(kappa_2d_error))

    unique_radii = numpy.unique(galactocentric_radius)
    sorted_radii = numpy.sort(unique_radii)
    
    radius_pc = radius_range * actual_size
    mask = radius_pc > 0
    
    kappa_median = np.nanmedian(perturbed_kappa_list, axis=0)
    kappa_16 = np.nanpercentile(perturbed_kappa_list, 16, axis=0)
    kappa_84 = np.nanpercentile(perturbed_kappa_list, 84, axis=0)
    
    radius_pc = radius_range * actual_size
    
    plt.figure(figsize=(8, 5))
    plt.plot(radius_pc, kappa_median, linewidth=2, label=r"Median $\kappa$")
    plt.fill_between(radius_pc, kappa_16, kappa_84, alpha=0.3, label="16th-84th percentile")
    plt.xlabel("Galactocentric Radius (pc)")
    plt.ylabel(r"$\kappa$")
    #plt.title(r"$\kappa(R)$")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("kappa_vs_radius_with_errors.png", dpi=300)
    plt.show()
    return (
        kappa_2d, surface_density, small_sigma, big_sigma, kappa,
        kappa_2d_error, max_kappa_error, min_kappa_error,
        kappa_2d_with_error, ml_ratio_with_error, unique_radii, sorted_radii
    )


def plot_kappa(kappa_2d, moment_2, position, size_of_cutout):
    hdu = fits.ImageHDU(data=kappa_2d, header=moment_2.hdu.header)
    cutout = Cutout2D(hdu.data, position, size_of_cutout, wcs=moment_2.wcs)

    kappa_fig = plt.figure(figsize=(8, 8))
    ax = kappa_fig.add_subplot(projection=cutout.wcs)

    image_of_kappa = plt.imshow(cutout.data, origin="lower", **_color_range(cutout.data, 'linear'))

    cbar = plt.colorbar(image_of_kappa, fraction=0.046, pad=0.25)
    cbar.set_label("Epicyclic Frequency", size=12, labelpad=10)

    overlay = ax.get_coords_overlay("fk5")
    overlay[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay[1].set_axislabel("Declination (J2000)", fontsize=16)

    kappa_fig.savefig("Map of Kappa parameter in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    kappa_fig.savefig("Map of Kappa parameter in NGC 0524 (strict mask).png", format="png", dpi=600)

    plt.show()


def plot_Q(
    small_sigma, kappa_2d, pi, gravitational_constant,
    big_sigma, moment_2_data, position, size_of_cutout,
    kappa_2d_error, kappa_2d_with_error, moment_2_plot, error, surface_density
):
    small_sigma_and_error = unumpy.uarray((small_sigma.data), moment_2_plot.data)
    big_sigma_and_error = unumpy.uarray(surface_density.data, error.data)

    Q = (small_sigma_and_error * kappa_2d_with_error) / (pi * gravitational_constant * big_sigma_and_error)
    Q_gas_to_plot = unumpy.nominal_values(Q)

    hdu = moment_2_data.to_hdu()
    cutout = Cutout2D(Q_gas_to_plot, position, size_of_cutout, wcs=moment_2_data.wcs)

    Q_fig = plt.figure(figsize=(8, 8))
    ax = Q_fig.add_subplot(projection=cutout.wcs)

    image_of_Q = plt.imshow(cutout.data, cmap="inferno", origin="lower", **_color_range(cutout.data, 'linear'))
    cbar = plt.colorbar(image_of_Q, fraction=0.046, pad=0.25)
    cbar.set_label(r"$Q_{gas}$", size=12, labelpad=10)

    overlay = ax.get_coords_overlay("fk5")
    overlay[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay[1].set_axislabel("Declination (J2000)", fontsize=16)

    Q_fig.savefig("Map of Q_gas parameter in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    Q_fig.savefig("Map of Q_gas parameter in NGC 0524 (strict mask).png", format="png", dpi=600)

    return Q, Q_gas_to_plot, small_sigma_and_error, big_sigma_and_error


'''
Code to calculate the stellar surface density in the region of my CO disk.

Stellar density equation is from Cappellari 2002, equation 1.

The for loop is creating an image of stellar surface density for each value of
surface_luminosity, dispersion, and axial ratio respectively. So 6 images. The stellar
surface density is acquired when each of the 6 images are overlayed on top of each other.
That is what the last plot represents.

The MGE parameters (surface_luminosity, dispersion, axial_ratio) from JAM are already
intrinsic, deprojected quantities, so no inclination correction is needed here.
'''


# ======================================================================
# Continuation: Functions_For_Q_NGC0524.py
# (Formatting cleanup only; functionality preserved)
# ======================================================================

def plot_stellar_surface_density(
    surface_luminosity, moment_2_data, position, size_of_cutout,
    dispersion, axial_ratio, x_squared, y_squared,
    ml_ratio_with_error, actual_size
):
    stellar_density_values = np.zeros_like(moment_2_data.data)
    stellar_density_error_values = np.zeros_like(moment_2_data.data)

    for i in range(len(surface_luminosity)):
        # FIX (Sep 2026): face-on MGE surface density (Cappellari 2002, eq. 1). 'surface_luminosity'
        # is the peak surface density I_j [Lsun/pc^2]; viewed face-on each Gaussian is circular
        # with central value I_j q'_j. Radius in arcsec = deprojected radius [pc] / actual_size.
        # The legacy expression divided I_j by 2 pi sigma_j^2 q_j and used mixed pc/arcsec units,
        # underestimating Sigma_* by orders of magnitude at kpc radii.
        _R2_arcsec = (x_squared + y_squared) / actual_size**2
        stellar_density = (surface_luminosity[i] * ml_ratio_with_error * axial_ratio[i]) * \
            np.exp(-_R2_arcsec / (2 * dispersion[i]**2))

        stellar_density_values += unumpy.nominal_values(stellar_density)
        stellar_density_error_values += unumpy.std_devs(stellar_density)

    sd_fig = plt.figure(figsize=(5, 4.4))  # extra height for top margin
    ax = sd_fig.add_subplot(111, projection=moment_2_data.wcs)
    ax.set_facecolor("black")
    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec. (J2000)")

    ra = ax.coords["ra"]
    dec = ax.coords["dec"]

    ra.set_ticks(number=2, direction="in", color="white", size=6)
    dec.set_ticks(number=3, direction="in", color="white", size=6)

    ra.set_minor_frequency(5)
    dec.set_minor_frequency(5)

    ra.display_minor_ticks(True)
    dec.display_minor_ticks(True)

    # Restrict primary WCS ticks to bottom/left only -- otherwise dec ticks
    # also draw on the right, duplicating the parsec secax_y ticks there.
    ra.set_ticks_position("b")
    dec.set_ticks_position("l")

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)
    ax.text(
        0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment="top", bbox=props
    )

    stellar_map = plt.imshow(
        np.log10(stellar_density_values),
        cmap="inferno",
        origin="lower"
    , **_color_range(np.log10(stellar_density_values), 'linear'))

    plt.xlim(0, 181)
    plt.ylim(0, 181)

    cbar = plt.colorbar(stellar_map, pad=0)
    cbar.set_label(
        r"$\rm \log_{10}(\Sigma_\ast/ \ M_\odot\,pc^{-2})$",
        size=12, labelpad=25, rotation=-90
    )

    _add_pc_secondary_axes(ax, color="white", show_xlabel=True)
    secax_y = ax.secondary_yaxis("right", functions=(_pix_to_pc, _pc_to_pix))
    secax_y.tick_params(direction="in", which="both", right=True, left=False,
                         colors="white", labelright=False)
    secax_y.yaxis.set_minor_locator(AutoMinorLocator())

    _add_scalebar(ax, length_pc=500, color="white", text_color="white", loc="top right")

    # More headroom for the top parsec axis + its label.
    sd_fig.subplots_adjust(top=0.80)

    sd_fig.savefig(
        "Stellar Surface Density in CO region in NGC 0524 (strict mask).svg",
        format="svg", dpi=300
    )
    sd_fig.savefig(
        "Stellar Surface Density in CO region in NGC 0524 (strict mask).png",
        format="png", dpi=300, bbox_inches="tight"
    )

    stellar_density_values_and_error = unumpy.uarray(
        stellar_density_values, stellar_density_error_values
    )

    return (
        stellar_density_values, stellar_density_values_and_error,
        stellar_density_error_values
    )

def values_needed_for_vrms_plot(
    surface_luminosity, dispersion, axial_ratio, galaxy_black_hole_mass,
    mass_to_light_ratio, radius_range, actual_size
):
    surf_lum = np.array(surface_luminosity)
    sigma_lum = np.array(dispersion)
    qobs_lum = np.array(axial_ratio)

    surf_pot = surf_lum
    sigma_pot = sigma_lum
    qobs_pot = qobs_lum

    mbh_vrms = galaxy_black_hole_mass / mass_to_light_ratio
    xbin = radius_range * actual_size
    ybin = np.zeros_like(xbin)  # FIX: sample the projected major axis (was the 45 deg diagonal)

    return surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, xbin, ybin, mbh_vrms


def plot_for_vrms(
    surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, mbh_vrms,
    xbin, ybin, inc, distance, mass_to_light_ratio, actual_size,
    mass_to_light_ratio_error, black_hole_mass_error, co_disk_radius
):
    jam = _jam_sigma_R(surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, inc, mbh_vrms, actual_size, xbin, ml=mass_to_light_ratio)  # FIX: intrinsic sigma_R(R, z=0) from jam_axi_intr (was projected moment)

    vrms = jam.model  # FIX: intrinsic radial dispersion sigma_R at z = 0 (km/s)

    perturbed_vrms = []
    for i in range(1000):
        ml_perturb = mass_to_light_ratio + np.random.normal(loc=0, scale=mass_to_light_ratio_error)
        perturbed_ml = mass_to_light_ratio * (ml_perturb / mass_to_light_ratio)

        mbh_perturb = mbh_vrms + np.random.normal(loc=0, scale=black_hole_mass_error / mass_to_light_ratio)  # FIX: mbh_vrms is M_BH/(M/L)
        perturbed_mbh = mbh_vrms * (mbh_perturb / mbh_vrms)

        jam_perturbed = _jam_sigma_R(surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, inc, perturbed_mbh, actual_size, xbin, ml=perturbed_ml)  # FIX: intrinsic sigma_R(R, z=0) from jam_axi_intr (was projected moment)

        perturbed_vrms.append(jam_perturbed.model)

    vrms_median = np.nanmedian(perturbed_vrms, axis=0)
    sixteenth = numpy.nanpercentile(perturbed_vrms, 16, axis=0)
    eighty_fourth = numpy.nanpercentile(perturbed_vrms, 84, axis=0)

    vrms_with_error = unumpy.uarray(vrms_median, (eighty_fourth - vrms_median))

    svd_fig = plt.figure(figsize=(8, 8))
    plt.plot(xbin, unumpy.nominal_values(vrms_with_error), color="blue")
    plt.errorbar(
        xbin,
        unumpy.nominal_values(vrms_with_error),
        unumpy.std_devs(vrms_with_error),
        0,
        label="Stellar Velocity Dispersion",
        fmt="o"
    )

    plt.xlabel("Radius in Parsec (pc)")
    plt.ylabel("Velocity (km/s)")
    plt.legend()

    plt.xlim([0, co_disk_radius])
    plt.xticks(np.arange(0, co_disk_radius, 100))

    plt.show()

    svd_fig.savefig(
        "Stellar Velocity Dispersion in CO region in NGC 0524 (strict mask).svg",
        format="svg", dpi=600
    )
    svd_fig.savefig(
        "Stellar Velocity Dispersion in CO region in NGC 0524 (strict mask).png",
        format="png", dpi=600
    )

    return vrms, vrms_with_error


def plot_kappa_logR(
    radius_range, vcirc, gradient_of_logs, actual_size,
    inclination_of_galaxy, distance_to_galaxy,
    mass_to_light_ratio, mass_to_light_ratio_error,
    galaxy_inclination_error, black_hole_mass_error,
    black_hole_soi,
    n_mc=1000,
    out_prefix="MGE_kappa_NGC0524",
    co_disk_radius=None,
):
    """
    Plot log10(R) vs epicyclic frequency kappa, with a Monte Carlo
    16-84 percentile uncertainty envelope.

    kappa = sqrt(2) * (V_circ / R) * sqrt(1 + d ln V_circ / d ln R)

    The MC envelope propagates uncertainty in M/L, inclination, and MBH
    through V_circ (via mge_vcirc) and then through the kappa formula,
    exactly mirroring the approach in mge_vcirc_example.

    Parameters
    ----------
    radius_range : array
        Radii in arcsec (same units passed to mge_vcirc_example).
    vcirc : array
        Nominal circular velocity from mge_vcirc_example [km/s].
    gradient_of_logs : array
        d ln V_circ / d ln R, already computed in mge_vcirc_example.
    actual_size : float
        pc per arcsec at the galaxy distance.
    inclination_of_galaxy : float
        Inclination in degrees.
    distance_to_galaxy : float
        Distance in Mpc.
    mass_to_light_ratio : float
    mass_to_light_ratio_error : float
    galaxy_inclination_error : float
    black_hole_mass_error : float
    black_hole_soi : float
        Sphere of influence radius in pc (plotted as vertical dashed line).
    n_mc : int
        Number of Monte Carlo realisations (default 1000).
    out_prefix : str
        Filename prefix for saved PNG/SVG.
    co_disk_radius : float or None
        Maximum observed radial extent of the CO disc, in pc (R_disc from
        Table 3 for this galaxy, e.g. 903.6 for NGC 0524). MB: "Is the
        second part of the previous sentence right? Check and correct if
        need be" -- i.e. does the plotted kappa profile actually span "the
        range of radii probed by the CO observations"? If given, this
        function checks that claim directly (rather than leaving it to be
        eyeballed) and clips the plotted range to match, so the figure and
        caption are self-consistently describing the same radial range.

    Returns
    -------
    rad : array
        Physical radii [pc].
    kappa : array
        Nominal kappa [km/s/pc].
    kappa_median : array
        MC median kappa.
    kappa_p16, kappa_p84 : arrays
        16th and 84th percentile envelopes.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from jampy.mge_vcirc import mge_vcirc

    rad = radius_range * actual_size          # R in pc
    x   = rad                                 # linear R in pc for x-axis

    # --- Nominal kappa ---
    kappa = np.sqrt(2) * (vcirc / rad) * np.sqrt(1 + gradient_of_logs)

    # --- Load MGE parameters ---
    surf, sigma, qobs = np.loadtxt("values_0524.txt").T
    mbh = 4.0e8

    # --- Monte Carlo ---
    perturbed_kappa_list = []

    for _ in range(n_mc):
        ml_p   = mass_to_light_ratio      + np.random.normal(0.0, mass_to_light_ratio_error)
        inc_p  = inclination_of_galaxy    + np.random.normal(0.0, galaxy_inclination_error)
        mbh_p  = mbh                      + np.random.normal(0.0, black_hole_mass_error)

        surf_p = surf * ml_p

        vc_p = mge_vcirc(
            surf_p, sigma, qobs,
            inc_p, mbh_p,
            distance_to_galaxy, rad / actual_size
        )

        # re-compute gradient on perturbed vcirc
        log_vc_p = np.log(np.clip(vc_p, 1e-10, None))
        log_r    = np.log(rad)
        grad_p   = np.gradient(log_vc_p, log_r)

        kappa_p = np.sqrt(2) * (vc_p / rad) * np.sqrt(np.clip(1 + grad_p, 0, None))
        perturbed_kappa_list.append(kappa_p)

    perturbed_kappa_list = np.asarray(perturbed_kappa_list)

    kappa_median = np.nanmedian(perturbed_kappa_list, axis=0)
    kappa_p16    = np.nanpercentile(perturbed_kappa_list, 16, axis=0)
    kappa_p84    = np.nanpercentile(perturbed_kappa_list, 84, axis=0)

    # -----------------------------------------------------------------
    # MB check: does the plotted radial range actually match "the range
    # of radii probed by the CO observations"? rad here is set entirely
    # by radius_range (an arcsec grid chosen upstream for the MGE/vcirc
    # calculation), which need not coincide with the CO disc extent.
    # We test this explicitly rather than asserting it in prose.
    # -----------------------------------------------------------------
    rad_min, rad_max = np.nanmin(rad), np.nanmax(rad)
    plot_rad, plot_kappa_med, plot_p16, plot_p84 = rad, kappa_median, kappa_p16, kappa_p84
    range_matches_co_disk = None

    if co_disk_radius is not None:
        # Does the grid extend at least as far as the observed CO disc,
        # and does it start close to the inner edge (R_SoI) rather than
        # far beyond it? (Allowing a small tolerance for grid-edge effects.)
        covers_co_disk = rad_max >= 0.99 * co_disk_radius
        starts_near_inner_edge = (
            black_hole_soi is None or rad_min <= 1.5 * black_hole_soi
        )
        range_matches_co_disk = covers_co_disk and starts_near_inner_edge

        print(
            f"[plot_kappa_logR] kappa grid spans {rad_min:.1f}-{rad_max:.1f} pc; "
            f"CO disc R_disc = {co_disk_radius:.1f} pc; "
            f"covers_co_disk={covers_co_disk}, "
            f"starts_near_inner_edge={starts_near_inner_edge}"
        )

        if not covers_co_disk:
            print(
                "[plot_kappa_logR] WARNING: the kappa grid does NOT reach the "
                "observed CO disc extent -- the caption's claim that this profile "
                "spans 'the range of radii probed by the CO observations' is FALSE "
                "for this galaxy. Consider rephrasing to 'over the radii shown' or "
                "extending radius_range to cover R_disc."
            )
        elif rad_max > 1.2 * co_disk_radius:
            print(
                "[plot_kappa_logR] NOTE: the kappa grid extends well beyond the "
                "observed CO disc extent. Clipping the plotted range to "
                "co_disk_radius so the figure matches the caption's claim."
            )
            keep = rad <= co_disk_radius
            plot_rad = rad[keep]
            plot_kappa_med = kappa_median[keep]
            plot_p16 = kappa_p16[keep]
            plot_p84 = kappa_p84[keep]

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7, 5))

    if black_hole_soi is not None:
        ax.axvline(
            black_hole_soi, color="purple", ls="--", lw=2,
            label=r"$R_{\rm SoI}$"
        )

    ax.plot(plot_rad, plot_kappa_med, lw=2, color="steelblue",
            label=r"$\kappa$ (median)")
    ax.fill_between(plot_rad, plot_p16, plot_p84,
                    alpha=0.25, color="steelblue",
                    label=r"16$-$84 percentile")

    ax.set_xlabel(r"$R\ (\mathrm{pc})$", fontsize=14)
    ax.set_ylabel(r"$\kappa\ (\mathrm{km\,s^{-1}\,pc^{-1}})$", fontsize=14)
    ax.legend(loc="best")

    # MB: x-axis tickmark numerical labels touch the axis; move them down
    # and pull the frame in slightly so the box does not touch the ticks.
    ax.tick_params(axis="x", which="major", pad=6)
    ax.tick_params(axis="both", which="both", direction="in")
    fig.subplots_adjust(bottom=0.16, right=0.97)

    fig.tight_layout()
    fig.savefig(f"{out_prefix}_R_vs_kappa.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{out_prefix}_R_vs_kappa.svg", dpi=600, bbox_inches="tight")
    plt.show()

    return rad, kappa, kappa_median, kappa_p16, kappa_p84, range_matches_co_disk
def _get_vrms_values_legacy(unique_radii, sorted_radii, xbin, vrms, galactocentric_radius, vrms_with_error):
    unique_vrms = numpy.interp(unique_radii, xbin, vrms)
    unique_vrms_error = numpy.interp(unique_radii, xbin, unumpy.std_devs(vrms_with_error))

    vrms_2d = np.zeros_like(galactocentric_radius)
    vrms_2d_error = np.zeros_like(galactocentric_radius)

    for i in range(len(unique_radii)):
        idx = np.where(galactocentric_radius == unique_radii[i])
        vrms_error_idx = idx

        vrms_2d[idx] = unique_vrms[i]
        vrms_2d_error[vrms_error_idx] = unique_vrms_error[i]

    vrms_2d_with_error = unumpy.uarray(vrms_2d, vrms_2d_error)

    return vrms_2d, vrms_2d_with_error


def get_vrms_values(unique_radii, sorted_radii, xbin, vrms, galactocentric_radius, vrms_with_error):
    '''
    FIX (Sep 2026): vectorised mapping of the JAM dispersion profile (xbin in pc) onto the
    radius map. Radii outside the profile are NaN instead of being clamped to the end values.
    '''
    vrms_2d = _radial_profile_to_map(galactocentric_radius, xbin, vrms, log=False)
    vrms_2d_error = _radial_profile_to_map(galactocentric_radius, xbin,
                                           unumpy.std_devs(vrms_with_error), log=False)
    vrms_2d_with_error = unumpy.uarray(vrms_2d, np.nan_to_num(np.abs(vrms_2d_error)))
    return vrms_2d, vrms_2d_with_error


def plot_vrms(vrms_2d, moment_2, position, size_of_cutout, vrms_2d_with_error):
    hdu = fits.ImageHDU(data=unumpy.nominal_values(vrms_2d_with_error), header=moment_2.hdu.header)
    cutout = Cutout2D(hdu.data, position, size_of_cutout, wcs=moment_2.wcs)

    vrms_fig = plt.figure(figsize=(8, 8))
    ax = vrms_fig.add_subplot(projection=cutout.wcs)

    image_of_vrms = plt.imshow(cutout.data, origin="lower", **_color_range(cutout.data, 'linear'))

    cbar = plt.colorbar(image_of_vrms, fraction=0.046, pad=0.25)
    cbar.set_label(r"$V_{rms}\ (km/s)$ ", size=12, labelpad=10)

    overlay = ax.get_coords_overlay("fk5")
    overlay[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay[1].set_axislabel("Declination (J2000)", fontsize=16)

    vrms_fig.savefig(
        "Map of Stellar Velocity Dispersion in NGC 0524 (strict mask).svg",
        format="svg", dpi=600
    )
    vrms_fig.savefig(
        "Map of Stellar Velocity Dispersion in NGC 0524 (strict mask).png",
        format="png", dpi=600
    )

    plt.show()


def plot_Q_star(
    vrms_2d, kappa_2d, pi, gravitational_constant,
    stellar_density_values, moment_2, position, size_of_cutout,
    vrms_2d_with_error, kappa_2d_with_error, stellar_density_values_and_error
):
    Q_star_with_error = (
        (vrms_2d_with_error * kappa_2d_with_error)
        / (3.36 * gravitational_constant * (stellar_density_values_and_error))  # FIX: collisionless disc, Toomre (1964)
    )

    Q_star_only = unumpy.nominal_values(Q_star_with_error)
    Q_star_error = unumpy.std_devs(Q_star_with_error)
    Q_star = unumpy.uarray(Q_star_only, Q_star_error)

    Q_star_to_plot = unumpy.nominal_values(Q_star)
    flat_Q_star = (Q_star_to_plot).flatten()
    flat_Q_star[flat_Q_star == 0] = np.nan
    print(np.nanmedian(flat_Q_star))

    hdu = fits.ImageHDU(data=Q_star_to_plot, header=moment_2.hdu.header)
    cutout = Cutout2D(hdu.data, position, size_of_cutout, wcs=moment_2.wcs)

    plt.figure(figsize=(8, 8))

    Q_star_fig = plt.figure(figsize=(8, 8))
    ax = Q_star_fig.add_subplot(projection=cutout.wcs)

    image_of_Q_star = plt.imshow(
        np.log10(cutout.data),
        cmap="inferno",
        origin="lower"
    , **_color_range(np.log10(cutout.data), 'linear'))

    cbar = plt.colorbar(image_of_Q_star, fraction=0.046, pad=0.25)
    cbar.set_label(r"$\log_{10}(Q_{star})$", size=12, labelpad=12)

    overlay = ax.get_coords_overlay("fk5")
    overlay[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay[1].set_axislabel("Declination (J2000)", fontsize=16)

    Q_star_fig.savefig("Map of Q_star parameter in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    Q_star_fig.savefig("Map of Q_star parameter in NGC 0524 (strict mask).png", format="png", dpi=600)

    plt.show()

    return Q_star, Q_star_to_plot, flat_Q_star


def plot_Q_total(Q, Q_star, moment_2, position, size_of_cutout, gal_cutout_selected_pixels):
    Q_val, Q_err = np.array(unumpy.nominal_values(Q)), np.array(unumpy.std_devs(Q))
    idx = np.where(np.logical_or(Q_val == 0, Q_err == 0))
    Q_val[idx] = np.nan
    Q_err[idx] = np.nan
    Q = unp.uarray(Q_val, Q_err)

    Q_star_val, Q_star_err = np.array(unumpy.nominal_values(Q_star)), np.array(unumpy.std_devs(Q_star))
    idx = np.where(np.logical_or(Q_star_val == 0, Q_star_err == 0))
    Q_star_val[idx] = np.nan
    Q_star_err[idx] = np.nan
    Q_star = unp.uarray(Q_star_val, Q_star_err)

    Q_total = ((1 / Q) + (1 / Q_star)) ** -1

    if _USE_QG:  # FIX round 6: legacy products use Q_g (primary), not the naive Q_T

        _qn = np.array(unumpy.nominal_values(Q), dtype=float)

        _qe = np.array(unumpy.std_devs(Q), dtype=float)

        _bad = ~np.isfinite(_qn) | (_qn <= 0)

        _qn[_bad] = np.nan

        _qe[_bad] = np.nan

        Q_total = unumpy.uarray(_qn, _qe)
    Q_total_to_plot = unumpy.nominal_values(Q_total)

    hdu = fits.ImageHDU(data=Q_total_to_plot, header=moment_2.hdu.header)
    Q_total_cutout = Cutout2D(hdu.data, position, size_of_cutout, wcs=moment_2.wcs)

    plt.figure(figsize=(5, 4))

    Q_total_fig = plt.figure(figsize=(5, 4))
    ax = Q_total_fig.add_subplot(111, projection=moment_2.wcs)

    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec (J2000)")

    ra = ax.coords["ra"]
    dec = ax.coords["dec"]
    ra.set_ticks(number=1)
    dec.set_ticks(number=3)

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)
    ax.text(
        0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment="top", bbox=props
    )

    image_of_Q_total = plt.imshow(Q_total_cutout.data, cmap="inferno", origin="lower", **_color_range(Q_total_cutout.data, 'linear'))

    plt.xlim(0, 181)
    plt.ylim(0, 181)

    cbar = plt.colorbar(image_of_Q_total, pad=0)
    cbar.set_label(r"$Q_{\rm g}$", size=14, labelpad=10)

    Q_total_fig.savefig("Map of Q_g parameter in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    Q_total_fig.savefig("Map of Q_g parameter in NGC 0524 (strict mask).png", format="png", dpi=600)

    plt.show()

    plt.figure(figsize=(8, 8))
    selected_pixels_Q_total = np.where(np.isfinite(gal_cutout_selected_pixels.data), Q_total_cutout.data, np.nan)
    plt.imshow(selected_pixels_Q_total, cmap="inferno", origin="lower", **_color_range(selected_pixels_Q_total, 'linear'))

    return Q_total, Q_total_to_plot, Q_total_cutout, selected_pixels_Q_total


def Q_total_error_map(moment_2, position, size_of_cutout, Q_total, gal_cutout_selected_pixels):
    Q_total_error_to_plot = unumpy.std_devs(Q_total)

    hdu = fits.ImageHDU(data=Q_total_error_to_plot, header=moment_2.hdu.header)
    Q_error_cutout = Cutout2D(hdu.data, position, size_of_cutout, wcs=moment_2.wcs)

    Q_error_fig = plt.figure(figsize=(8, 8))
    ax = Q_error_fig.add_subplot(projection=Q_error_cutout.wcs)

    image_of_Q_total = plt.imshow(Q_error_cutout.data, cmap="inferno", origin="lower", **_color_range(Q_error_cutout.data, 'linear'))

    cbar = plt.colorbar(image_of_Q_total, fraction=0.046, pad=0.25)
    cbar.set_label(r"Error for $Q_{\rm g}$", size=12, labelpad=10)

    overlay = ax.get_coords_overlay("fk5")
    overlay[0].set_axislabel("Right Ascension (J2000)", fontsize=16)
    overlay[1].set_axislabel("Declination (J2000)", fontsize=16)

    Q_error_fig.savefig("Map of Q_g Error in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    Q_error_fig.savefig("Map of Q_g Error in NGC 0524 (strict mask).png", format="png", dpi=600)

    plt.show()

    plt.figure(figsize=(8, 8))
    selected_pixels_Q_total_error = np.where(np.isfinite(gal_cutout_selected_pixels.data), Q_error_cutout.data, np.nan)
    plt.imshow(selected_pixels_Q_total_error, cmap="inferno", origin="lower", **_color_range(selected_pixels_Q_total_error, 'linear'))

    return Q_total_error_to_plot, Q_error_cutout, selected_pixels_Q_total_error


# ======================================================================
# Q vs R + Running percentile envelopes
# ======================================================================

def generate_q_and_r_arrays(
    Q, Q_total, galactocentric_radius,
    Q_total_cutout, Q_error_cutout,
    gal_cutout, selected_pixels_Q_total,
    selected_pixels_Q_total_error,
    gal_cutout_selected_pixels, Q_gas_to_plot,
    Q_star_to_plot
):
    qrfig, axs = plt.subplots(figsize=(8, 8))

    Q_total_val, Q_total_err = np.array(Q_total_cutout.data), np.array(Q_error_cutout.data)
    idx = np.where(np.logical_or(Q_total_val == 0, Q_total_err == 0))
    Q_total_val[idx] = np.nan
    Q_total_err[idx] = np.nan
    QvR_total = unp.uarray(Q_total_val, Q_total_err)

    masked_Q_total_val, masked_Q_total_err = np.array(selected_pixels_Q_total), np.array(selected_pixels_Q_total_error)
    masked_idx = np.where(np.logical_or(masked_Q_total_val == 0, masked_Q_total_err == 0))
    masked_Q_total_val[masked_idx] = np.nan
    masked_Q_total_err[masked_idx] = np.nan
    masked_QvR_total = unp.uarray(masked_Q_total_val, masked_Q_total_err)

    Q_to_plot = unumpy.nominal_values(QvR_total)
    Q_error_to_plot = unumpy.std_devs(QvR_total)

    masked_Q_to_plot = unumpy.nominal_values(masked_QvR_total)
    masked_Q_error_to_plot = unumpy.std_devs(masked_QvR_total)

    flat_q = Q_to_plot.flatten()
    flat_q_gas = _match_cutout(Q_gas_to_plot, Q_total_cutout).flatten()  # FIX: same pixels as Q_total (was full frame)
    flat_q_star = _match_cutout(Q_star_to_plot, Q_total_cutout).flatten()  # FIX: same pixels as Q_total (was full frame)
    flat_gc = (gal_cutout.data).flatten()
    flat_q_error = (Q_error_cutout.data).flatten()

    ind = np.argsort(flat_gc)

    flat_q = flat_q[ind]
    flat_q_gas = flat_q_gas[ind]
    flat_q_star = flat_q_star[ind]
    flat_gc = flat_gc[ind]
    flat_q_error = flat_q_error[ind]

    not_nan_idx = np.where(~np.isnan(flat_q))
    globals()['_FLAT_Q_VALID_IDX'] = not_nan_idx  # FIX: shared with components_of_both_Qs
    not_nan_idx_error = np.where(~np.isnan(flat_q_error))

    flat_q = flat_q[not_nan_idx]
    flat_q_gas = flat_q_gas[not_nan_idx]
    flat_q_star = flat_q_star[not_nan_idx]
    flat_gc = flat_gc[not_nan_idx]

    flat_q_error = flat_q_error[not_nan_idx]  # FIX: align errors with Q

    masked_flat_q = masked_Q_to_plot.flatten()
    masked_flat_gc = (gal_cutout_selected_pixels.data).flatten()
    masked_flat_q_error = (selected_pixels_Q_total_error).flatten()

    masked_ind = np.argsort(masked_flat_gc)

    masked_flat_q = masked_flat_q[masked_ind]
    masked_flat_gc = masked_flat_gc[masked_ind]
    masked_flat_q_error = masked_flat_q_error[masked_ind]

    masked_not_nan_idx = np.where(~np.isnan(masked_flat_q))
    globals()['_MASKED_Q_VALID_IDX'] = masked_not_nan_idx  # FIX: shared with components_of_both_Qs
    masked_not_nan_idx_error = np.where(~np.isnan(masked_flat_q_error))

    masked_flat_q = masked_flat_q[masked_not_nan_idx]
    masked_flat_gc = masked_flat_gc[masked_not_nan_idx]

    masked_flat_q_error = masked_flat_q_error[masked_not_nan_idx]  # FIX: align errors with Q

    print("Masked median Q", np.nanmedian(masked_flat_q))
    print("median Q", np.nanmedian(flat_q))
    print("Masked median Q error", np.nanmedian(masked_flat_q_error))

    return (
        qrfig, flat_q, flat_q_gas, flat_q_star, flat_gc, ind, flat_q_error, axs,
        masked_flat_q, masked_flat_gc, masked_flat_q_error
    )


def q_as_func_of_r(
    flat_gc, flat_q, qrfig, flat_q_error,
    Q_total_error_to_plot, axs, actual_size,
    Q_total_cutout, Q_error_cutout, black_hole_soi,
    co_disk_radius, inclination_of_galaxy,
    masked_flat_gc, masked_flat_q, masked_flat_q_error,
    selected_pixels_Q_total_error, selected_pixels_Q_total,
    bin_width, max_radius, num_bins, bin_edges, moment_2,
    bin_size, selected_pixels
):
    # MB: "the green line should go through all the red points, but it
    # does not". Root cause: flat_gc/flat_q arrive in raster (pixel) order,
    # not sorted by radius, so a rolling window over them is not a function
    # of radius at all -- it just wanders through whatever order the spaxels
    # were flattened in. The red points ARE a true radial binning (via
    # get_binned_x on width_data=flat_gc), so the two statistics were never
    # computed on a comparable basis. Sorting by radius here makes the
    # rolling window (and thus the green line) an actual function of R.
    _sort_idx = np.argsort(flat_gc)
    flat_gc = np.asarray(flat_gc)[_sort_idx]
    flat_q = np.asarray(flat_q)[_sort_idx]
    flat_q_error = np.asarray(flat_q_error)[_sort_idx]

    _masked_sort_idx = np.argsort(masked_flat_gc)
    masked_flat_gc = np.asarray(masked_flat_gc)[_masked_sort_idx]
    masked_flat_q = np.asarray(masked_flat_q)[_masked_sort_idx]
    masked_flat_q_error = np.asarray(masked_flat_q_error)[_masked_sort_idx]

    medians = []
    lowpercentile = []
    highpercentile = []

    medianerror = []
    lowpercentileerror = []
    highpercentileerror = []

    masked_medians = []
    masked_lowpercentile = []
    masked_highpercentile = []

    masked_medianerror = []
    masked_lowpercentileerror = []
    masked_highpercentileerror = []

    flat_error_of_q = (Q_error_cutout.data).flatten()
    median_error_of_q = np.nanmedian(flat_error_of_q)

    masked_flat_error_of_q = (selected_pixels_Q_total_error).flatten()
    masked_median_error_of_q = np.nanmedian(masked_flat_error_of_q)

    for i in range(len(flat_gc)):
        if 0 <= i < len(flat_gc):
            data_window = flat_q[i:int(i + (bin_size))]
            lowpercentile.append(numpy.nanpercentile(data_window, 16))
            highpercentile.append(numpy.nanpercentile(data_window, 84))

            data_window_error = flat_q_error[i:int(i + bin_size)]
            lowpercentileerror.append(numpy.nanpercentile(data_window_error, 16))
            highpercentileerror.append(numpy.nanpercentile(data_window_error, 84))
        else:
            data_window = np.nan
            lowpercentile.append(np.nan)
            highpercentile.append(np.nan)

            data_window_error = np.nan
            lowpercentileerror.append(np.nan)
            highpercentileerror.append(np.nan)

        medians.append(np.nanmedian(data_window))
        medianerror.append(np.nanmedian(data_window_error))

    y_errorbarsize = median_error_of_q
    print("Y ERROR BAR SIZE", y_errorbarsize)

    for i in range(len(masked_flat_gc)):
        if 0 <= i < len(masked_flat_gc) - int(i + bin_size):
            masked_data_window = masked_flat_q[i:int(i + bin_size)]
            masked_lowpercentile.append(numpy.nanpercentile(masked_data_window, 16))
            masked_highpercentile.append(numpy.nanpercentile(masked_data_window, 84))

            masked_data_window_error = masked_flat_q_error[i:int(i + bin_size)]
            masked_lowpercentileerror.append(numpy.nanpercentile(masked_data_window_error, 16))
            masked_highpercentileerror.append(numpy.nanpercentile(masked_data_window_error, 84))

            data_window_error = flat_q_error[i:int(i + bin_size)]
            lowpercentileerror.append(numpy.nanpercentile(data_window_error, 16))
            highpercentileerror.append(numpy.nanpercentile(data_window_error, 84))
        else:
            masked_data_window = np.nan
            masked_lowpercentile.append(np.nan)
            masked_highpercentile.append(np.nan)

            masked_data_window_error = np.nan
            masked_lowpercentileerror.append(np.nan)
            masked_highpercentileerror.append(np.nan)

        masked_medians.append(np.nanmedian(masked_data_window))
        masked_medianerror.append(np.nanmedian(masked_data_window_error))

    masked_y_errorbarsize = masked_median_error_of_q
    print("Y ERROR BAR SIZE", masked_y_errorbarsize)

    x_data = flat_q
    width_data = flat_gc

    bin_ranges = [(bin_edges[i], bin_edges[i + 1]) for i in range(len(bin_edges) - 1)]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    def get_binned_x(x_data, width_data, bin_ranges):
        binned_x = {i: [] for i in range(len(bin_ranges))}
        for x_value, width_value in zip(x_data, width_data):
            for bin_num, bin_range in enumerate(bin_ranges):
                if bin_range[0] <= width_value < bin_range[1]:
                    binned_x[bin_num].append(x_value)
        return binned_x

    binned_x = get_binned_x(x_data, width_data, bin_ranges)

    print(len(binned_x))
    print(len(bin_centers))

    mean_bin_data = tuple(np.nanmean(binned_x[i]) for i in range(len(bin_edges) - 1))
    median_bin_data = tuple(np.nanmedian(binned_x[i]) for i in range(len(bin_edges) - 1))

    plt.figure(figsize=(10, 8))
    plt.scatter((flat_gc), flat_q)

    plt.figure(figsize=(10, 8))
    plt.scatter((masked_flat_gc), masked_flat_q)
    plt.scatter((bin_centers), mean_bin_data, color="red")
    plt.scatter((bin_centers), median_bin_data, color="green")

    funcqr, axqr = plt.subplots(figsize=(10, 8))

    axis_coordinates_of_representative_error_bar = (140, 65)
    screen_coordinates_of_representative_error_bar = axqr.transAxes.transform(axis_coordinates_of_representative_error_bar)
    screen_to_data_transform = axqr.transData.inverted().transform
    data_coordinates_of_representative_error_bar = screen_to_data_transform(screen_coordinates_of_representative_error_bar)
    foo = data_coordinates_of_representative_error_bar

    cos_inclination = np.cos(math.radians(inclination_of_galaxy))

    plt.grid(zorder=2)

    color1 = "green"
    color2 = "red"

    my_scatter = plt.scatter(
        (flat_gc), flat_q, marker="o", color="black", alpha=1, s=1.25,
        edgecolors="none", zorder=1, label=r"$Q_{\rm g}$"
    )
    my_fill = plt.fill_between((flat_gc), lowpercentile, highpercentile, alpha=0.1, color=color1, zorder=2)
    my_median, = plt.plot(flat_gc, medians, color=color1, zorder=3, label=r"Running median of $Q_{\rm g}$")

    my_beam_scatter = plt.scatter((bin_centers), median_bin_data, color=color2, zorder=4, label=r"$Q_{\rm g}$ beam")

    my_line = plt.axvline(
        x=black_hole_soi, color="black", ls="--", lw=2, zorder=5, label=r"$R_\mathrm{SOI}$"
    )

    minor_locator = MultipleLocator(5)
    axqr.xaxis.set_minor_locator(minor_locator)
    # MB (Fig A1): "Add minor tickmarks on the y axis, and add tickmarks
    # on the top and right axes. There should be a difference between the
    # major and minor tickmarks along both axes."
    axqr.yaxis.set_minor_locator(AutoMinorLocator())
    axqr.tick_params(axis='both', which='major', direction='in', length=6,
                      top=True, right=True)
    axqr.tick_params(axis='both', which='minor', direction='in', length=3,
                      top=True, right=True)

    plt.errorbar(foo[0], foo[1], yerr=y_errorbarsize, capsize=3, marker="", color="black")
    plt.legend(loc=4, frameon=True)

    plt.xlabel(r"$R$ (pc)", fontsize=14)
    plt.ylabel(r"$Q_{\rm g}$", fontsize=14)

    plt.xlim([0, np.nanmax(masked_flat_gc)])
    _robust_ylim()  # FIX: data-driven (was fixed)

    plt.xticks(np.arange(0, np.nanmax(masked_flat_gc), 200))

    funcqr.savefig("Q as function of radius 0524 (strict mask).svg", format="svg", dpi=600)
    funcqr.savefig("Q as function of radius 0524 (strict mask).png", format="png", dpi=600)

    plt.show()

    plt.figure(figsize=(5, 4))

    Q_total_fig = plt.figure(figsize=(5, 4))
    ax = Q_total_fig.add_subplot(111, projection=moment_2.wcs)

    ax.set_xlabel("RA (J2000)")
    ax.set_ylabel("Dec (J2000)")

    ra = ax.coords["ra"]
    dec = ax.coords["dec"]
    ra.set_ticks(number=1)
    dec.set_ticks(number=3)

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)
    ax.text(
        0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment="top", bbox=props
    )

    image_of_Q_total = plt.imshow(Q_total_cutout.data, cmap="inferno", origin="lower", **_color_range(Q_total_cutout.data, 'linear'))

    plt.xlim(0, 181)
    plt.ylim(0, 181)

    cbar = plt.colorbar(image_of_Q_total, pad=0)
    cbar.set_label(r"$Q_{\rm g}$", size=14, labelpad=10)

    Q_total_fig.savefig("Map of Q_g parameter in NGC 0524 (strict mask).svg", format="svg", dpi=600)
    Q_total_fig.savefig("Map of Q_g parameter in NGC 0524 (strict mask).png", format="png", dpi=600)

    plt.show()

    # Combined_plot: shared builder (5:4 panels, y-axis covering the whole plot,
    # representative error bar placed in the emptiest region after the limits are set)
    import figstyle as _fs
    fig1, ax1, ax2 = _fs.combined_plot(
        "NGC0524", flat_gc, flat_q, lowpercentile, highpercentile, medians,
        bin_centers, median_bin_data, y_errorbarsize, black_hole_soi,
        Q_total_cutout, moment_2.wcs, 2.33e+07, 0.146,
        "Combined_plot_0524.png", "Combined_plot_0524.svg",
        color_range=_color_range(Q_total_cutout.data, 'linear'))

    plt.show()
    plt.show()

    return data_window, medians, lowpercentile, highpercentile, mean_bin_data, median_bin_data, binned_x


def variance_from_median(masked_flat_q):
    n = len(masked_flat_q)
    median_val = np.nanmedian(masked_flat_q)

    median_absolute_deviation = stats.median_abs_deviation(masked_flat_q)

    kde = gaussian_kde(masked_flat_q)
    pdf_at_median = kde(median_val)

    variance = 1 / (4 * n * pdf_at_median ** 2)
    standard_deviation = np.sqrt(variance)

    print("Variance", variance)
    print("standard_deviation", standard_deviation)

    return variance


# ======================================================================
# Component plots + correlations
# ======================================================================

def components_of_both_Qs(
    small_sigma_and_error, big_sigma_and_error, vrms_2d_with_error,
    stellar_density_values_and_error, kappa_2d_with_error,
    galactocentric_radius, gal_cutout, actual_size, moment_2,
    position, size_of_cutout, medians, flat_gc, flat_q, lowpercentile,
    highpercentile, inclination_of_galaxy, black_hole_soi, co_disk_radius,
    gcr_mask, masked_flat_q, gal_cutout_selected_pixels, bin_size, kappa_2d
):
    two_dplot_gaseous_velocity_dispersion = unumpy.nominal_values(small_sigma_and_error)
    two_dplot_gaseous_surface_density = unumpy.nominal_values(big_sigma_and_error)
    two_dplot_stellar_velocity_dispersion = unumpy.nominal_values(vrms_2d_with_error)
    two_dplot_stellar_surface_density = unumpy.nominal_values(stellar_density_values_and_error)
    two_dplot_epicyclic_frequency = unumpy.nominal_values(kappa_2d_with_error)

    gvd_hdu = fits.ImageHDU(data=two_dplot_gaseous_velocity_dispersion, header=moment_2.hdu.header)
    gvd_cutout = Cutout2D(gvd_hdu.data, position, size_of_cutout, wcs=moment_2.wcs)
    gvd_cutout = np.array(gvd_cutout.data)
    gsv_idx = np.where(gvd_cutout == 0)
    gvd_cutout[gsv_idx] = np.nan

    gsd_hdu = fits.ImageHDU(data=two_dplot_gaseous_surface_density, header=moment_2.hdu.header)
    gsd_cutout = Cutout2D(gsd_hdu.data, position, size_of_cutout, wcs=moment_2.wcs)
    gsd_cutout = np.array(gsd_cutout.data)
    gsd_idx = np.where(gsd_cutout == 0)
    gsd_cutout[gsd_idx] = np.nan

    svd_hdu = fits.ImageHDU(data=two_dplot_stellar_velocity_dispersion, header=moment_2.hdu.header)
    svd_cutout = Cutout2D(svd_hdu.data, position, size_of_cutout, wcs=moment_2.wcs)
    svd_cutout = np.array(svd_cutout.data)
    svd_idx = np.where(svd_cutout == 0)
    svd_cutout[svd_idx] = np.nan

    ssd_hdu = fits.ImageHDU(data=two_dplot_stellar_surface_density, header=moment_2.hdu.header)
    ssd_cutout = Cutout2D(ssd_hdu.data, position, size_of_cutout, wcs=moment_2.wcs)
    ssd_cutout = np.array(ssd_cutout.data)
    ssd_idx = np.where(ssd_cutout == 0)
    ssd_cutout[ssd_idx] = np.nan

    ef_hdu = fits.ImageHDU(data=two_dplot_epicyclic_frequency, header=moment_2.hdu.header)
    ef_cutout = Cutout2D(ef_hdu.data, position, size_of_cutout, wcs=moment_2.wcs)
    ef_cutout = np.array(ef_cutout.data)
    ef_idx = np.where(ef_cutout == 0)
    ef_cutout[ef_idx] = np.nan

    flat_gvd = (gvd_cutout).flatten()
    flat_gsd = (gsd_cutout).flatten()
    flat_svd = (svd_cutout).flatten()
    flat_ssd = (ssd_cutout).flatten()
    flat_ef = (ef_cutout).flatten()
    flat_gcr = (gal_cutout.data).flatten()

    flat_kappa = np.array(ef_cutout, dtype=float).flatten()  # FIX: cutout, aligned with the other arrays

    flat_gvd_selected_pixels = np.where(np.isfinite(gal_cutout_selected_pixels.data), gvd_cutout, np.nan).flatten()
    flat_gsd_selected_pixels = np.where(np.isfinite(gal_cutout_selected_pixels.data), gsd_cutout, np.nan).flatten()

    flat_svd_selected_pixels = np.where(np.isfinite(gal_cutout_selected_pixels.data), svd_cutout, np.nan).flatten()
    flat_ssd_selected_pixels = np.where(np.isfinite(gal_cutout_selected_pixels.data), ssd_cutout, np.nan).flatten()

    flat_ef_selected_pixels = np.where(np.isfinite(gal_cutout_selected_pixels.data), ef_cutout, np.nan).flatten()
    flat_gcr_selected_pixels = np.where(np.isfinite(gal_cutout_selected_pixels.data), gal_cutout.data, np.nan).flatten()

    ind = np.argsort(flat_gcr)

    flat_gvd = flat_gvd[ind]
    flat_gsd = flat_gsd[ind]
    flat_svd = flat_svd[ind]
    flat_ssd = flat_ssd[ind]
    flat_ef = flat_ef[ind]
    flat_gcr = flat_gcr[ind]
    flat_kappa = flat_kappa[ind]

    selected_pixels_ind = np.argsort(flat_gcr_selected_pixels)

    flat_gvd_selected_pixels = flat_gvd_selected_pixels[selected_pixels_ind]
    flat_gsd_selected_pixels = flat_gsd_selected_pixels[selected_pixels_ind]
    flat_svd_selected_pixels = flat_svd_selected_pixels[selected_pixels_ind]
    flat_ssd_selected_pixels = flat_ssd_selected_pixels[selected_pixels_ind]
    flat_ef_selected_pixels = flat_ef_selected_pixels[selected_pixels_ind]
    flat_gcr_selected_pixels = flat_gcr_selected_pixels[selected_pixels_ind]

    not_nan_idx = globals().get('_FLAT_Q_VALID_IDX', np.where(~np.isnan(flat_q)))  # FIX: same spaxels as flat_q

    flat_gcr = flat_gcr[not_nan_idx]
    flat_gvd = flat_gvd[not_nan_idx]
    flat_gsd = flat_gsd[not_nan_idx]
    flat_svd = flat_svd[not_nan_idx]
    flat_ssd = flat_ssd[not_nan_idx]
    flat_ef = flat_ef[not_nan_idx]
    flat_kappa = flat_kappa[not_nan_idx]

    flat_gcr_gvd = flat_gcr.copy()  # FIX: flat_gcr is already filtered above
    flat_gcr_gsd = flat_gcr.copy()  # FIX: flat_gcr is already filtered above
    flat_gcr_svd = flat_gcr.copy()  # FIX: flat_gcr is already filtered above
    flat_gcr_ssd = flat_gcr.copy()  # FIX: flat_gcr is already filtered above
    flat_gcr_ef = flat_gcr.copy()  # FIX: flat_gcr is already filtered above
    flat_gcr_kappa = flat_kappa.copy()  # FIX: flat_kappa is already filtered above

    selected_pixels_not_nan_idx = globals().get('_MASKED_Q_VALID_IDX', np.where(~np.isnan(masked_flat_q)))  # FIX: same spaxels as masked_flat_q

    flat_gcr_selected_pixels = flat_gcr_selected_pixels[selected_pixels_not_nan_idx]

    flat_gvd_selected_pixels = flat_gvd_selected_pixels[selected_pixels_not_nan_idx]
    flat_gsd_selected_pixels = flat_gsd_selected_pixels[selected_pixels_not_nan_idx]
    flat_svd_selected_pixels = flat_svd_selected_pixels[selected_pixels_not_nan_idx]
    flat_ssd_selected_pixels = flat_ssd_selected_pixels[selected_pixels_not_nan_idx]
    flat_ef_selected_pixels = flat_ef_selected_pixels[selected_pixels_not_nan_idx]

    # Kendall tau correlation
    ktau_Q_gvd = stats.kendalltau([flat_gvd], [flat_q], nan_policy="omit")
    ktau_Q_svd = stats.kendalltau([flat_svd], [flat_q], nan_policy="omit")
    ktau_Q_gsd = stats.kendalltau([flat_gsd], [flat_q], nan_policy="omit")
    ktau_Q_kappa = stats.kendalltau([flat_ef], [flat_q], nan_policy="omit")

    masked_ktau_Q_gvd = stats.kendalltau([flat_gvd_selected_pixels], [masked_flat_q], nan_policy="omit", method="auto")
    masked_ktau_Q_svd = stats.kendalltau([flat_svd_selected_pixels], [masked_flat_q], nan_policy="omit")
    masked_ktau_Q_gsd = stats.kendalltau([flat_gsd_selected_pixels], [masked_flat_q], nan_policy="omit", method="auto")
    masked_ktau_Q_kappa = stats.kendalltau([flat_ef_selected_pixels], [masked_flat_q], nan_policy="omit")
    print("masked KTAU KAPPA", masked_ktau_Q_kappa)

    print("masked KTAU GVD", masked_ktau_Q_gvd)
    print("masked KTAU GSD", masked_ktau_Q_gsd)

    mfuncqgvd, maxqgvd = plt.subplots(figsize=(5, 4))
    plt.scatter(
        flat_gvd_selected_pixels, masked_flat_q, marker="o", color="black", alpha=1,
        s=1.25, edgecolors="none",
        label=r"$\tau$ = " + str(round(masked_ktau_Q_gvd[0], 2))
    )
    plt.xlabel(r"Molecular Gas Velocity Dispersion - $\sigma_{g}$ ($\mathrm{km\,s^{-1}}$)", fontsize=14)
    plt.ylabel(r"$Q_{\rm g}$", fontsize=14)
    plt.legend(loc=4)
    plt.xticks(np.arange(0, 35, 10))
    mfuncqgvd.savefig("masked q vs gvd ngc0524", dpi=300, bbox_inches="tight")
    plt.show()

    funcqgvd, axqgvd = plt.subplots(figsize=(8, 8))
    plt.scatter(
        flat_gvd, flat_q, marker="o", color="black", alpha=1, s=1.25,
        edgecolors="none", label=r"$\tau$ = " + str(ktau_Q_gvd[0])
    )
    plt.xlabel("Gaseous Velocity Dispersion")
    plt.ylabel(r"$Q_{\rm g}$")
    plt.legend(loc=4)
    funcqgvd.savefig("q vs gvd ngc0524", dpi=800)
    plt.show()

    return (
        two_dplot_gaseous_velocity_dispersion, two_dplot_gaseous_surface_density,
        two_dplot_stellar_velocity_dispersion, two_dplot_stellar_surface_density,
        two_dplot_epicyclic_frequency, flat_gvd, flat_gsd, flat_svd, flat_ssd,
        flat_ef, flat_gcr, ktau_Q_gvd, ktau_Q_svd, ktau_Q_gsd,
        flat_gvd_selected_pixels, flat_gsd_selected_pixels, flat_kappa,
        ktau_Q_kappa, masked_ktau_Q_kappa, flat_ef_selected_pixels
    )




def correlationplots(
    two_dplot_gaseous_velocity_dispersion,
    two_dplot_gaseous_surface_density,
    two_dplot_stellar_velocity_dispersion,
    two_dplot_stellar_surface_density,
    two_dplot_epicyclic_frequency,
    flat_q,
    masked_flat_q,
    flat_q_error,
    masked_flat_q_error,
    flat_gcr,
    flat_gc,
    flat_gvd,
    flat_gsd,
    flat_svd,
    flat_ssd,
    flat_ef,
    flat_kappa,
    flat_gvd_selected_pixels,
    flat_gsd_selected_pixels,
    flat_ef_selected_pixels=None,
):
    """
    Correlation plots for NGC0524.

    Produces masked/full correlation plots and the combined thesis figure
    for Q_g versus sigma_EW, Sigma_g and kappa when supplied.
    """

    # -------------------------------------------------
    # Sort by galactocentric radius
    # -------------------------------------------------
    ind = np.argsort(flat_gcr)

    flat_q = flat_q[ind]
    flat_gvd = flat_gvd[ind]
    flat_gsd = flat_gsd[ind]
    flat_svd = flat_svd[ind]
    flat_ssd = flat_ssd[ind]
    flat_ef = flat_ef[ind]
    flat_gcr = flat_gcr[ind]
    flat_kappa = flat_kappa[ind]
    flat_q_error = flat_q_error[ind]

    if flat_gc is None:
        flat_gc = flat_gcr.copy()
    else:
        flat_gc = np.asarray(flat_gc)

    selected_pixels_ind = np.argsort(flat_gc)
    flat_gc = flat_gc[selected_pixels_ind]
    flat_gvd_selected_pixels = flat_gvd_selected_pixels[selected_pixels_ind]
    flat_gsd_selected_pixels = flat_gsd_selected_pixels[selected_pixels_ind]
    if flat_ef_selected_pixels is not None:
        flat_ef_selected_pixels = np.asarray(flat_ef_selected_pixels)[selected_pixels_ind]
    masked_flat_q = masked_flat_q[selected_pixels_ind]
    masked_flat_q_error = masked_flat_q_error[selected_pixels_ind]

    # -------------------------------------------------
    # Remove NaNs from full arrays
    # -------------------------------------------------
    not_nan_idx = np.where(~np.isnan(flat_q))

    flat_q = flat_q[not_nan_idx]
    flat_gcr = flat_gcr[not_nan_idx]
    flat_gvd = flat_gvd[not_nan_idx]
    flat_gsd = flat_gsd[not_nan_idx]
    flat_svd = flat_svd[not_nan_idx]
    flat_ssd = flat_ssd[not_nan_idx]
    flat_ef = flat_ef[not_nan_idx]
    flat_kappa = flat_kappa[not_nan_idx]
    flat_q_error = flat_q_error[not_nan_idx]

    # -------------------------------------------------
    # Remove NaNs from masked arrays
    # -------------------------------------------------
    selected_pixels_not_nan_idx = np.where(~np.isnan(masked_flat_q))

    masked_flat_q = masked_flat_q[selected_pixels_not_nan_idx]
    masked_flat_q_error = masked_flat_q_error[selected_pixels_not_nan_idx]
    flat_gvd_selected_pixels = flat_gvd_selected_pixels[selected_pixels_not_nan_idx]
    flat_gsd_selected_pixels = flat_gsd_selected_pixels[selected_pixels_not_nan_idx]
    if flat_ef_selected_pixels is not None:
        flat_ef_selected_pixels = flat_ef_selected_pixels[selected_pixels_not_nan_idx]
    flat_gc = flat_gc[selected_pixels_not_nan_idx]

    # -------------------------------------------------
    # Kendall tau correlations (with bootstrap 1-sigma uncertainty,
    # consistent across all three panels -- MB: "obtained via a simple MCMC method")
    # -------------------------------------------------
    ktau_Q_gvd = stats.kendalltau(flat_gvd, flat_q, nan_policy="omit", method="auto")
    ktau_Q_svd = stats.kendalltau(flat_svd, flat_q, nan_policy="omit", method="auto")
    ktau_Q_gsd = stats.kendalltau(flat_gsd, flat_q, nan_policy="omit", method="auto")

    tau_gvd, tau_gvd_std, p_gvd = _bootstrap_kendalltau(flat_gvd_selected_pixels, masked_flat_q)
    tau_gsd, tau_gsd_std, p_gsd = _bootstrap_kendalltau(flat_gsd_selected_pixels, masked_flat_q)
    masked_ktau_Q_gvd = (tau_gvd, p_gvd)
    masked_ktau_Q_gsd = (tau_gsd, p_gsd)

    if flat_ef_selected_pixels is not None:
        tau_kappa, tau_kappa_std, p_kappa = _bootstrap_kendalltau(flat_ef_selected_pixels, masked_flat_q)
        masked_ktau_Q_kappa = (tau_kappa, p_kappa)
    else:
        tau_kappa, tau_kappa_std, p_kappa = np.nan, np.nan, np.nan
        masked_ktau_Q_kappa = (np.nan, np.nan)

    print("masked KTAU GVD", masked_ktau_Q_gvd, "+/-", tau_gvd_std)
    print("masked KTAU GSD", masked_ktau_Q_gsd, "+/-", tau_gsd_std)
    print("masked KTAU KAPPA", masked_ktau_Q_kappa, "+/-", tau_kappa_std)

    # -------------------------------------------------
    # Masked Q_T vs sigma_EW
    # -------------------------------------------------
    mfuncqgvd, ax_masked = plt.subplots(figsize=(5, 4))
    ax_masked.scatter(
        flat_gvd_selected_pixels,
        masked_flat_q,
        marker="o",
        color="black",
        alpha=1,
        s=1.25,
        edgecolors="none",
        label=r"$\tau$ = " + str(round(masked_ktau_Q_gvd[0], 2))
    )
    ax_masked.set_xlabel(
        r"Molecular Gas Velocity Dispersion - $\sigma_{g}$ ($\mathrm{km\,s^{-1}}$)",
        fontsize=14,
    )
    ax_masked.set_ylabel(r"$Q_{\rm g}$", fontsize=14)
    ax_masked.legend(loc=4)
    ax_masked.set_xticks(np.arange(0, 35, 10))
    _apply_four_side_ticks(ax_masked)
    mfuncqgvd.savefig("masked q vs gvd ngc0524", dpi=300, bbox_inches="tight")
    plt.show()

    # -------------------------------------------------
    # Full Q_T vs sigma_EW
    # -------------------------------------------------
    funcqgvd, ax_full = plt.subplots(figsize=(8, 8))
    ax_full.scatter(
        flat_gvd,
        flat_q,
        marker="o",
        color="black",
        alpha=1,
        s=1.25,
        edgecolors="none",
        label=r"$\tau$ = " + str(round(ktau_Q_gvd[0], 2))
    )
    ax_full.set_xlabel("Gaseous Velocity Dispersion")
    ax_full.set_ylabel(r"$Q_{\rm g}$")
    ax_full.legend(loc=4)
    _apply_four_side_ticks(ax_full)
    funcqgvd.savefig("q vs gvd ngc0524", dpi=800)
    plt.show()

    # -----------------------------------------------------------------
    # Thesis Figure 2.5: three panels at their intended printed scale.
    # A common radius colourbar replaces redundant identical colourbars.
    # Keep the data, radial selection, and bootstrap results unchanged.
    # raw_figure bypasses the legacy global 5:4 figure-size monkey patch.
    # -----------------------------------------------------------------
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator

    panels = [
        (flat_gvd_selected_pixels, r"$\sigma_{\mathrm{EW}}$ ($\mathrm{km\,s^{-1}}$)", tau_gvd, tau_gvd_std),
        (flat_gsd_selected_pixels, r"$\Sigma_{\mathrm{g}}$ ($\mathrm{M_\odot\,pc^{-2}}$)", tau_gsd, tau_gsd_std),
    ]
    if flat_ef_selected_pixels is not None:
        panels.append((flat_ef_selected_pixels, r"$\kappa$ ($\mathrm{km\,s^{-1}\,pc^{-1}}$)", tau_kappa, tau_kappa_std))
    n_panels = len(panels)
    radius = np.asarray(flat_gc, dtype=float)
    q_values = np.asarray(masked_flat_q, dtype=float)
    valid_radius = np.isfinite(radius)
    if not np.any(valid_radius):
        raise ValueError("Figure 2.5: no finite galactocentric radii.")
    norm = Normalize(vmin=np.min(radius[valid_radius]), vmax=np.max(radius[valid_radius]))

    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 13, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": False}):
        fig1 = figstyle.raw_figure((8.0, 3.4))
        left, right, gap = 0.095, 0.985, 0.047
        width = (right - left - (n_panels - 1) * gap) / n_panels
        first_ax = None
        for j, (x_data, xlabel, tau, tau_std) in enumerate(panels):
            ax = fig1.add_axes([left + j * (width + gap), 0.19, width, 0.53], sharey=first_ax)
            if first_ax is None:
                first_ax = ax
            x_data = np.asarray(x_data, dtype=float)
            good = np.isfinite(x_data) & np.isfinite(q_values) & valid_radius
            sc = ax.scatter(x_data[good], q_values[good], c=radius[good],
                            cmap="inferno", norm=norm, alpha=1, s=4,
                            edgecolors="none", rasterized=True)
            ax.set_xlabel(xlabel, fontsize=13, labelpad=5)
            if j == 0:
                ax.set_ylabel(r"$Q_{\mathrm{g}}$", fontsize=14, labelpad=5)
            ax.text(0.5, 1.045, rf"$\tau={tau:.2f}\pm {tau_std:.2f}$",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=13)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            _apply_four_side_ticks(ax, major_len=4, minor_len=2)
            ax.tick_params(axis="both", which="major", labelsize=12.5, pad=3,
                           labelleft=(j == 0))
            ax.margins(x=0.04, y=0.05)
        cax = fig1.add_axes([0.33, 0.90, 0.36, 0.035])
        cbar = fig1.colorbar(sc, cax=cax, orientation="horizontal")
        cbar.ax.xaxis.set_ticks_position("bottom")
        cbar.ax.xaxis.set_label_position("top")
        cbar.set_label("Galactocentric radius (pc)", fontsize=13, labelpad=3)
        cbar.locator = MaxNLocator(nbins=4)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=12.5, length=3, pad=2)
        # Do not use bbox_inches='tight': it changes the physical export size.
        fig1.savefig("Combined_correlation_plot_full_ngc0524.png", dpi=600)
        fig1.savefig("Combined_correlation_plot_full_ngc0524.pdf", dpi=600)
        fig1.savefig("fig2_5_readable.pdf", dpi=600)  # latest thesis LaTeX filename
        fig1.savefig("Combined_correlation_plot_0524.svg", dpi=600)
    plt.show()

    return (
        two_dplot_gaseous_velocity_dispersion,
        two_dplot_gaseous_surface_density,
        two_dplot_stellar_velocity_dispersion,
        two_dplot_stellar_surface_density,
        two_dplot_epicyclic_frequency,
        flat_gvd,
        flat_gsd,
        flat_svd,
        flat_ssd,
        flat_ef,
        flat_gcr,
        ktau_Q_gvd,
        ktau_Q_svd,
        ktau_Q_gsd,
        flat_gvd_selected_pixels,
        flat_gsd_selected_pixels,
        flat_kappa,
        masked_ktau_Q_kappa,
        tau_kappa_std,
    )

# ======================================================================
# Helpers for figure presentation / reviewer-requested axis formatting
# ======================================================================

DISTANCE_TO_SOURCE_PC = 23_300_000.0   # 23.3 Mpc
PIX_SCALE_ARCSEC = 0.146               # arcsec / pixel
PC_PER_PIXEL = DISTANCE_TO_SOURCE_PC * PIX_SCALE_ARCSEC / 206265.0


def _pix_to_pc(x):
    return np.asarray(x) * PC_PER_PIXEL


def _pc_to_pix(x):
    return np.asarray(x) / PC_PER_PIXEL


def _add_pc_secondary_axes(ax, fontsize=11, color="black", show_xlabel=False):
    """
    Add a top secondary axis labelled in parsec. Attached to the displayed
    image pixel coordinates.
    """
    secax_x = ax.secondary_xaxis("top", functions=(_pix_to_pc, _pc_to_pix))

    if show_xlabel:
        secax_x.set_xlabel("Parsec (pc)", fontsize=fontsize, labelpad=10)

    secax_x.tick_params(direction="in", which="both", top=True, bottom=False, colors=color)
    secax_x.tick_params(which="major", length=6)
    secax_x.tick_params(which="minor", length=3)
    secax_x.tick_params(labelcolor="black")
    secax_x.xaxis.set_minor_locator(AutoMinorLocator())

    return secax_x


def _draw_border_pc_ticks(fig, ax, color="black", major_step=500, minor_step=100,
                           major_len_pt=6, minor_len_pt=3, lw=0.8, anchor_x=None):
    """
    Draw parsec tick marks at ax's right edge as standalone Figure-level
    artists. Used instead of ax.secondary_yaxis for panels that are not the
    rightmost one: under the negative wspace used to bring these panels
    together, a sibling panel's own right edge overlaps slightly into the
    next panel, and since that sibling is drawn afterward its image paints
    over anything attached directly to the axes in that sliver. Drawing the
    ticks on the figure itself (after every panel is in place) guarantees
    they are always the last thing painted, so they remain visible.

    ``anchor_x``, if given, is the figure-fraction x to align the tick edge
    to instead of ax's own bounding-box edge. Because of the panel overlap,
    ax's own edge sits slightly past the true visual seam between the two
    panels (that seam is where the next panel's own image begins) -
    passing that next panel's left edge here puts the ticks in the right
    spot.

    ``major_len_pt``/``minor_len_pt`` are physical tick lengths in points,
    matching the 6pt/3pt major/minor length used by the other tick marks
    in this figure (the WCS ticks and the top parsec axis).
    """
    fig.canvas.draw()
    pos = ax.get_position()
    x1 = anchor_x if anchor_x is not None else pos.x1
    fig_width_pt = fig.get_size_inches()[0] * 72.0
    major_frac = major_len_pt / fig_width_pt
    minor_frac = minor_len_pt / fig_width_pt
    y0, y1 = ax.get_ylim()
    pc_max = _pix_to_pc(max(y0, y1))
    minor_vals = np.arange(0, pc_max + minor_step, minor_step)
    major_vals = np.arange(0, pc_max + major_step, major_step)

    def y_data_to_fig_frac(yd):
        disp = ax.transData.transform((0, yd))
        return fig.transFigure.inverted().transform(disp)[1]

    for v in minor_vals:
        if v in major_vals:
            continue
        yp = _pc_to_pix(v)
        if min(y0, y1) <= yp <= max(y0, y1):
            yf = y_data_to_fig_frac(yp)
            fig.add_artist(plt.Line2D([x1 - minor_frac, x1], [yf, yf],
                                       transform=fig.transFigure, color=color, lw=lw,
                                       clip_on=False, zorder=50, solid_capstyle="butt"))
    for v in major_vals:
        yp = _pc_to_pix(v)
        if min(y0, y1) <= yp <= max(y0, y1):
            yf = y_data_to_fig_frac(yp)
            fig.add_artist(plt.Line2D([x1 - major_frac, x1], [yf, yf],
                                       transform=fig.transFigure, color=color, lw=lw,
                                       clip_on=False, zorder=50, solid_capstyle="butt"))

def _add_scalebar(ax, length_pc=500, frac_x=0.04, frac_y=0.06, height_pix=3,
                   color="black", text_color=None, fontsize=11,
                   loc="bottom left"):
    """
    Anchored via axes-fraction offsets (frac_x, frac_y) from the chosen
    corner, so it lands in the same relative spot in every panel regardless
    of how each panel's box was resized/letterboxed by colorbars, wspace,
    or aspect-ratio enforcement.
    """
    from matplotlib.patches import Rectangle
    if text_color is None:
        text_color = color

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    bar_len_data = _pc_to_pix(length_pc)

    # Convert this axis's own fraction offsets into its own data units.
    trans = ax.transAxes + ax.transData.inverted()
    origin_data = trans.transform((0, 0))
    corner_data_x = trans.transform((frac_x, 0))[0]
    corner_data_y = trans.transform((0, frac_y))[1]

    pad_x_data = abs(corner_data_x - origin_data[0])
    pad_y_data = abs(corner_data_y - origin_data[1])

    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)

    if loc == "top right":
        bar_x = xmax - pad_x_data - bar_len_data
        bar_y = ymax - pad_y_data - height_pix
        text_y = bar_y - 4
        text_va = "top"
    else:
        bar_x = xmin + pad_x_data
        bar_y = ymin + pad_y_data
        text_y = bar_y + height_pix + 4
        text_va = "bottom"

    ax.add_patch(Rectangle((bar_x, bar_y), bar_len_data, height_pix,
                            facecolor=color, edgecolor=color, lw=0.8, zorder=10))
    ax.text(bar_x + 0.5 * bar_len_data, text_y, f"{int(length_pc)} pc",
            color=text_color, fontsize=fontsize, ha="center", va=text_va, zorder=11)

def _set_wcs_ticks_all_sides(ax, show_left_labels=True, show_bottom_labels=True):
    """
    Configure WCSAxes ticks robustly.

    Important:
    - WCSAxes does not support normal Matplotlib ``tick_params`` for minor ticks
      except for ``length``.
    - Using ``tick_params(..., which="minor", top=..., right=...)`` raises the
      exact ValueError you hit.

    So here we use the WCSAxes/CoordinateHelper API directly:
    - put RA ticks on bottom+top
    - put Dec ticks on left+right
    - show minor ticks via ``display_minor_ticks``
    - only control label visibility on the left/bottom primary axes
    """
    ra = ax.coords["ra"]
    dec = ax.coords["dec"]

    # Major ticks
    ra.set_ticks(number=3, direction="in", size=6)
    dec.set_ticks(number=3, direction="in", size=6)

    # Minor ticks
    ra.set_minor_frequency(5)
    dec.set_minor_frequency(5)
    ra.display_minor_ticks(True)
    dec.display_minor_ticks(True)
    ra.tick_params(which="minor", length=3)
    dec.tick_params(which="minor", length=3)

    # Put tick marks on all four sides using the WCSAxes API.
    try:
        ra.set_ticks_position("bt")
        dec.set_ticks_position("lr")
    except Exception:
        # Older/newer Astropy versions can be slightly inconsistent here.
        # The figure will still render with the default WCS tick positions.
        pass

    # Keep primary-axis labels only where requested. The top/right parsec axes
    # are added separately with secondary_xaxis / secondary_yaxis.
    ra.set_ticklabel_visible(show_bottom_labels)
    dec.set_ticklabel_visible(show_left_labels)


def _finite_bbox(data, pad=8):
    """
    Bounding box around finite data for zooming into the useful map region.
    """
    arr = np.asarray(data)
    good = np.isfinite(arr)
    if not np.any(good):
        ny, nx = arr.shape
        return 0, nx - 1, 0, ny - 1

    yy, xx = np.where(good)
    xmin = max(int(xx.min()) - pad, 0)
    xmax = min(int(xx.max()) + pad, arr.shape[1] - 1)
    ymin = max(int(yy.min()) - pad, 0)
    ymax = min(int(yy.max()) + pad, arr.shape[0] - 1)
    return xmin, xmax, ymin, ymax



def make_combined_plot_0524_mbfix(
    flat_gc, flat_q, medians, lowpercentile, highpercentile,
    median_bin_data, bin_centers, y_errorbarsize,
    black_hole_soi, moment_2, Q_total_cutout
):
    """
    Minimal-change revision of the original 2-panel figure for
    Combined_plot_0524.png. The plot styling is kept as close as possible
    to the original, with only the requested changes applied:
      - legend/labels use $Q_{
m T}$
      - minor ticks added on the y-axis of the left panel
      - tick marks added on the top/right axes of the left panel
      - right panel zooms to the useful map area
      - right panel keeps the original axis style (no parsec secondary axes)
      - a labelled 500 pc scale bar is included in the map panel
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    fig1 = plt.figure(figsize=(15, 5))
    ax1 = fig1.add_subplot(121)
    ax2 = fig1.add_subplot(122, projection=moment_2.wcs)

    plt.subplots_adjust(wspace=0.35)

    ax1.grid(zorder=1)
    ax1.scatter(
        flat_gc, flat_q, marker="o", color="black", alpha=1, s=1.25,
        edgecolors="none", zorder=1, label=r"$Q_{\rm g}$"
    )
    ax1.fill_between(flat_gc, lowpercentile, highpercentile,
                     alpha=0.1, color="green", zorder=2)
    ax1.plot(flat_gc, medians, color="green", zorder=3,
             label=r"Running median of $Q_{\rm g}$")
    ax1.scatter(bin_centers, median_bin_data, color="red", zorder=4,
                label=r"$Q_{\rm g}$ beam")

    ax1.axvline(x=black_hole_soi, color="black", ls="--", lw=2, zorder=5,
                label=r"$R_{\rm SOI}$")

    minor_locator = MultipleLocator(20)
    ax1.xaxis.set_minor_locator(minor_locator)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

    # Top/right ticks requested by reviewer.
    ax1.tick_params(axis="both", direction="in", which="major", top=True, right=True)
    ax1.tick_params(axis="both", direction="in", which="minor", top=True, right=True)

    _robust_ylim(ax1)  # FIX: data-driven (was fixed)
    _yl = ax1.get_ylim()  # FIX: error-bar marker placed relative to the data range
    ax1.errorbar(0.15 * 904, _yl[0] + 0.8 * (_yl[1] - _yl[0]), yerr=y_errorbarsize, capsize=3, marker="", color="black")

    ax1.set_xlabel(r"$R$ (pc)", fontsize=14)
    ax1.set_ylabel(r"$Q_{\rm g}$", fontsize=14)
    ax1.legend(loc=1, fontsize=11, framealpha=1, facecolor='white')
    ax1.set_xlim([0, 904])
    ax1.set_xticks(np.arange(0, 904, 200))
    ax1.tick_params(axis="x", pad=6)  # keep tick labels clear of the axis line

    # -------------------------------------------------
    # Marginal Q_T histogram on the right side of the left panel
    # (MB: Table 3's "1-sigma spreads" are an awkward stand-in for the
    # actual Q_T distribution -- just show the distribution directly.)
    # -------------------------------------------------
    divider1 = make_axes_locatable(ax1)
    ax_hist = divider1.append_axes("right", size="20%", pad=0.05, sharey=ax1)
    good_q = flat_q[np.isfinite(flat_q)]
    ax_hist.hist(good_q, bins=40, range=ax1.get_ylim(), orientation="horizontal",  # FIX: follows data
                 color="black", alpha=0.6)
    ax_hist.set_ylim(ax1.get_ylim())
    ax_hist.set_xlabel(r"$N$", fontsize=12)
    ax_hist.tick_params(axis="y", labelleft=False)
    ax_hist.tick_params(direction="in", which="both", top=True, right=True)
    ax_hist.minorticks_on()

    ax2.set_xlabel("RA (J2000)")
    ax2.set_ylabel("Dec. (J2000)")

    ra = ax2.coords["ra"]
    dec = ax2.coords["dec"]

    image_of_Q_total = ax2.imshow(Q_total_cutout.data, cmap="inferno", origin="lower", **_color_range(Q_total_cutout.data, 'linear'))

    # Zoom in to the region that actually contains measurements, but keep
    # slightly more room than the tightest crop so the 500 pc scale bar stays visible.
    xmin, xmax, ymin, ymax = _finite_bbox(Q_total_cutout.data, pad=14)
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)

    _set_wcs_ticks_all_sides(ax2, show_left_labels=True, show_bottom_labels=True)
    try:
        # Top and right axes carry only the parsec secondary axes added
        # below -- restrict the WCS RA/Dec ticks to bottom/left only so
        # the two tick systems don't stack on top of each other.
        ax2.coords['ra'].set_ticks_position('b')
        ax2.coords['dec'].set_ticks_position('l')
    except Exception:
        pass
    _add_scalebar(ax2, length_pc=500, color="black", text_color="black")
    # MB: top/right axes in parsec, as for Figures 2-4.
    _add_pc_secondary_axes(ax2, color="black", show_xlabel=True)
    secax_y = ax2.secondary_yaxis("right", functions=(_pix_to_pc, _pc_to_pix))
    # Tick marks stay on the right axis; numeric labels are dropped since
    # the same parsec scale is already labelled on the top axis.
    secax_y.tick_params(direction="in", which="both", right=True, left=False, labelright=False)
    secax_y.yaxis.set_minor_locator(AutoMinorLocator())

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)
    ax2.text(
        0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=14,
        verticalalignment="top", bbox=props
    )

    cbar = plt.colorbar(image_of_Q_total, ax=ax2, pad=0)
    cbar.set_label(r"$Q_{\rm g}$", size=14, labelpad=20, rotation=-90)

    return fig1, ax1, ax2


# ======================================================================
# Derived products 3-panel plot
# ======================================================================


def oort_constant_A(radius_pc, vcirc):
    """
    Oort constant A(R) = 0.5 * (V_circ/R - dV_circ/dR), a direct measure of
    local shear, computed from the same V_circ(R) already used for kappa.

    MB (end of Section 4): "It may well be that the key quantity is not the
    epicyclic frequency but rather shear ... calculate the Oort constant A
    ... Does that reveal anything interesting, e.g. a positive correlation
    with Q_T? Check."

    Parameters
    ----------
    radius_pc : array
        Galactocentric radius in pc (same grid as vcirc).
    vcirc : array
        Circular velocity V_circ(R) in km/s, on the same grid.

    Returns
    -------
    A : array
        Oort constant A(R) in km/s/pc, on the same grid as radius_pc.
    """
    radius_pc = np.asarray(radius_pc, dtype=float)
    vcirc = np.asarray(vcirc, dtype=float)
    dVdR = np.gradient(vcirc, radius_pc)
    A = 0.5 * (vcirc / radius_pc - dVdR)
    return A


def qt_vs_shear_check(flat_gc, flat_q, radius_pc, vcirc, out_prefix="MGE_shear_NGC0524"):
    """
    Interpolates A(R) onto the spaxel grid used for Q_T and reports the
    Kendall-tau between Q_T and A, alongside the existing Q_T-kappa tau, so
    the two candidate stabilisers (rotation curve slope vs. shear) can be
    compared directly for this galaxy.

    Call site (add alongside the existing correlationplots(...) call, once
    mge_vcirc_example(...) has already been run for this galaxy):

        vcirc, gradient_of_logs, y, errors_for_y, x = mge_vcirc_example(...)
        A_of_R, tau_A, tau_A_std, p_A = qt_vs_shear_check(
            flat_gc, flat_q,
            radius_pc=radius_range * actual_size,
            vcirc=vcirc,
        )

    flat_gc and flat_q are already in scope wherever correlationplots(...)
    is called, since they are two of its own arguments.
    """
    radius_pc = np.asarray(radius_pc, dtype=float)
    vcirc = np.asarray(vcirc, dtype=float)

    # np.interp requires xp ascending; radius_range grids are usually
    # already increasing, but sort defensively so this does not silently
    # produce garbage if a future caller passes a descending grid.
    order = np.argsort(radius_pc)
    radius_pc_sorted = radius_pc[order]
    vcirc_sorted = vcirc[order]

    A_of_R = oort_constant_A(radius_pc_sorted, vcirc_sorted)
    A_at_spaxels = np.interp(flat_gc, radius_pc_sorted, A_of_R, left=np.nan, right=np.nan)  # FIX: no clamping

    good = np.isfinite(A_at_spaxels) & np.isfinite(flat_q)
    tau_A, tau_A_std, p_A = _bootstrap_kendalltau(A_at_spaxels[good], flat_q[good])

    print(f"Q_T vs Oort A: tau = {tau_A:.3f} +/- {tau_A_std:.3f}, p = {p_A:.3g}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(A_at_spaxels[good], flat_q[good], s=3, color="black", alpha=0.6,
               label=r"$\tau$ = " + f"{tau_A:.2f}" + r" $\pm$ " + f"{tau_A_std:.2f}")
    ax.set_xlabel(r"Oort constant $A$ ($\rm km\,s^{-1}\,pc^{-1}$)", fontsize=13)
    ax.set_ylabel(r"$Q_{\rm g}$", fontsize=13)
    ax.legend(loc="best", fontsize=11)
    _apply_four_side_ticks(ax)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_QT_vs_A.png", dpi=300, bbox_inches="tight")
    plt.show()

    return A_of_R, tau_A, tau_A_std, p_A


def compute_total_molecular_gas_mass(sigma_g_map, pixel_size_pc, mask=None, cos_inclination=None):
    """
    Total molecular gas mass M_H2 [Msun], obtained by summing the
    (already de-projected, face-on) molecular gas mass surface density
    map over all valid pixels and multiplying by the pixel area.

    MB (Section 5.1 comment, re: SFE): "What about using the SFEs instead
    (i.e. normalising the SFRs by the total cold molecular gas masses)?
    Is there a statistically significant correlation then? Check and add
    a comment." This is the missing ingredient needed for that check --
    SFE = SFR / M_H2 -- so it must be computed once per galaxy before the
    cross-galaxy correlation in sfe_vs_qt_check() (see
    cross_galaxy_summary_plots.py) can be run.

    Parameters
    ----------
    sigma_g_map : 2D array
        Face-on molecular gas mass surface density [Msun/pc^2] (i.e. the
        same quantity as two_dplot_gaseous_surface_density in this file,
        or its cutout).
    pixel_size_pc : float
        Linear size of one spaxel in pc (Table 1's "Spaxel size" column;
        16.5 pc for NGC 0524).
    mask : 2D bool array or None
        If given, only pixels where mask is True are summed (e.g. to
        exclude R < R_SoI). If None, all finite pixels are used.

    Returns
    -------
    m_h2 : float
        Total molecular gas mass in Msun.

    Example call site (after components_of_both_Qs / generate_q_and_r_arrays
    have produced two_dplot_gaseous_surface_density for this galaxy):

        m_h2_ngc0524 = compute_total_molecular_gas_mass(
            two_dplot_gaseous_surface_density, pixel_size_pc=16.5
        )
    """
    sigma_g_map = np.asarray(sigma_g_map, dtype=float)
    valid = np.isfinite(sigma_g_map)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    pixel_area_pc2 = pixel_size_pc ** 2
    # FIX (Sep 2026): sigma_g_map is face-on (x cos i) but pixel_area is a sky-plane area,
    # which covers pixel_area / cos i of the disc. Without dividing by cos i the mass is low by cos i.
    if cos_inclination is None:
        raise ValueError('pass cos_inclination= (the same cos i used for the face-on Sigma_g)')
    m_h2 = np.nansum(sigma_g_map[valid]) * pixel_area_pc2 / cos_inclination
    print(f"[compute_total_molecular_gas_mass] M_H2 = {m_h2:.3e} Msun "
          f"({np.sum(valid)} valid pixels, {pixel_size_pc} pc/pixel)")
    return m_h2


def log_variance_decomposition(flat_gvd, flat_gsd, flat_ef, out_prefix="MGE_kappa_NGC0524"):
    """
    Decomposes the spread of ln(Q_g) = ln(sigma_g) + ln(kappa) - ln(Sigma_g) - ln(pi*G)
    into the variance contributed by each term, over the spaxels where all three
    are finite and positive. This directly tests, with numbers rather than a
    correlation coefficient, which of sigma_g, kappa or Sigma_g actually accounts
    for most of the spaxel-to-spaxel scatter in Q_g for this galaxy.

    Returns a dict of variances, fractional contributions (ignoring covariance,
    reported for reference only), the pairwise correlation matrix of the log
    terms, and Var(ln Q_g) computed directly from the three terms together
    (which does include the covariance terms). Also saves these to an .npz so
    all seven galaxies can be compared side by side afterwards.
    """
    import numpy as np

    gvd = np.asarray(flat_gvd, dtype=float)
    gsd = np.asarray(flat_gsd, dtype=float)
    ef = np.asarray(flat_ef, dtype=float)

    valid = np.isfinite(gvd) & np.isfinite(gsd) & np.isfinite(ef) & (gvd > 0) & (gsd > 0) & (ef > 0)
    n_valid = int(np.sum(valid))

    ln_sigma = np.log(gvd[valid])
    ln_kappa = np.log(ef[valid])
    ln_Sigma = np.log(gsd[valid])

    var_sigma = np.var(ln_sigma, ddof=1)
    var_kappa = np.var(ln_kappa, ddof=1)
    var_Sigma = np.var(ln_Sigma, ddof=1)

    # Direct variance of ln(Q_g) up to the additive constant -ln(pi*G),
    # which does not affect the variance.
    ln_Qg = ln_sigma + ln_kappa - ln_Sigma
    var_Qg_direct = np.var(ln_Qg, ddof=1)

    var_sum = var_sigma + var_kappa + var_Sigma
    frac_sigma = var_sigma / var_sum if var_sum > 0 else np.nan
    frac_kappa = var_kappa / var_sum if var_sum > 0 else np.nan
    frac_Sigma = var_Sigma / var_sum if var_sum > 0 else np.nan

    corr_matrix = np.corrcoef(np.vstack([ln_sigma, ln_kappa, ln_Sigma]))

    print(f"Log-variance decomposition of Q_g ({n_valid} spaxels):")
    print(f"  Var(ln sigma_g) : {var_sigma:8.4f}  ({frac_sigma*100:5.1f}% of sum, ignoring covariance)")
    print(f"  Var(ln kappa)   : {var_kappa:8.4f}  ({frac_kappa*100:5.1f}% of sum, ignoring covariance)")
    print(f"  Var(ln Sigma_g) : {var_Sigma:8.4f}  ({frac_Sigma*100:5.1f}% of sum, ignoring covariance)")
    print(f"  Var(ln Q_g), direct (includes covariance terms): {var_Qg_direct:8.4f}")
    print("  Correlation matrix [sigma, kappa, Sigma]:")
    print(corr_matrix)

    result = {
        "n_valid": n_valid,
        "var_ln_sigma": var_sigma,
        "var_ln_kappa": var_kappa,
        "var_ln_Sigma": var_Sigma,
        "var_ln_Qg_direct": var_Qg_direct,
        "frac_sigma": frac_sigma,
        "frac_kappa": frac_kappa,
        "frac_Sigma": frac_Sigma,
        "corr_matrix": corr_matrix,
    }

    np.savez(f"{out_prefix}_log_variance_decomposition.npz", **result)

    return result


def plotderivedproducts(position, size_of_cutout, cube, sigma_map_data, moment_1_data, moment_0_data, moment_0, mean_velocity):
    """
    Minimal-change revision of derived_products_ngc0524.png.
    The original layout is preserved as closely as possible, with only:
      - tick marks added on the right side of the left and central panels
      - a labelled scale bar added within each panel
      - titles above each panel removed
      - no parsec secondary axes added
    """
    image_data = moment_0.data
    wcs = WCS(moment_0.header)

    image1 = sigma_map_data
    image2 = moment_1_data - mean_velocity
    image3 = moment_0_data

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, subplot_kw={"projection": wcs})

    textstr = "NGC0524"
    props = dict(boxstyle="square", facecolor="white", alpha=0.5)

    axes[0].set_facecolor("black")
    im0 = axes[0].imshow(image_data, cmap="inferno", aspect="equal", origin="lower", **_color_range(image_data, 'linear'))

    ra0, dec0 = axes[0].coords["ra"], axes[0].coords["dec"]
    ra0.set_ticks(number=3, direction="in", color="white")
    ra0.set_minor_frequency(5)
    ra0.set_ticklabel_visible(True)
    dec0.set_ticks(number=3, direction="in")

    axes[0].text(0.05, 0.95, textstr, transform=axes[0].transAxes, fontsize=14,
                 verticalalignment="top", bbox=props)
    axes[0].set_xlim(0, 181)
    axes[0].set_ylim(0, 181)

    ra0 = axes[0].coords["ra"]
    dec0 = axes[0].coords["dec"]
    ra0.set_ticks(number=2, direction="in", color="white", size=6)
    dec0.set_ticks(number=3, direction="in", color="white", size=6)
    ra0.set_minor_frequency(5)
    dec0.set_minor_frequency(5)
    ra0.display_minor_ticks(True)
    dec0.display_minor_ticks(True)
    _set_wcs_ticks_all_sides(axes[0], show_left_labels=True, show_bottom_labels=True)
    ra0.set_ticks_position("b")
    dec0.set_ticks_position("l")
    _add_pc_secondary_axes(axes[0], color="white", show_xlabel=False)

    cbar0 = plt.colorbar(im0, ax=axes, orientation="horizontal", fraction=0.046, pad=0.04)
    cbar0.set_ticks([0, 20, 40])
    cbar0.ax.set_position([0.1, 0.2, 1.2116, 0.025])
    cbar0.ax.tick_params(colors="black")
    cbar0.outline.set_edgecolor("black")

    im1 = axes[1].imshow(image2, cmap="RdBu_r", aspect="equal", origin="lower", **_color_range(image2, 'diverging'))
    ra1, dec1 = axes[1].coords["ra"], axes[1].coords["dec"]
    ra1.set_ticks(number=3, direction="in")
    ra1.set_minor_frequency(5)
    ra1.set_ticklabel_visible(True)
    dec1.set_ticks(number=0, direction="in")

    axes[1].text(0.05, 0.95, textstr, transform=axes[1].transAxes, fontsize=14,
                 verticalalignment="top", bbox=props)
    axes[1].set_xlim(0, 181)
    axes[1].set_ylim(0, 181)

    ra1 = axes[1].coords["ra"]
    dec1 = axes[1].coords["dec"]
    ra1.set_ticks(number=2, direction="in", color="black", size=6)
    dec1.set_ticks(number=3, direction="in", color="black", size=6)
    ra1.set_minor_frequency(5)
    dec1.set_minor_frequency(5)
    ra1.display_minor_ticks(True)
    dec1.display_minor_ticks(True)
    _set_wcs_ticks_all_sides(axes[1], show_left_labels=False, show_bottom_labels=True)
    ra1.set_ticks_position("b")
    dec1.set_ticks_position("l")
    _add_pc_secondary_axes(axes[1], color="black", show_xlabel=False)

    cbar1 = plt.colorbar(im1, ax=axes, orientation="horizontal", fraction=0.046, pad=0.04)
    cbar1.set_ticks([-180, 0, 180])
    cbar1.ax.set_position([0.1, 0.2, 0.8160, 0.025])

    im2 = axes[2].imshow(image1, cmap="inferno", aspect="equal", origin="lower", **_color_range(image1, 'linear'))
    ra2, dec2 = axes[2].coords["ra"], axes[2].coords["dec"]
    ra2.set_ticks(number=3, direction="in")
    ra2.set_minor_frequency(5)
    ra2.set_ticklabel_visible(True)
    dec2.set_ticks(number=0, direction="in")

    axes[2].text(0.05, 0.95, textstr, transform=axes[2].transAxes, fontsize=14,
                 verticalalignment="top", bbox=props)
    axes[2].set_xlim(0, 181)
    axes[2].set_ylim(0, 181)

    ra2 = axes[2].coords["ra"]
    dec2 = axes[2].coords["dec"]
    ra2.set_ticks(number=2, direction="in", color="black", size=6)
    dec2.set_ticks(number=3, direction="in", color="black", size=6)
    ra2.set_minor_frequency(5)
    dec2.set_minor_frequency(5)
    ra2.display_minor_ticks(True)
    dec2.display_minor_ticks(True)
    axes[2].coords["dec"].set_ticklabel_visible(False)
    _set_wcs_ticks_all_sides(axes[2], show_left_labels=False, show_bottom_labels=True)
    dec2.set_ticks_position("l")
    ra2.set_ticks_position("b")
    _add_pc_secondary_axes(axes[2], color="black", show_xlabel=False)
    secax_y2 = axes[2].secondary_yaxis("right", functions=(_pix_to_pc, _pc_to_pix))
    secax_y2.set_ylabel("Parsec (pc)", fontsize=11, labelpad=15)
    secax_y2.tick_params(direction="in", which="both", right=True, left=False, colors="black")
    secax_y2.yaxis.set_minor_locator(AutoMinorLocator())

    cbar2 = plt.colorbar(im2, ax=axes, orientation="horizontal", fraction=0.046, pad=0.04)
    cbar2.set_ticks([0, 10, 20])
    cbar2.ax.set_position([0.1, 0.2, 0.428, 0.025])
    cbar2.ax.tick_params(colors="white")
    cbar2.outline.set_edgecolor("white")

    # Labelled scale bars: white on the left (dark inferno) panel, black on
    # the other two.

    plt.subplots_adjust(wspace=-0.5)
    fig.canvas.draw()  # lock in final axis positions before placing scale bars

    _add_scalebar(axes[0], length_pc=500, frac_x=0.11, frac_y=0.06, color="white", text_color="white", loc="top right")
    _add_scalebar(axes[1], length_pc=500, frac_x=0.11, frac_y=0.06, color="black", text_color="black", loc="top right")
    _add_scalebar(axes[2], length_pc=500, frac_x=0.04, frac_y=0.06, color="black", text_color="black", loc="top right")

    _draw_border_pc_ticks(fig, axes[0], color="white", anchor_x=axes[1].get_position().x0)
    _draw_border_pc_ticks(fig, axes[1], color="black", anchor_x=axes[2].get_position().x0)
    # Reviewer requested removal of panel titles.
    for ax in axes:
        ax.set_xlabel(" ")
        ax.set_ylabel(" ")

    plt.subplots_adjust(wspace=-0.5)
    _draw_border_pc_ticks(fig, axes[0], color="white", anchor_x=axes[1].get_position().x0)
    _draw_border_pc_ticks(fig, axes[1], color="black", anchor_x=axes[2].get_position().x0)
    fig.text(0.125, 0.5, "Dec. (J2000)", va="center", rotation="vertical", fontsize=14)
    fig.text(0.5, -0.05, "RA (J2000)", ha="center", fontsize=14)
    fig.text(0.5, 1.05, "Parsec (pc)", ha="center", fontsize=14)

    plt.show()
    fig.savefig("derived_products_ngc0524.png", format="png", dpi=300, bbox_inches="tight", facecolor="white")


# ======================================================================
# Kendall-tau perturbation
# ======================================================================

def perturbedktau(
    flat_gvd_selected_pixels, flat_gsd_selected_pixels, masked_flat_q,
    masked_flat_q_error, flat_q, flat_q_error
):
    half = len(flat_gvd_selected_pixels) // 2

    gvd_first_half, gvd_second_half = flat_gvd_selected_pixels[:half], flat_gvd_selected_pixels[half:]
    gsd_first_half, gsd_second_half = flat_gsd_selected_pixels[:half], flat_gsd_selected_pixels[half:]
    Q_first_half, Q_second_half = masked_flat_q[:half], masked_flat_q[half:]  # FIX: masked Q
    Q_error_first_half, Q_error_second_half = masked_flat_q_error[:half], masked_flat_q_error[half:]

    gvd_full, gsd_full = flat_gvd_selected_pixels, flat_gsd_selected_pixels
    Q_full, Q_error_full = masked_flat_q, masked_flat_q_error

    num_samples = 100

    perturbed_ktau_Q_gvd_first_list = []
    perturbed_ktau_Q_gvd_second_list = []
    perturbed_ktau_Q_gvd_full_list = []

    perturbed_ktau_Q_gsd_first_list = []
    perturbed_ktau_Q_gsd_second_list = []
    perturbed_ktau_Q_gsd_full_list = []

    perturbed_pval_Q_gvd_first_list = []
    perturbed_pval_Q_gvd_second_list = []
    perturbed_pval_Q_gvd_full_list = []

    perturbed_pval_Q_gsd_first_list = []
    perturbed_pval_Q_gsd_second_list = []
    perturbed_pval_Q_gsd_full_list = []

    for i in range(num_samples):
        Q_perturb_first = Q_first_half + np.random.normal(loc=0, scale=Q_error_first_half)
        Q_perturb_second = Q_second_half + np.random.normal(loc=0, scale=np.abs(Q_error_second_half))
        Q_perturb_full = Q_full + np.random.normal(loc=0, scale=Q_error_full)

        tau_gvd_first, pval_gvd_first = stats.kendalltau(
            gvd_first_half, Q_perturb_first, nan_policy="omit", method="auto"
        )
        tau_gsd_first, pval_gsd_first = stats.kendalltau(
            gsd_first_half, Q_perturb_first, nan_policy="omit", method="auto"
        )

        tau_gvd_second, pval_gvd_second = stats.kendalltau(
            gvd_second_half, Q_perturb_second, nan_policy="omit", method="auto"
        )
        tau_gsd_second, pval_gsd_second = stats.kendalltau(
            gsd_second_half, Q_perturb_second, nan_policy="omit", method="auto"
        )

        tau_gvd_full, pval_gvd_full = stats.kendalltau(
            gvd_full, Q_perturb_full, nan_policy="omit", method="auto"
        )
        tau_gsd_full, pval_gsd_full = stats.kendalltau(
            gsd_full, Q_perturb_full, nan_policy="omit", method="auto"
        )

        perturbed_ktau_Q_gvd_first_list.append(tau_gvd_first)
        perturbed_ktau_Q_gvd_second_list.append(tau_gvd_second)
        perturbed_ktau_Q_gvd_full_list.append(tau_gvd_full)

        perturbed_ktau_Q_gsd_first_list.append(tau_gsd_first)
        perturbed_ktau_Q_gsd_second_list.append(tau_gsd_second)
        perturbed_ktau_Q_gsd_full_list.append(tau_gsd_full)

        perturbed_pval_Q_gvd_first_list.append(pval_gvd_first)
        perturbed_pval_Q_gvd_second_list.append(pval_gvd_second)
        perturbed_pval_Q_gvd_full_list.append(pval_gvd_full)

        perturbed_pval_Q_gsd_first_list.append(pval_gsd_first)
        perturbed_pval_Q_gsd_second_list.append(pval_gsd_second)
        perturbed_pval_Q_gsd_full_list.append(pval_gsd_full)

    print("Kendall Tau First Half")
    print(tau_gvd_first, tau_gvd_first)
    print(tau_gsd_first, tau_gsd_first)

    print("Kendall Tau Second Half")
    print(tau_gvd_second, tau_gvd_second)
    print(tau_gsd_second, tau_gsd_second)

    print("Kendall Tau Full")
    print(tau_gvd_full, tau_gvd_full)
    print(tau_gsd_full, tau_gsd_full)

    def compute_statistics(data):
        median_val = np.nanmedian(data)
        p16 = np.nanpercentile(data, 16)
        p84 = np.nanpercentile(data, 84)
        error_val = p84 - p16
        return median_val, p16, p84, error_val

    perturbed_gvd_first_median, _, _, perturbed_gvd_first_error = compute_statistics(perturbed_ktau_Q_gvd_first_list)
    perturbed_gvd_second_median, _, _, perturbed_gvd_second_error = compute_statistics(perturbed_ktau_Q_gvd_second_list)
    perturbed_gvd_full_median, _, _, perturbed_gvd_full_error = compute_statistics(perturbed_ktau_Q_gvd_full_list)

    perturbed_gsd_first_median, _, _, perturbed_gsd_first_error = compute_statistics(perturbed_ktau_Q_gsd_first_list)
    perturbed_gsd_second_median, _, _, perturbed_gsd_second_error = compute_statistics(perturbed_ktau_Q_gsd_second_list)
    perturbed_gsd_full_median, _, _, perturbed_gsd_full_error = compute_statistics(perturbed_ktau_Q_gsd_full_list)

    perturbed_pval_gvd_first_median, _, _, _ = compute_statistics(perturbed_pval_Q_gvd_first_list)
    perturbed_pval_gvd_second_median, _, _, _ = compute_statistics(perturbed_pval_Q_gvd_second_list)
    perturbed_pval_gvd_full_median, _, _, _ = compute_statistics(perturbed_pval_Q_gvd_full_list)

    perturbed_pval_gsd_first_median, _, _, _ = compute_statistics(perturbed_pval_Q_gsd_first_list)
    perturbed_pval_gsd_second_median, _, _, _ = compute_statistics(perturbed_pval_Q_gsd_second_list)
    perturbed_pval_gsd_full_median, _, _, _ = compute_statistics(perturbed_pval_Q_gsd_full_list)

    print("Perturbed KTAU GVD - First Half Median:", perturbed_gvd_first_median, "P-Value:", perturbed_pval_gvd_first_median)
    print("Perturbed KTAU GVD - Second Half Median:", perturbed_gvd_second_median, "P-Value:", perturbed_pval_gvd_second_median)
    print("Perturbed KTAU GVD - Full Array Median:", perturbed_gvd_full_median, "P-Value:", perturbed_pval_gvd_full_median)

    print("Perturbed KTAU GSD - First Half Median:", perturbed_gsd_first_median, "P-Value:", perturbed_pval_gsd_first_median)
    print("Perturbed KTAU GSD - Second Half Median:", perturbed_gsd_second_median, "P-Value:", perturbed_pval_gsd_second_median)
    print("Perturbed KTAU GSD - Full Array Median:", perturbed_gsd_full_median, "P-Value:", perturbed_pval_gsd_full_median)

    print("Perturbed KTAU GVD Error - First Half:", perturbed_gvd_first_error)
    print("Perturbed KTAU GVD Error - Second Half:", perturbed_gvd_second_error)
    print("Perturbed KTAU GVD Error - Full Array:", perturbed_gvd_full_error)

    print("Perturbed KTAU GSD Error - First Half:", perturbed_gsd_first_error)
    print("Perturbed KTAU GSD Error - Second Half:", perturbed_gsd_second_error)
    print("Perturbed KTAU GSD Error - Full Array:", perturbed_gsd_full_error)

    return (
        perturbed_gvd_first_median, perturbed_gvd_second_median, perturbed_gvd_full_median,
        perturbed_gsd_first_median, perturbed_gsd_second_median, perturbed_gsd_full_median,
        perturbed_gvd_first_error, perturbed_gvd_second_error, perturbed_gvd_full_error,
        perturbed_gsd_first_error, perturbed_gsd_second_error, perturbed_gsd_full_error,
        perturbed_pval_gvd_first_median, perturbed_pval_gvd_second_median, perturbed_pval_gvd_full_median,
        perturbed_pval_gsd_first_median, perturbed_pval_gsd_second_median, perturbed_pval_gsd_full_median
    )


# ======================================================================
# Pearson bootstrap + 3-panel running median plots
# ======================================================================

def bootstrap_pearsonr(x, y, n_bootstrap=1000):
    r_vals = []
    p_vals = []

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    n = len(x)
    if n < 2:
        return np.nan, np.nan, np.nan, np.nan

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        r, p = pearsonr(x[idx], y[idx])
        r_vals.append(r)
        p_vals.append(p)

    return np.mean(r_vals), np.std(r_vals), np.mean(p_vals), np.std(p_vals)


def plot_q_vs_parameters_side_by_side(flat_q, flat_gsd, flat_gvd, flat_kappa, window_size=55):
    import numpy as np
    import matplotlib.pyplot as plt

    def running_median(x, y, w):
        mask = np.isfinite(x) & np.isfinite(y)
        x = np.asarray(x)[mask]
        y = np.asarray(y)[mask]
        if x.size == 0:
            return np.array([]), np.array([])
        sorted_idx = np.argsort(x)
        x_s = x[sorted_idx]
        y_s = y[sorted_idx]
        half_w = max(w // 2, 1)
        n = x_s.size
        med_x = np.empty(n)
        med_y = np.empty(n)
        for i in range(n):
            start = max(i - half_w, 0)
            end = min(i + half_w + 1, n)
            med_x[i] = np.nanmedian(x_s[start:end])
            med_y[i] = np.nanmedian(y_s[start:end])
        return med_x, med_y

    colors = ["blue", "red", "green"]
    x1, med_q1 = running_median(flat_gvd, flat_q, window_size)
    x2, med_q2 = running_median(flat_gsd, flat_q, window_size)
    x3, med_q3 = running_median(flat_kappa, flat_q, window_size)

    r1, r1_std, p1, p1_std = bootstrap_pearsonr(flat_gvd, flat_q)
    r2, r2_std, p2, p2_std = bootstrap_pearsonr(flat_gsd, flat_q)
    r3, r3_std, p3, p3_std = bootstrap_pearsonr(flat_kappa, flat_q)

    print(f"r1: {r1:.3f} +/- {r1_std:.3f}, p1: {p1:.3e} +/- {p1_std:.3e}")
    print(f"r2: {r2:.3f} +/- {r2_std:.3f}, p2: {p2:.3e} +/- {p2_std:.3e}")
    print(f"r3: {r3:.3f} +/- {r3_std:.3f}, p3: {p3:.3e} +/- {p3_std:.3e}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))

    # Adaptive y-limits per panel, based on the actual Q_T spread, so this
    # generalises across galaxies instead of assuming NGC0524's 10-35 range.
    q_finite = flat_q[np.isfinite(flat_q)]
    if q_finite.size > 0:
        y_lo, y_hi = np.nanpercentile(q_finite, [1, 99])
    else:
        y_lo, y_hi = 10, 35

    axs[0].scatter(flat_gvd, flat_q, s=1, alpha=0.2, color=colors[0])
    axs[0].plot(x1, med_q1, "-", color=colors[0], label=fr"$r$ = {r1:.2f} \pm {r1_std:.2f}")
    axs[0].set_xlabel(r"$\sigma_{EW}$ ($\rm km\,s^{-1}$)")
    axs[0].set_ylabel(r"$Q_{\rm g}$")
    axs[0].set_ylim(y_lo, y_hi)
    axs[0].grid(True)
    axs[0].legend(loc="best", fontsize=12)

    axs[1].scatter(flat_gsd, flat_q, s=1, alpha=0.2, color=colors[1])
    axs[1].plot(x2, med_q2, "-", color=colors[1], label=fr"$r$ = {r2:.2f} \pm {r2_std:.2f}")
    axs[1].set_xlabel(r"$\Sigma_g$ ($\rm M_{\odot}\,pc^{-2}$)")  # FIX: units
    axs[1].set_ylabel(r"$Q_{\rm g}$")
    axs[1].set_ylim(y_lo, y_hi)
    axs[1].grid(True)
    axs[1].legend(loc="best", fontsize=12)

    axs[2].scatter(flat_kappa, flat_q, s=1, alpha=0.2, color=colors[2])
    axs[2].plot(x3, med_q3, "-", color=colors[2], label=fr"$r$ = {r3:.2f} \pm {r3_std:.2f}")
    axs[2].set_xlabel(r"$\kappa$ ($\rm km\,s^{-1}\,pc^{-1}$)")
    axs[2].set_ylabel(r"$Q_{\rm g}$")
    axs[2].set_ylim(y_lo, y_hi)
    axs[2].grid(True)
    axs[2].legend(loc="best", fontsize=12)

    plt.tight_layout()
    plt.savefig("q_vs_parameters.png", dpi=300, bbox_inches="tight")
    plt.show()


# ======================================================================
# Cross-galaxy summary plots (Figures 8 and 9) and the SFE check
# ======================================================================
# The code that actually produces histogram_comparison_side_by_side.png
# (Figure 8) and three_panel_plot.png (Figure 9) lives in a separate
# cross-galaxy combining script, not in this per-galaxy file, so these
# could not be applied as patches to existing code. These are corrected,
# drop-in replacement functions implementing every formatting fix MB
# requested for those two figures, plus the SFE vs Q_T check for Section
# 5.1. Call them from wherever the combining script currently builds
# those figures, feeding them the same per-galaxy arrays already
# computed there.
#
# Point 10 -- Figure 8: MB: "The y-axis label should be 'Median', not
# 'Median Value'. Also, the tickmarks should be on the inside of the
# box, there should be minor tickmarks, and there should be tickmarks
# on the right axis. The units of the x-axis labels should not be in
# math mode, should have proper spacing, and it should be 'pc$^{-2}$'
# not 'pc$^{-1}$'. The variable names should be those used in the text,
# so 'med(sigma_g)' rather than 'sigma' and 'med(Sigma_g)' rather than
# 'Sigma'."
#
# Point 11 -- Figure 9: MB: "Move the legend/box of the right panel to
# the top-left as well, if necessary by adjusting slightly the x and y
# ranges plotted. Also, the boxes should not touch the tickmarks. Move
# them all slightly."
# ======================================================================

def plot_histogram_comparison(
    med_sigma_g_phangs, med_Sigma_g_phangs,
    med_sigma_g_etgs, med_Sigma_g_etgs,
    out_prefix="histogram_comparison_side_by_side",
):
    """
    Bar comparison of median molecular gas velocity dispersion and median
    molecular gas mass surface density between the PHANGS late-type sample
    and the WISDOM ETG sample (Figure 8).

    Parameters
    ----------
    med_sigma_g_phangs, med_Sigma_g_phangs : array-like
        Per-galaxy median sigma_g [km/s] and median Sigma_g [Msun/pc^2]
        for the 80 PHANGS late-type galaxies.
    med_sigma_g_etgs, med_Sigma_g_etgs : array-like
        Same, for the 7 WISDOM ETGs.
    """
    late_sigma = np.nanmedian(med_sigma_g_phangs)
    early_sigma = np.nanmedian(med_sigma_g_etgs)
    late_Sigma = np.nanmedian(med_Sigma_g_phangs)
    early_Sigma = np.nanmedian(med_Sigma_g_etgs)

    fig, ax = plt.subplots(figsize=(6, 5))

    x = np.array([0, 1])
    width = 0.35

    ax.bar(x - width / 2, [late_sigma, late_Sigma], width,
           color="tab:blue", label="Late-type")
    ax.bar(x + width / 2, [early_sigma, early_Sigma], width,
           color="tab:red", label="Early-type")

    # MB: y-axis label should be "Median", not "Median Value".
    ax.set_ylabel("Median", fontsize=13)

    # MB: units not in math mode, proper spacing, "pc$^{-2}$" not
    # "pc$^{-1}$", and the variable names used in the text.
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            r"med($\sigma_\mathrm{g}$) (km s$^{-1}$)",
            r"med($\Sigma_\mathrm{g}$) ($\mathrm{M_\odot\ pc^{-2}}$)",
        ],
        fontsize=11,
    )

    # MB: tickmarks inside the box, minor tickmarks present, and
    # tickmarks on the right axis too.
    _apply_four_side_ticks(ax)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax.legend(loc="upper right", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.svg", bbox_inches="tight")
    plt.show()
    return fig, ax


def plot_three_panel_medians(
    med_Qt, med_Qt_err,
    med_sigma_EW, med_Sigma_g, med_kappa,
    out_prefix="three_panel_plot",
):
    """
    Median Q_T as a function of median sigma_EW (left), median Sigma_g
    (centre), and median kappa (right), one point per sample galaxy, with
    linear regression fits and Pearson r in each panel (Figure 9).

    All of med_sigma_EW / med_Sigma_g / med_kappa / med_Qt / med_Qt_err
    are 1D arrays of length = number of galaxies.
    """
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        (med_sigma_EW, r"Median $\sigma_\mathrm{EW}$ (km s$^{-1}$)"),
        (med_Sigma_g, r"Median $\Sigma_\mathrm{g}$ (M$_\odot$ pc$^{-2}$)"),  # FIX: units
        (med_kappa, r"Median $\kappa$ (km s$^{-1}$ pc$^{-1}$)"),
    ]

    for ax, (xvals, xlabel) in zip(axs, panels):
        xvals = np.asarray(xvals, dtype=float)
        r, r_std, p_mean, p_std = bootstrap_pearsonr(xvals, np.asarray(med_Qt, dtype=float))

        good = np.isfinite(xvals) & np.isfinite(med_Qt)
        slope, intercept = np.polyfit(xvals[good], np.asarray(med_Qt)[good], 1)
        x_fit = np.linspace(np.nanmin(xvals), np.nanmax(xvals), 100)
        y_fit = slope * x_fit + intercept

        ax.errorbar(
            xvals, med_Qt, yerr=med_Qt_err, fmt="o", color="tab:blue",
            label="Galaxies", capsize=3,
        )
        ax.plot(
            x_fit, y_fit, color="red",
            label=(
                f"y={slope:.2f}x+{intercept:.2f}\n"
                fr"$r$ = {r:.2f} $\pm$ {r_std:.2f}"
            ),
        )
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(r"Median $Q_\mathrm{g}$", fontsize=12)

        # MB: legend/box of every panel (right panel especially) should
        # sit top-left and not touch the tickmarks -- pad the data range
        # a little and anchor the legend inside that padding rather than
        # flush against the axes.
        x_span = np.nanmax(xvals) - np.nanmin(xvals)
        y_span = np.nanmax(med_Qt) - np.nanmin(med_Qt)
        ax.set_xlim(np.nanmin(xvals) - 0.05 * x_span, np.nanmax(xvals) + 0.08 * x_span)
        ax.set_ylim(np.nanmin(med_Qt) - 0.08 * y_span, np.nanmax(med_Qt) + 0.15 * y_span)
        ax.legend(
            loc="upper left", fontsize=10,
            bbox_to_anchor=(0.02, 0.97), borderaxespad=0.5,
        )

        _apply_four_side_ticks(ax)

    fig.tight_layout()
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.svg", bbox_inches="tight")
    plt.show()
    return fig, axs


# ----------------------------------------------------------------------
# Point 12 -- SFE vs Q_T check (MB, Section 5.1)
# ----------------------------------------------------------------------

# Real values already in the manuscript: log10(SFR) from Table 1, and
# median Q_T from Table 3. M_H2 is NOT available anywhere in the paper --
# it must be computed per galaxy with compute_total_molecular_gas_mass()
# above (one call per galaxy, using that galaxy's own Sigma_g map and
# Table 1 spaxel size), then filled in below.
GALAXY_TABLE = {
    # name        : (log10_SFR_Msun_per_yr, median_Q_T)
    "NGC0383": (0.001, 2.7),
    "NGC0524": (-0.56, 17.0),
    "NGC1574": (-0.1, 5.7),
    "NGC3607": (-0.54, 14.4),
    "NGC4429": (-0.84, 4.8),
    "NGC4435": (-0.84, 96.8),
    "NGC4697": (-1.08, 4.5),
}

# Fill in with compute_total_molecular_gas_mass(...) output for each
# galaxy, in Msun. Left as None until run -- sfe_vs_qt_check() will
# refuse to run on a partial sample rather than silently dropping any
# galaxy still set to None.
GALAXY_M_H2_MSUN = {
    "NGC0383": None,
    "NGC0524": None,
    "NGC1574": None,
    "NGC3607": None,
    "NGC4429": None,
    "NGC4435": None,
    "NGC4697": None,
}


def sfe_vs_qt_check(galaxy_table=None, m_h2_table=None):
    """
    MB: "What about using the SFEs instead (i.e. normalising the SFRs by
    the total cold molecular gas masses)? Is there a statistically
    significant correlation then? Check and add a comment."

    Computes SFE_i = SFR_i / M_H2,i for each galaxy and reports the
    Pearson correlation (with bootstrap uncertainty) and Kendall-tau
    between log10(SFE) and median Q_T, matching the style already used
    for the SFR-vs-Q_T non-detection reported in the text.

    Parameters
    ----------
    galaxy_table : dict or None
        Defaults to GALAXY_TABLE above (log10 SFR and median Q_T from
        Table 1 and Table 3 of the manuscript).
    m_h2_table : dict or None
        Defaults to GALAXY_M_H2_MSUN above. Must be filled in with
        compute_total_molecular_gas_mass() output for every galaxy before
        this function can run -- it raises rather than silently
        proceeding with a partial sample, since a correlation check on
        4 of 7 galaxies is not the same claim as one on all 7.
    """
    galaxy_table = galaxy_table or GALAXY_TABLE
    m_h2_table = m_h2_table or GALAXY_M_H2_MSUN

    missing = [name for name in galaxy_table if m_h2_table.get(name) is None]
    if missing:
        raise ValueError(
            "M_H2 has not been computed for: " + ", ".join(missing) + ". "
            "Run compute_total_molecular_gas_mass() on each galaxy's "
            "Sigma_g map and fill in GALAXY_M_H2_MSUN before calling "
            "sfe_vs_qt_check()."
        )

    names = list(galaxy_table.keys())
    log_sfr = np.array([galaxy_table[n][0] for n in names])
    med_qt = np.array([galaxy_table[n][1] for n in names])
    m_h2 = np.array([m_h2_table[n] for n in names])

    sfr = 10 ** log_sfr
    sfe = sfr / m_h2               # yr^-1
    log_sfe = np.log10(sfe)

    r, r_std, p_mean, p_std = bootstrap_pearsonr(log_sfe, med_qt)
    tau, p_kendall = stats.kendalltau(log_sfe, med_qt)

    print("SFE vs median Q_g (7 galaxies):")
    for n, s, q in zip(names, log_sfe, med_qt):
        print(f"  {n}: log10(SFE) = {s:.3f}, median Q_T = {q:.1f}")
    print(f"  Pearson r = {r:.3f} +/- {r_std:.3f}, p = {p_mean:.3g} +/- {p_std:.3g}")
    print(f"  Kendall tau = {tau:.3f}, p = {p_kendall:.3g}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(log_sfe, med_qt, color="tab:purple")
    for n, s, q in zip(names, log_sfe, med_qt):
        ax.annotate(n, (s, q), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(r"$\log_{10}(\mathrm{SFE}\ /\ \mathrm{yr^{-1}})$", fontsize=12)
    ax.set_ylabel(r"Median $Q_\mathrm{g}$", fontsize=12)
    _apply_four_side_ticks(ax)
    fig.tight_layout()
    fig.savefig("sfe_vs_qt.png", dpi=300, bbox_inches="tight")
    plt.show()

    return r, r_std, tau, p_kendall