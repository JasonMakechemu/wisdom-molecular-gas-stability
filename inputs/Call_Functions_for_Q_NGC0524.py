#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  4 14:54:41 2023
@author: husmak
"""

# ======================================================================
# Imports
# ======================================================================


# ----------------------------------------------------------------------
# New Chapter 2 optical-context mode (does not run Toomre analysis).
# Run: WISDOM_OPTICAL_ONLY=1 python Call_Functions_for_Q_NGC0524.py
# ----------------------------------------------------------------------
import os as _wisdom_os
if _wisdom_os.environ.get("WISDOM_PNG_ONLY", "0") == "1":
    from optical_png_reference import make_reference_from_png as _wisdom_png_ref
    from pathlib import Path as _wisdom_Path
    _wisdom_png_ref("NGC0524",
                    _wisdom_os.environ.get("WISDOM_OPTICAL_PNG_DIR",str(_wisdom_Path.home()/"Downloads")),
                    _wisdom_os.environ.get("WISDOM_OPTICAL_OUTPUT","optical_context"))
    raise SystemExit(0)

if _wisdom_os.environ.get("WISDOM_OPTICAL_ONLY", "0") == "1":
    from make_wisdom_optical_figures import run_one as _wisdom_run_one
    _wisdom_run_one("NGC0524")
    raise SystemExit(0)

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u

from radio_beam import Beam

from uncertainties import unumpy
from uncertainties import ufloat
from uncertainties.umath import *
from uncertainties import umath
import uncertainties

from jampy.jam_axi_proj import jam_axi_proj

import sys
if 'Functions_For_Q_NGC0524' in sys.modules:
    del sys.modules['Functions_For_Q_NGC0524']

import Functions_For_Q_NGC0524
from Functions_For_Q_NGC0524 import *

#%%=====================================
# Import your analysis functions
# ======================================================================

from Functions_For_Q_NGC0524 import (
    open_fits_file, generate_cubes, galaxy_coordinates,
    moment_0_image, moment_1_image, moment_2_image, linewidth_image,
    error_for_moment_0, error_for_moment_1, error_for_moment_2,
    arcsec_to_rad,
    meshgrid_galactocentric_radius, values_for_galactocentric_radius, get_gcradius,
    mge_vcirc_example,
    get_kappa_values, plot_kappa,
    plot_kappa_logR,
    log_variance_decomposition,
    plot_Q,
    plot_stellar_surface_density,
    values_needed_for_vrms_plot, plot_for_vrms,
    get_vrms_values, plot_vrms,
    plot_Q_star,
    plot_Q_total, Q_total_error_map,
    generate_q_and_r_arrays, q_as_func_of_r,
    variance_from_median,
    components_of_both_Qs,
    plotderivedproducts,
    perturbedktau,
    plot_q_vs_parameters_side_by_side,
    correlationplots,
    qt_vs_shear_check,                     # <-- new, point 8
    compute_total_molecular_gas_mass,      # <-- new, point 12
    GALAXY_M_H2_MSUN,                      # <-- new, point 12
)


# ======================================================================
# Key variables / inputs
# ======================================================================

filename = "ngc0524_12m+7m_co21_2p5kms.fits"

mom_0_filename = "ngc0524_12m+7m_co21_2p5kms_strict_mom0.fits"
mom_1_filename = "ngc0524_12m+7m_co21_2p5kms_strict_mom1.fits"
mom_2_filename = "ngc0524_12m+7m_co21_2p5kms_strict_mom2.fits"
ew_filename = "ngc0524_12m+7m_co21_2p5kms_strict_ew.fits"

center_ra = "01h24m47.74s"
center_dec = "+9d32m20.12s"
size_of_cutout = (181, 181)

distance_to_galaxy = 23.3

# ----------------------------------------------------------------------
# Chapter 2 examiner comments 2.9 / 2.17: paired optical context images.
# Existing CO pixel crop / galaxy centre / distance are reused verbatim.
# Run with WISDOM_MAKE_OPTICAL=1 to add figures to the normal Q pipeline.
# The stand-alone WISDOM_OPTICAL_ONLY=1 mode above is usually faster.
# This block NEVER changes the Q maps, masks or scientific fit parameters.
# ----------------------------------------------------------------------
if _wisdom_os.environ.get("WISDOM_MAKE_OPTICAL", "0") == "1":
    from optical_context import run_from_analysis_script as _make_optical_context
    _wisdom_optical_output = _make_optical_context(
        galaxy="NGC0524",
        mom_0_filename=mom_0_filename,
        filename=filename,
        center_ra=center_ra,
        center_dec=center_dec,
        size_of_cutout=size_of_cutout,
        distance_to_galaxy=distance_to_galaxy,
    )
# ----------------------------------------------------------------------
inclination_of_galaxy = 23.7
arcsec_to_radian = (1 / 3600) * (np.pi / 180)
cos_inclination = np.cos(np.radians(inclination_of_galaxy))

position_angle = np.radians(39.6)
gravitational_constant = 0.004301
galaxy_black_hole_mass = 4.0e8
radius_range = np.geomspace(0.64, 8, 100)  # FIX: arcsec; spans R_SoI-R_disc (was np.geomspace(0.65, 8, 100))

pi = np.pi  # FIX: was 3.1415
CO_conversion_factor = (4.35 / 0.7)
black_hole_soi = 73

co_disk_radius = 94.6

# NOTE: Table 3 of the manuscript lists R_disc = 903.6 pc for NGC 0524 --
# roughly 10x co_disk_radius above, and consistent with
# radius_range.max() * actual_size once actual_size is computed below.
# co_disk_radius (94.6) is left untouched here since it's already wired
# into plot_for_vrms / q_as_func_of_r / components_of_both_Qs and changing
# it would change those functions' behaviour; but it should NOT be reused
# for the new co_disk_radius= argument of plot_kappa_logR below, since
# that argument is specifically checked against R_disc from Table 3.
# Confirm which of these two numbers co_disk_radius is actually supposed
# to represent before trusting either downstream result.
r_disc_ngc0524 = 903.6  # Table 3 value, used only for the plot_kappa_logR check


# ======================================================================
# M/L + MGE parameters
# ======================================================================

mass_to_light_ratio = 5.7
surf, sigma, qobs = np.loadtxt("values_0524.txt").T

mass_to_light_ratio_error = 0.285
galaxy_inclination_error = 1.3
black_hole_mass_error = 0.4e8

surface_luminosity = list(np.loadtxt('values_0524.txt')[:, 0])  # FIX: same MGE as mge_vcirc
dispersion = list(np.loadtxt('values_0524.txt')[:, 1])  # FIX: same MGE as mge_vcirc
axial_ratio = list(np.loadtxt('values_0524.txt')[:, 2])  # FIX: same MGE as mge_vcirc


# ======================================================================
# Pipeline
# ======================================================================

# --- Open FITS + build moments ---
hdu, data, header = open_fits_file(filename)
cube, moment_0, moment_1, moment_2 = generate_cubes(filename)
position, x_cen, y_cen = galaxy_coordinates(moment_0, center_ra, center_dec)

# --- Moment products from strict mask files ---
moment_0_data = moment_0_image(position, size_of_cutout, moment_0, cos_inclination)
moment_1_data, mean_velocity = moment_1_image(position, size_of_cutout, cube)
moment_2_data = moment_2_image(position, size_of_cutout, cube)
sigma_map_data = linewidth_image(position, size_of_cutout, cube)

# --- Errors ---
error = error_for_moment_0()
total_error = error_for_moment_1()
moment_2_plot = error_for_moment_2()

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot()
im1 = plt.imshow(error, cmap="inferno", vmin=0, vmax=12, origin="lower")
cbar = plt.colorbar(im1, fraction=0.046, pad=0.15)

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot()
im1 = plt.imshow(total_error, cmap="inferno", vmin=0, vmax=3, origin="lower")
cbar = plt.colorbar(im1, fraction=0.046, pad=0.15)

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot()
im1 = plt.imshow(moment_2_plot, cmap="inferno", vmin=0, vmax=10, origin="lower")
cbar = plt.colorbar(im1, fraction=0.046, pad=0.15)


# --- Arcsec to pc ---
actual_size = arcsec_to_rad(distance_to_galaxy, arcsec_to_radian, inclination_of_galaxy, cos_inclination)
black_hole_soi_arcsec = 73 / (actual_size / 0.146)

# --- Beam / projected resolution ---
my_header = fits.getheader(filename)

if "BPA" in my_header and float(my_header["BPA"]) == 0.0:
    del my_header["BPA"]

my_beam = Beam.from_fits_header(my_header)

BMAJ_projected = my_beam.beam_projected_area((distance_to_galaxy * 10**3) * u.kpc).to(u.pc**2)
BMAJ_projected = np.sqrt(BMAJ_projected) / 2
BMAJ_projected = BMAJ_projected.value

bin_size = int(BMAJ_projected * 2)

wcs = WCS(my_header)
pixel_scale_x = abs(wcs.wcs.cdelt[0]) * 3600
pixel_scale_y = abs(wcs.wcs.cdelt[1]) * 3600

# --- Galactocentric radius maps ---
xi, yi = meshgrid_galactocentric_radius(cube, x_cen, y_cen, moment_2)
cos_a, sin_a, x_proj, y_proj = values_for_galactocentric_radius(xi, yi, position_angle, inclination_of_galaxy, cos_inclination)

(
    x_squared, y_squared, galactocentric_radius, gal_cutout, gcr_mask, selected_pixels,
    gal_cutout_selected_pixels, bin_width, max_radius, num_bins, bin_edges
) = get_gcradius(x_proj, y_proj, moment_2, position, size_of_cutout, BMAJ_projected, actual_size)


#%%
# --- Vcirc, beta, gradients, kappa ---
plt.clf()
vcirc, gradient_of_logs, y, errors_for_y, x = mge_vcirc_example(
    arcsec_to_radian, inclination_of_galaxy, distance_to_galaxy,
    actual_size, gravitational_constant, galaxy_black_hole_mass,
    radius_range, mass_to_light_ratio, mass_to_light_ratio_error,
    galaxy_inclination_error, black_hole_mass_error, black_hole_soi
)
plt.pause(1)

# plot_kappa_logR now returns 6 values (an extra range_matches_co_disk
# flag from the point-7 fix) and takes co_disk_radius as an optional
# kwarg to check/enforce that the plotted range actually spans "the
# range of radii probed by the CO observations", per MB's comment.
# Passing r_disc_ngc0524 (Table 3's value, not the co_disk_radius=94.6
# used elsewhere in this script -- see the NOTE above) so the check is
# against the right number.
(
    rad_kappa, kappa_nominal, kappa_median_logR, kappa_p16_logR,
    kappa_p84_logR, kappa_range_matches_co_disk
) = plot_kappa_logR(
    radius_range=radius_range,
    vcirc=vcirc,
    gradient_of_logs=gradient_of_logs,
    actual_size=actual_size,
    inclination_of_galaxy=inclination_of_galaxy,
    distance_to_galaxy=distance_to_galaxy,
    mass_to_light_ratio=mass_to_light_ratio,
    mass_to_light_ratio_error=mass_to_light_ratio_error,
    galaxy_inclination_error=galaxy_inclination_error,
    black_hole_mass_error=black_hole_mass_error,
    black_hole_soi=black_hole_soi,
    n_mc=1000,
    out_prefix="MGE_kappa_NGC0524",
    co_disk_radius=r_disc_ngc0524,
)
print("Fig. 7 range-of-radii claim holds for NGC0524:", kappa_range_matches_co_disk)
#%%


(
    kappa_2d, surface_density, small_sigma, big_sigma, kappa, kappa_2d_error,
    max_kappa_error, min_kappa_error, kappa_2d_with_error, ml_ratio_with_error,
    unique_radii, sorted_radii
) = get_kappa_values(
    pi, CO_conversion_factor, radius_range, vcirc, gradient_of_logs,
    actual_size, galactocentric_radius, moment_0_data, sigma_map_data,
    gravitational_constant, inclination_of_galaxy, mass_to_light_ratio,
    distance_to_galaxy, y, errors_for_y, x, error, moment_2_plot,
    mass_to_light_ratio_error, galaxy_inclination_error, black_hole_mass_error
)

plot_kappa(kappa_2d, moment_2, position, size_of_cutout)

# --- Q_gas ---
Q, Q_gas_to_plot, small_sigma_and_error, big_sigma_and_error = plot_Q(
    sigma_map_data, kappa_2d, pi, gravitational_constant, big_sigma,
    moment_2_data, position, size_of_cutout,
    kappa_2d_error, kappa_2d_with_error, moment_2_plot, error,
    surface_density
)
#%%
# --- Stellar surface density ---
stellar_density_values, stellar_density_values_and_error, stellar_density_error_values = plot_stellar_surface_density(
    surface_luminosity, moment_2, position, size_of_cutout,
    dispersion, axial_ratio, x_squared, y_squared,
    ml_ratio_with_error, actual_size
)
#%%
# --- Vrms ---
surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, xbin, ybin, mbh_vrms = values_needed_for_vrms_plot(
    surface_luminosity, dispersion, axial_ratio, galaxy_black_hole_mass,
    mass_to_light_ratio, radius_range, actual_size
)

vrms, vrms_with_error = plot_for_vrms(
    surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot,
    mbh_vrms, xbin, ybin, inclination_of_galaxy, distance_to_galaxy,
    mass_to_light_ratio, actual_size, mass_to_light_ratio_error,
    black_hole_mass_error, co_disk_radius
)

# --- Vrms map ---
vrms_2d, vrms_2d_with_error = get_vrms_values(unique_radii, sorted_radii, xbin, vrms, galactocentric_radius, vrms_with_error)
plot_vrms(vrms_2d, moment_2, position, size_of_cutout, vrms_2d_with_error)

# --- Q_star ---
Q_star, Q_star_to_plot, flat_Q_star = plot_Q_star(
    vrms_2d, kappa_2d, pi, gravitational_constant,
    stellar_density_values, moment_2, position, size_of_cutout,
    vrms_2d_with_error, kappa_2d_with_error, stellar_density_values_and_error
)
#%%
# --- Q_total + error ---
Q_total, Q_total_to_plot, Q_total_cutout, selected_pixels_Q_total = plot_Q_total(
    Q, Q_star, moment_2, position, size_of_cutout, gal_cutout_selected_pixels
)

Q_total_error_to_plot, Q_error_cutout, selected_pixels_Q_total_error = Q_total_error_map(
    moment_2, position, size_of_cutout, Q_total, gal_cutout_selected_pixels
)

# --- Q vs R arrays ---
qrfig, flat_q, flat_q_gas, flat_q_star, flat_gc, ind, flat_q_error, axs, masked_flat_q, masked_flat_gc, masked_flat_q_error = generate_q_and_r_arrays(
    Q, Q_total, galactocentric_radius, Q_total_cutout, Q_error_cutout,
    gal_cutout, selected_pixels_Q_total, selected_pixels_Q_total_error,
    gal_cutout_selected_pixels, Q_gas_to_plot, Q_star_to_plot
)

variance = variance_from_median(masked_flat_q)

#%%
data_window, medians, lowpercentile, highpercentile, mean_bin_data, median_bin_data, binned_x = q_as_func_of_r(
    flat_gc, flat_q, qrfig, flat_q_error,
    Q_total_error_to_plot, axs, actual_size,
    Q_total_cutout, Q_error_cutout, black_hole_soi,
    co_disk_radius, inclination_of_galaxy,
    masked_flat_gc, masked_flat_q, masked_flat_q_error,
    selected_pixels_Q_total_error, selected_pixels_Q_total,
    bin_width, max_radius, num_bins, bin_edges, moment_2,
    bin_size, selected_pixels
)
#%%
(
    two_dplot_gaseous_velocity_dispersion, two_dplot_gaseous_surface_density,
    two_dplot_stellar_velocity_dispersion, two_dplot_stellar_surface_density,
    two_dplot_epicyclic_frequency, flat_gvd, flat_gsd, flat_svd, flat_ssd,
    flat_ef, flat_gcr, ktau_Q_gvd, ktau_Q_svd, ktau_Q_gsd,
    flat_gvd_selected_pixels, flat_gsd_selected_pixels, flat_kappa,
    ktau_Q_kappa, masked_ktau_Q_kappa, flat_ef_selected_pixels
) = components_of_both_Qs(
    small_sigma_and_error, big_sigma_and_error, vrms_2d_with_error,
    stellar_density_values_and_error, kappa_2d_with_error,
    galactocentric_radius, gal_cutout, actual_size, moment_2,
    position, size_of_cutout, medians, flat_gc, flat_q, lowpercentile,
    highpercentile, inclination_of_galaxy, black_hole_soi, co_disk_radius,
    gcr_mask, masked_flat_q, gal_cutout_selected_pixels,
    bin_size, kappa_2d
)

log_var_result = log_variance_decomposition(
    flat_gvd, flat_gsd, flat_ef,
    out_prefix="MGE_kappa_NGC0524"
)

#%%

correlationplots(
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
    masked_flat_gc,  # FIX: radius of the masked spaxels (was flat_gc, one element longer)
    flat_gvd,
    flat_gsd,
    flat_svd,
    flat_ssd,
    flat_ef,
    flat_kappa,
    flat_gvd_selected_pixels,
    flat_gsd_selected_pixels,
    flat_ef_selected_pixels,
)

#%%

plotderivedproducts(position, size_of_cutout, cube, sigma_map_data, moment_1_data, moment_0_data, moment_0, mean_velocity)

#%%

(
    perturbed_gvd_first_median, perturbed_gvd_second_median, perturbed_gvd_full_median,
    perturbed_gsd_first_median, perturbed_gsd_second_median, perturbed_gsd_full_median,
    perturbed_gvd_first_error, perturbed_gvd_second_error, perturbed_gvd_full_error,
    perturbed_gsd_first_error, perturbed_gsd_second_error, perturbed_gsd_full_error,
    perturbed_pval_gvd_first_median, perturbed_pval_gvd_second_median, perturbed_pval_gvd_full_median,
    perturbed_pval_gsd_first_median, perturbed_pval_gsd_second_median, perturbed_pval_gsd_full_median
) = perturbedktau(
    flat_gvd_selected_pixels, flat_gsd_selected_pixels, masked_flat_q,
    masked_flat_q_error, flat_q, flat_q_error
)

#%%

plot_q_vs_parameters_side_by_side(flat_q, flat_gsd, flat_gvd, flat_kappa, window_size=55)

#%%
# --- Point 8: Oort constant / shear check (MB, end of Section 4) ---
A_of_R, tau_A, tau_A_std, p_A = qt_vs_shear_check(
    flat_gc, flat_q,
    radius_pc=radius_range * actual_size,
    vcirc=vcirc,
)
print(f"NGC0524: Q_T vs Oort A -- tau = {tau_A:.3f} +/- {tau_A_std:.3f}, p = {p_A:.3g}")

#%%
# --- Point 12: first ingredient for the SFE check (MB, Section 5.1) ---
# This fills in only NGC0524's entry -- sfe_vs_qt_check() still needs the
# other six galaxies' scripts to do the same before it will run.
pixel_size_pc = pixel_scale_x * actual_size  # should be ~16.5 pc, per Table 1
m_h2_ngc0524 = compute_total_molecular_gas_mass(
    two_dplot_gaseous_surface_density, pixel_size_pc=pixel_size_pc, cos_inclination=cos_inclination
)
GALAXY_M_H2_MSUN["NGC0524"] = m_h2_ngc0524


#%%
# ======================================================================
# FIX (Sep 2026): authoritative clean analysis for NGC0524.
# All statistics on ONE joint, pixel-aligned mask (R_SoI < R <= R_disc, finite
# sigma_EW, Sigma_g, kappa, Q_*), computed from full-frame maps. Use the numbers
# written by this block (toomre_clean_NGC0524.json / _spaxels.npz / _Q_vs_R.png)
# for Tables 2-6 and Fig. 7, not the legacy prints above.
# Run combine_toomre_clean.py once all seven galaxies have been processed.
# ======================================================================
from astropy import units as _u
from uncertainties import unumpy as _unumpy
from toomre_corrections import analyse_galaxy

clean_summary_ngc0524 = analyse_galaxy(
    "NGC0524",
    R_map_pc=galactocentric_radius,
    sigma_ew_map=_unumpy.nominal_values(small_sigma_and_error),
    Sigma_g_faceon_map=surface_density,
    kappa_map=kappa_2d,
    kappa_err_map=kappa_2d_error,
    Qstar_map=Q_star_to_plot,
    mom1_map=moment_1_data,
    pixel_pc=pixel_scale_x * actual_size,
    beam_fwhm_pc=my_beam.major.to(_u.arcsec).value * actual_size,
    cos_inclination=cos_inclination,
    r_prof_pc=radius_range * actual_size,
    vcirc_prof=vcirc,
    mge=dict(surf=surface_luminosity, sigma=dispersion, qobs=axial_ratio,
             inc=inclination_of_galaxy, pc_per_arcsec=actual_size, ml=mass_to_light_ratio),
)


# Robustness check: inner cut at max(R_SoI, one beam FWHM). Written to robust_inner_beam/.
from toomre_corrections import GALAXY_PARAMS as _GP
clean_summary_ngc0524_inner_beam = analyse_galaxy(
    "NGC0524",
    R_map_pc=galactocentric_radius,
    sigma_ew_map=_unumpy.nominal_values(small_sigma_and_error),
    Sigma_g_faceon_map=surface_density,
    kappa_map=kappa_2d,
    kappa_err_map=kappa_2d_error,
    Qstar_map=Q_star_to_plot,
    mom1_map=moment_1_data,
    pixel_pc=pixel_scale_x * actual_size,
    beam_fwhm_pc=my_beam.major.to(_u.arcsec).value * actual_size,
    cos_inclination=cos_inclination,
    r_prof_pc=radius_range * actual_size,
    vcirc_prof=vcirc,
    mge=dict(surf=surface_luminosity, sigma=dispersion, qobs=axial_ratio,
             inc=inclination_of_galaxy, pc_per_arcsec=actual_size, ml=mass_to_light_ratio),
    R_soi=max(_GP["NGC0524"]["R_soi"], my_beam.major.to(_u.arcsec).value * actual_size),
    out_dir="robust_inner_beam",
    make_plot=False,
)


#%%
# ======================================================================
# FINITE-THICKNESS PAPER: save the true hydrostatic rho(R,z) reconstruction
# using the SAME final NGC 0524 maps and dynamical assumptions.
# ======================================================================
from save_true_rho_Rz import save_true_rhoz

_rho_mge_ngc0524 = dict(
    surf=surface_luminosity,
    sigma=dispersion,
    qobs=axial_ratio,
    inc=inclination_of_galaxy,
    pc_per_arcsec=actual_size,
    ml=mass_to_light_ratio,
    mbh=galaxy_black_hole_mass,
)

rho_Rz_file_ngc0524 = save_true_rhoz(
    galaxy="NGC0524",
    R_map_pc=galactocentric_radius,
    sigma_ew_map=_unumpy.nominal_values(small_sigma_and_error),
    Sigma_g_faceon_map=surface_density,
    pixel_pc=pixel_scale_x * actual_size,
    beam_fwhm_pc=my_beam.major.to(_u.arcsec).value * actual_size,
    mge=_rho_mge_ngc0524,
    R_soi=_GP["NGC0524"]["R_soi"],
    R_disc=_GP["NGC0524"]["R_disc"],
    eta=1.0,
    include_gas_self_gravity=True,
)

print("NGC0524 true rho(R,z) file:", rho_Rz_file_ngc0524)
