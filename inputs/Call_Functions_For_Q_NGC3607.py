#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May  1 12:26:08 2024

@author: jason
"""


# ----------------------------------------------------------------------
# New Chapter 2 optical-context mode (does not run Toomre analysis).
# Run: WISDOM_OPTICAL_ONLY=1 python Call_Functions_For_Q_NGC3607.py
# ----------------------------------------------------------------------
import os as _wisdom_os
if _wisdom_os.environ.get("WISDOM_PNG_ONLY", "0") == "1":
    from optical_png_reference import make_reference_from_png as _wisdom_png_ref
    from pathlib import Path as _wisdom_Path
    _wisdom_png_ref("NGC3607",
                    _wisdom_os.environ.get("WISDOM_OPTICAL_PNG_DIR",str(_wisdom_Path.home()/"Downloads")),
                    _wisdom_os.environ.get("WISDOM_OPTICAL_OUTPUT","optical_context"))
    raise SystemExit(0)

if _wisdom_os.environ.get("WISDOM_OPTICAL_ONLY", "0") == "1":
    from make_wisdom_optical_figures import run_one as _wisdom_run_one
    _wisdom_run_one("NGC3607")
    raise SystemExit(0)

import numpy as np
import matplotlib.pyplot as plt
from jampy.jam_axi_proj import jam_axi_proj

from astropy.io import fits
from astropy import units as u
from radio_beam import Beam
from uncertainties import ufloat
from uncertainties.umath import *
from uncertainties import unumpy
from uncertainties import umath

import uncertainties

'''
import necessary function for moment maps
'''
from Functions_for_Q_NGC3607 import open_fits_file, generate_cubes, galaxy_coordinates, moment_0_image, moment_1_image, moment_2_image, linewidth_image, error_for_moment_0, error_for_moment_1, error_for_moment_2


'''
import necessary functions for arcsec to rad conversion
'''

from Functions_for_Q_NGC3607 import arcsec_to_rad


'''
import necessary functions for galactocentric radius
 
'''
from Functions_for_Q_NGC3607 import meshgrid_galactocentric_radius, values_for_galactocentric_radius, get_gcradius


'''
import necessary functions for beta from circular velocity and necessary derivatives.
'''
from Functions_for_Q_NGC3607 import mge_vcirc_example

'''
import necessary functions for kappa map generation
'''

from Functions_for_Q_NGC3607 import get_kappa_values, plot_kappa
from Functions_for_Q_NGC3607 import plot_kappa_logR
from Functions_for_Q_NGC3607 import log_variance_decomposition

'''
import necessary functions for Q_gas map generation
'''

from Functions_for_Q_NGC3607 import plot_Q

'''
import necessary functions for stellar surface density
'''

from Functions_for_Q_NGC3607 import plot_stellar_surface_density

'''
import necessary functions for stellar velocity dispersion
'''

from Functions_for_Q_NGC3607 import values_needed_for_vrms_plot, plot_for_vrms


'''
import necessary functions for stellar velocity dispersion map
'''

from Functions_for_Q_NGC3607 import get_vrms_values, plot_vrms


'''
import necessary functions for Q_star parameter
'''

from Functions_for_Q_NGC3607 import plot_Q_star


'''
import necessary functions for Q_total parameter
'''
from Functions_for_Q_NGC3607 import plot_Q_total

from Functions_for_Q_NGC3607 import Q_total_error_map

'''
import necessary functions for Q_total parameter
'''
from Functions_for_Q_NGC3607 import generate_q_and_r_arrays, q_as_func_of_r

from Functions_for_Q_NGC3607 import variance_from_median


'''
import funtion to plot each Q parameter individually
'''

from Functions_for_Q_NGC3607 import components_of_both_Qs
from Functions_for_Q_NGC3607 import qt_vs_shear_check_NGC3607 as qt_vs_shear_check, compute_total_molecular_gas_mass_NGC3607 as compute_total_molecular_gas_mass
from Functions_For_Q_NGC0524 import GALAXY_M_H2_MSUN


'''
Getting errors for ktau measurements
'''
from Functions_for_Q_NGC3607 import perturbedktau



#Below are all key variables with properties that are mostly unique to each galaxy



'''
https://www.canfar.net/storage/vault/list/AstroDataCitationDOI/CISTI.CANFAR/23.0016/data
where I take data cubes from
'''
filename = 'ngc3607_12m+7m_co21_2p5kms.fits' #filename of galaxy data


#masked fits file
mom_0_filename = 'ngc3607_12m+7m_co21_2p5kms_strict_mom0.fits'
mom_1_filename = 'ngc3607_12m+7m_co21_2p5kms_strict_mom1.fits'
mom_2_filename = 'ngc3607_12m+7m_co21_2p5kms_strict_mom2.fits'
ew_filename = 'ngc3607_12m+7m_co21_2p5kms_strict_ew.fits'


#%%


#2MASS Large Galaxy Atlas
center_ra = '11h16m54.6s' #center ra of galaxy
center_dec = '+18d03m06.5s' #center dec of galaxy

#From "WISDOM_basic_params"
distance_to_galaxy = 22.2 #distance to galaxy in Mpc
position_angle = np.radians(303.4) #position angle of galaxy in radians

'''
THE SUPERMASSIVE BLACK HOLE MASS–SPHEROID STELLAR MASS RELATION FOR SERSIC AND CORE-SERSIC
GALAXIES. Scott et al 2023.
'''
galaxy_black_hole_mass = 1.30e8 #solar masses
stellar_velocity_dispersion = 229000 #m/s optical
si_grav_const = 6.67430 * 10**-11 # N m^(2) kg^(-2)
solar_mass = 1.989 * 10**30 #kg
m_to_pc = 3.086 * 10**16


black_hole_soi = ((si_grav_const*(galaxy_black_hole_mass*solar_mass)) / stellar_velocity_dispersion**2) / m_to_pc
print(black_hole_soi)





#%%

# --- your inputs (units noted above) ---
# If these variables already exist in your session, keep yours and delete the next two lines:
# galaxy_black_hole_mass = 4.3e8        # in solar masses (example)
# stellar_velocity_dispersion = 220000  # m/s (example)

dM = 0.5e8       # uncertainty on galaxy_black_hole_mass (solar masses)
dv = 11000.0     # uncertainty on stellar_velocity_dispersion (m/s)

# --- compute the quantity ---
# r = (G * (M * M_sun)) / v^2 / m_to_pc
K = (si_grav_const * solar_mass) / m_to_pc    # constant factor
M = float(galaxy_black_hole_mass)
v = float(stellar_velocity_dispersion)

black_hole_soi = K * M / (v**2)   # in parsecs

# --- error propagation (first-order/Taylor) ---
# r(M, v) = K * M * v^{-2}
# ∂r/∂M = K * v^{-2}
# ∂r/∂v = -2 * K * M * v^{-3}
dr_dM = K / (v**2)
dr_dv = -2.0 * K * M / (v**3)

black_hole_soi_sigma = ( (dr_dM * dM)**2 + (dr_dv * dv)**2 )**0.5

# --- report ---
print(f"Sphere of influence: {black_hole_soi:.6e} pc")
print(f"Uncertainty (1σ):    ±{black_hole_soi_sigma:.6e} pc")
print(f"Relative error:       {black_hole_soi_sigma/black_hole_soi:.3%}")







#%%











#black_hole_soi = 20 #black hole sphere of influence in pc (in North et al. 2019 it is 82 +- 15 )
co_disk_radius = 91.7 #radius of co disk in pc???


gravitational_constant = 0.004301  # (km/s)^2 pc/Msun [6.674e-11 SI units (CODATA2018)]
pi = np.pi  # FIX: was 3.1415
arcsec_to_radian = (1/3600) * (np.pi / 180) #1 arcsec to rad
size_of_cutout = (530, 530) #size of image cutout (i.e. how much image is zoomed in)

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
        galaxy="NGC3607",
        mom_0_filename=mom_0_filename,
        filename=filename,
        center_ra=center_ra,
        center_dec=center_dec,
        size_of_cutout=size_of_cutout,
        distance_to_galaxy=distance_to_galaxy,
    )
# ----------------------------------------------------------------------


radius_range = np.geomspace(0.095, 19.0, 30)  # FIX: arcsec; spans R_SoI-R_disc (was np.geomspace(0.10, 12.1, 30))




'''
WISDOM Project – XVII. Beam-by-beam properties of the molecular gas in early-type galaxies.
Thomas G. Williams et al. 2023.
'''
CO_conversion_factor = (4.35/0.7)




'''
The Atlas3D project -- XV. Benchmark for early-type galaxies scaling relations from 260 
dynamical models: mass-to-light ratio, dark matter, Fundamental Plane and Mass Plane.
Cappellari 2013a et al

'''
inclination_of_galaxy = 46 #inclination of galaxy in degrees
cos_inclination = np.cos(np.radians(inclination_of_galaxy)) #cos of the inclination of the galaxy

mass_to_light_ratio = 4.80 



surf, sigma, qobs = np.loadtxt('values_3607.txt').T




mass_to_light_ratio_error = 0 # 1 sigma uncertianty (mean of inner and outer m/l ratio)
galaxy_inclination_error = 0 # 1 sigma uncertainty

black_hole_mass_error = 0.50e8 # 1 sigma uncertainty


'''
Surface luminosity, dispersion, and axial ratio are taken from MGE fitting
for the repsective galaxy.

Paper XXI: Correlations between gradients of local escape velocity and stellar 
populations in early-type galaxies. Scott et a. 2013.


'''

surface_luminosity = list(np.loadtxt('values_3607.txt')[:, 0])  # FIX: same MGE as mge_vcirc
dispersion = list(np.loadtxt('values_3607.txt')[:, 1])  # FIX: same MGE as mge_vcirc
axial_ratio = list(np.loadtxt('values_3607.txt')[:, 2])  # FIX: same MGE as mge_vcirc





#%%


'''
initialises data and runs moment maps . As well as sigma_map_data which is the effective width of
the gas within the galaxy.
'''
hdu, data, header = open_fits_file(filename) #open fits file

cube, moment_0, moment_1, moment_2 = generate_cubes(filename) #generates cubes and moment_0 

position, x_cen, y_cen = galaxy_coordinates(moment_0, center_ra, center_dec) # gets galaxy coordinates
#%%

moment_0_data, overlay = moment_0_image(position, size_of_cutout, moment_0, cos_inclination) #makes moment 0 map
#%%
moment_1_data, mean_velocity = moment_1_image(position, size_of_cutout, cube) # makes moment 1 map and removes systemic velocity

moment_2_data = moment_2_image(position, size_of_cutout, cube) # makes moment 2 map, i.e velocity dispersion

sigma_map_data = linewidth_image(position, size_of_cutout, cube) # makes moment 2 map in km/s, i.e velocity dispersion in km/s, i.e. linewidth




#%%
'''
Gets velocities along los of data cube? and moment map errors 
'''

error = error_for_moment_0() #erroy for integrated intensity of the gas
total_error = error_for_moment_1() #error for intensity weighted velocity
moment_2_plot = error_for_moment_2() #error for effective width
#%%


'''
Plots errors for the respective moment maps
'''


#error for moment 0
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot()

im1 = plt.imshow(error, cmap='inferno', vmin=0, vmax=12, origin='lower')
cbar = plt.colorbar(im1,fraction=0.046, pad=0.15)



#error for moment 1
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot()

im1 = plt.imshow(total_error, cmap='inferno', vmin=0, vmax=3, origin='lower')
cbar = plt.colorbar(im1,fraction=0.046, pad=0.15)



#error for moment 2
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot()

im1 = plt.imshow(moment_2_plot, cmap='inferno', vmin=0, vmax=10, origin='lower')
cbar = plt.colorbar(im1,fraction=0.046, pad=0.15)


#%%



'''
run arcsec to rad program
'''
actual_size = arcsec_to_rad(distance_to_galaxy, arcsec_to_radian, inclination_of_galaxy, cos_inclination)

#%%


'''
run arcsec to rad program
'''
actual_size = arcsec_to_rad(distance_to_galaxy, arcsec_to_radian, inclination_of_galaxy, cos_inclination)



'''
initialises data and runs moment maps 
'''


my_header = fits.getheader(filename)

if 'BPA' in my_header and float(my_header['BPA']) == 0.0:
    del my_header['BPA']

my_beam = Beam.from_fits_header(my_header)  
BMAJ_projected = my_beam.beam_projected_area((distance_to_galaxy*10**3)*u.kpc).to(u.pc**2)
BMAJ_projected = np.sqrt(BMAJ_projected)/2 #divided by 2 because bmaj is diameter and we want radius (gc_radius)
BMAJ_projected = BMAJ_projected.value

bin_size = int(BMAJ_projected*2)  # Convert beam radius to index units

print(my_header)
print(my_beam)
print(BMAJ_projected)
print(bin_size)
print(type(bin_size))


from astropy.wcs import WCS


# Extract WCS information
wcs = WCS(my_header)

# Get pixel scale (in degrees) and convert to arcseconds
pixel_scale_x = abs(wcs.wcs.cdelt[0]) * 3600 # arcsec/pixel
pixel_scale_y = abs(wcs.wcs.cdelt[1]) * 3600 # arcsec/pixel






print(f"Pixel Scale: {pixel_scale_x:.3f} x {pixel_scale_y:.3f} arcsec/pixel")
#%%

'''
run galactocentric radius map program
'''
xi, yi = meshgrid_galactocentric_radius(cube, x_cen, y_cen, moment_2)

cos_a, sin_a, x_proj, y_proj = values_for_galactocentric_radius(xi, yi, position_angle,
                                                                inclination_of_galaxy, cos_inclination)

#%%
x_squared, y_squared, galactocentric_radius, gal_cutout, gcr_mask, selected_pixels, gal_cutout_selected_pixels, bin_width, max_radius, num_bins, bin_edges = get_gcradius(x_proj, y_proj, moment_2,
                                                                                                                                                                          position, size_of_cutout,
                                                                                                                                                                          BMAJ_projected, actual_size)



#%%

'''
Finds the circular velocity of the gas within the galaxy, as well as the epicyclic frequency,
and the logarithmic derivative of the circular velocity with respect to the galactocentric
radius.
'''
plt.clf()
vcirc, gradient_of_logs, y, errors_for_y, x = mge_vcirc_example(arcsec_to_radian, inclination_of_galaxy,
                                                                distance_to_galaxy, actual_size, 
                                                                gravitational_constant, 
                                                                galaxy_black_hole_mass, radius_range,
                                                                mass_to_light_ratio, mass_to_light_ratio_error, 
                                                                galaxy_inclination_error, black_hole_mass_error,
                                                                black_hole_soi)
plt.pause(1)

rad_kappa, kappa_nominal, kappa_median_logR, kappa_p16_logR, kappa_p84_logR = plot_kappa_logR(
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
    out_prefix="MGE_kappa_NGC3607"
)
    


#%%


'''
Gets a map of the epicyclic frequency
'''

kappa_2d, surface_density, small_sigma, big_sigma, unique_radii, sorted_radii, kappa_2d_error, kappa_2d_with_error, ml_ratio_with_error = get_kappa_values(pi, CO_conversion_factor,
                                                                                                                                                           radius_range, vcirc, gradient_of_logs, 
                                                                                                                                                           actual_size, galactocentric_radius, moment_0_data, 
                                                                                                                                                           sigma_map_data, gravitational_constant,
                                                                                                                                                           inclination_of_galaxy, mass_to_light_ratio,
                                                                                                                                                           distance_to_galaxy, y, errors_for_y, x, error,
                                                                                                                                                           moment_2_plot, mass_to_light_ratio_error, 
                                                                                                                                                           galaxy_inclination_error, black_hole_mass_error)

plot_kappa(kappa_2d, moment_2, position, size_of_cutout)



#%%


'''
run Q_gas map program
'''

Q, Q_gas_to_plot, small_sigma_and_error, big_sigma_and_error = plot_Q(sigma_map_data, kappa_2d, pi, gravitational_constant, big_sigma, moment_2_data, 
                                                                  position, size_of_cutout, kappa_2d_error, kappa_2d_with_error, moment_2_plot, error,
                                                                  surface_density)

#%%
'''
Calculates the stellar surface density and generates a plot.
'''

stellar_density_values, stellar_density_values_and_error, stellar_density_error_values = plot_stellar_surface_density(surface_luminosity, moment_2_data, position, size_of_cutout, 
                                                                                        dispersion, axial_ratio, x_squared, y_squared,
                                                                                        ml_ratio_with_error, actual_size)



#%%


'''
Calculates the stellar velocity dispersion and plots it.
'''
surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, xbin, ybin, mbh_vrms = values_needed_for_vrms_plot(surface_luminosity, dispersion, axial_ratio, 
                                                                                                                 galaxy_black_hole_mass, mass_to_light_ratio,
                                                                                                                 radius_range, actual_size)  
 
vrms, vrms_with_error, sixteenth_per_perturbed_vrms, eighty_fourth_per_perturbed_vrms = plot_for_vrms(surf_lum, sigma_lum, qobs_lum, surf_pot,
                                                                                                      sigma_pot, qobs_pot, mbh_vrms, xbin, ybin,
                                                                                                      inclination_of_galaxy, distance_to_galaxy,
                                                                                                      mass_to_light_ratio, actual_size, mass_to_light_ratio_error,
                                                                                                      black_hole_mass_error, co_disk_radius)

#%%

'''
Calculates the stellar velocity dispersion and plots it.
'''
vrms_2d, vrms_2d_with_error = get_vrms_values(unique_radii, sorted_radii, xbin, vrms, 
                                              galactocentric_radius, vrms_with_error)


plot_vrms(vrms_2d, moment_2, position, size_of_cutout, vrms_2d_with_error)




#%%




'''
Calculates and plots Q star
'''
Q_star, Q_star_to_plot = plot_Q_star(vrms_2d, kappa_2d, pi, gravitational_constant,
                     stellar_density_values, moment_2, position, 
                     size_of_cutout, vrms_2d_with_error, kappa_2d_with_error,
                     stellar_density_values_and_error)




#%%

'''
Calculates Q total and plots it. The error map for Q is also calculated and plotted.
'''

Q_total, Q_total_to_plot, Q_total_cutout, selected_pixels_Q_total = plot_Q_total(Q, Q_star, moment_2, position, size_of_cutout, gal_cutout_selected_pixels)


Q_total_error_to_plot, Q_error_cutout, selected_pixels_Q_total_error = Q_total_error_map(moment_2, position, size_of_cutout, Q_total, gal_cutout_selected_pixels)




#%%



'''
Q (total) is plotted as a function of the galactocentric radius.
'''



qrfig, flat_q, flat_q_gas, flat_q_star, flat_gc, ind, flat_q_error, axs, masked_flat_q, masked_flat_gc, masked_flat_q_error = generate_q_and_r_arrays(Q, Q_total, galactocentric_radius,
                                                                                                                                                      Q_total_cutout, Q_error_cutout,
                                                                                                                                                      gal_cutout, selected_pixels_Q_total,
                                                                                                                                                      selected_pixels_Q_total_error,
                                                                                                                                                      gal_cutout_selected_pixels, Q_gas_to_plot,
                                                                                                                                                      Q_star_to_plot)



variance = variance_from_median(masked_flat_q)






#%%




print(np.nanmedian(flat_q_gas), np.nanmedian(flat_q_star))
print(np.nanmedian(kappa_2d), np.nanmedian(kappa_2d_error))


#%%
medians, flat_gc, lowpercentile, highpercentile, mean_bin_data, median_bin_data, binned_x = q_as_func_of_r(flat_gc, flat_q, qrfig, flat_q_error,
                                                                                                           Q_total_error_to_plot, axs, actual_size,
                                                                                                           Q_total_cutout, Q_error_cutout, black_hole_soi,
                                                                                                           co_disk_radius, cos_inclination, masked_flat_gc, masked_flat_q, masked_flat_q_error,
                                                                                                           selected_pixels_Q_total_error, selected_pixels_Q_total,
                                                                                                           bin_width, max_radius, num_bins, bin_edges, moment_2,
                                                                                                           bin_size, selected_pixels)

#%%
print(np.nanmedian(flat_q_error))

#%%
'''
Different components of Q are plotted with Q to see how the respective parameter traces Q
across the radius of the gaseous region in the galaxy.
'''
two_dplot_gaseous_velocity_dispersion, two_dplot_gaseous_surface_density, two_dplot_stellar_velocity_dispersion, two_dplot_stellar_surface_density, two_dplot_epicyclic_frequency, flat_gvd, flat_gsd, flat_svd, flat_ssd, flat_ef, flat_gcr, ktau_Q_gvd, ktau_Q_svd, ktau_Q_gsd, flat_gvd_selected_pixels, flat_gsd_selected_pixels , ktau_Q_kappa, masked_ktau_Q_kappa = components_of_both_Qs(small_sigma_and_error, big_sigma_and_error, vrms_2d_with_error,
                                                                                                                                                                                                                                                                                                                                   stellar_density_values_and_error, kappa_2d_with_error,
                                                                                                                                                                                                                                                                                                                                   galactocentric_radius, gal_cutout, actual_size, moment_2, position,
                                                                                                                                                                                                                                                                                                                                   size_of_cutout, medians, flat_gc, flat_q, lowpercentile, highpercentile,
                                                                                                                                                                                                                                                                                                                                   sixteenth_per_perturbed_vrms, eighty_fourth_per_perturbed_vrms,
                                                                                                                                                                                                                                                                                                                                   cos_inclination, black_hole_soi, co_disk_radius, gcr_mask, masked_flat_q,
                                                                                                                                                                                                                                                                                                                                   gal_cutout_selected_pixels, bin_size)


log_var_result = log_variance_decomposition(
    flat_gvd, flat_gsd, flat_ef,
    out_prefix="MGE_kappa_NGC3607"
)




#%%



perturbed_gvd_first_median, perturbed_gvd_second_median, perturbed_gvd_full_median, perturbed_gsd_first_median, perturbed_gsd_second_median, perturbed_gsd_full_median, perturbed_gvd_first_error, perturbed_gvd_second_error, perturbed_gvd_full_error, perturbed_gsd_first_error, perturbed_gsd_second_error, perturbed_gsd_full_error, perturbed_pval_gvd_first_median, perturbed_pval_gvd_second_median, perturbed_pval_gvd_full_median, perturbed_pval_gsd_first_median, perturbed_pval_gsd_second_median, perturbed_pval_gsd_full_median = perturbedktau(flat_gvd_selected_pixels, flat_gsd_selected_pixels, masked_flat_q, masked_flat_q_error, flat_q, flat_q_error)
#%%
# --- Point 8: Oort constant / shear check (MB, end of Section 4) ---
A_of_R, tau_A, tau_A_std, p_A = qt_vs_shear_check(
    flat_gc, flat_q,
    radius_pc=radius_range * actual_size,
    vcirc=vcirc,
)
print(f"NGC3607: Q_T vs Oort A -- tau = {tau_A:.3f} +/- {tau_A_std:.3f}, p = {p_A:.3g}")

#%%
# --- Point 12: molecular gas mass (MB, Section 5.1 SFE check) ---
pixel_size_pc = pixel_scale_x * actual_size
m_h2_ngc3607 = compute_total_molecular_gas_mass(
    two_dplot_gaseous_surface_density, pixel_size_pc=pixel_size_pc, cos_inclination=cos_inclination
)
GALAXY_M_H2_MSUN["NGC3607"] = m_h2_ngc3607
print(f"NGC3607: M_H2 = {m_h2_ngc3607:.3e} Msun")


#%%
# ======================================================================
# FIX (Sep 2026): authoritative clean analysis for NGC3607.
# All statistics on ONE joint, pixel-aligned mask (R_SoI < R <= R_disc, finite
# sigma_EW, Sigma_g, kappa, Q_*), computed from full-frame maps. Use the numbers
# written by this block (toomre_clean_NGC3607.json / _spaxels.npz / _Q_vs_R.png)
# for Tables 2-6 and Fig. 7, not the legacy prints above.
# Run combine_toomre_clean.py once all seven galaxies have been processed.
# ======================================================================
from astropy import units as _u
from uncertainties import unumpy as _unumpy
from toomre_corrections import analyse_galaxy

clean_summary_ngc3607 = analyse_galaxy(
    "NGC3607",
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
clean_summary_ngc3607_inner_beam = analyse_galaxy(
    "NGC3607",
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
    R_soi=max(_GP["NGC3607"]["R_soi"], my_beam.major.to(_u.arcsec).value * actual_size),
    out_dir="robust_inner_beam",
    make_plot=False,
)
