#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  4 14:54:41 2023 #fix date

@author: husmak
"""



# ----------------------------------------------------------------------
# New Chapter 2 optical-context mode (does not run Toomre analysis).
# Run: WISDOM_OPTICAL_ONLY=1 python Call_Functions_for_Q_NGC1574.py
# ----------------------------------------------------------------------
import os as _wisdom_os
if _wisdom_os.environ.get("WISDOM_PNG_ONLY", "0") == "1":
    from optical_png_reference import make_reference_from_png as _wisdom_png_ref
    from pathlib import Path as _wisdom_Path
    _wisdom_png_ref("NGC1574",
                    _wisdom_os.environ.get("WISDOM_OPTICAL_PNG_DIR",str(_wisdom_Path.home()/"Downloads")),
                    _wisdom_os.environ.get("WISDOM_OPTICAL_OUTPUT","optical_context"))
    raise SystemExit(0)

if _wisdom_os.environ.get("WISDOM_OPTICAL_ONLY", "0") == "1":
    from make_wisdom_optical_figures import run_one as _wisdom_run_one
    _wisdom_run_one("NGC1574")
    raise SystemExit(0)

import math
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
from Functions_For_Q_NGC1574 import open_fits_file, create_masks, generate_cubes, galaxy_coordinates, moment_0_image, moment_1_image, moment_2_image, linewidth_image, error_for_moment_0, moment_1_velocities, error_for_moment_1, error_for_moment_2


'''
import necessary functions for arcsec to rad conversion
'''

from Functions_For_Q_NGC1574 import arcsec_to_rad


'''
import necessary functions for galactocentric radius
 
'''
from Functions_For_Q_NGC1574 import meshgrid_galactocentric_radius, values_for_galactocentric_radius, get_gcradius


'''
import necessary functions for beta from circular velocity and necessary derivatives.
'''
from Functions_For_Q_NGC1574 import mge_vcirc_example

'''
import necessary functions for kappa map generation
'''

from Functions_For_Q_NGC1574 import get_kappa_values, plot_kappa

'''
import necessary functions for Q_gas map generation
'''

from Functions_For_Q_NGC1574 import plot_Q

'''
import necessary functions for stellar surface density
'''

from Functions_For_Q_NGC1574 import plot_stellar_surface_density

'''
import necessary functions for stellar velocity dispersion
'''

from Functions_For_Q_NGC1574 import values_needed_for_vrms_plot, plot_for_vrms


'''
import necessary functions for stellar velocity dispersion map
'''

from Functions_For_Q_NGC1574 import get_vrms_values, plot_vrms


'''
import necessary functions for Q_star parameter
'''

from Functions_For_Q_NGC1574 import plot_Q_star


'''
import necessary functions for Q_total parameter
'''
from Functions_For_Q_NGC1574 import plot_Q_total

from Functions_For_Q_NGC1574 import Q_total_error_map

'''
import necessary functions for Q_total parameter
'''
from Functions_For_Q_NGC1574 import generate_q_and_r_arrays, q_as_func_of_r

from Functions_For_Q_NGC1574 import variance_from_median

'''
import funtion to plot each Q parameter individually
'''

from Functions_For_Q_NGC1574 import components_of_both_Qs
from Functions_For_Q_NGC1574 import qt_vs_shear_check_NGC1574 as qt_vs_shear_check, compute_total_molecular_gas_mass_NGC1574 as compute_total_molecular_gas_mass
from Functions_For_Q_NGC0524 import GALAXY_M_H2_MSUN
from Functions_For_Q_NGC1574 import log_variance_decomposition


from Functions_For_Q_NGC1574 import plotderivedproducts


from Functions_For_Q_NGC1574 import perturbedktau


from Functions_For_Q_NGC1574 import plot_q_vs_parameters_side_by_side_debug


'''
key variables
'''

#%%
'''
https://www.canfar.net/storage/vault/list/AstroDataCitationDOI/CISTI.CANFAR/23.0016/data
where I take data cubes from
'''

filename = 'ngc1574_12m+7m_co21_2p5kms.fits' #filename of galaxy


#masked fits file
mom_0_filename = 'ngc1574_12m+7m_co21_2p5kms_strict_mom0.fits'
mom_1_filename = 'ngc1574_12m+7m_co21_2p5kms_strict_mom1.fits'
mom_2_filename = 'ngc1574_12m+7m_co21_2p5kms_strict_mom2.fits'
ew_filename = 'ngc1574_12m+7m_co21_2p5kms_strict_ew.fits'





center_ra = '04h21m58.82s' #center ra of galaxy
center_dec = '-56d58m29.10s' #center dec of galaxy
size_of_cutout = (412, 411) #size of image cutout (i.e. how much image is zoomed in)


'''
WISDOM project – XIV. SMBH mass in the early-type galaxies NGC 0612, NGC 1574, and NGC 4261 from CO dynamical modelling
Illaria Ruffa et al. 2023
'''


distance_to_galaxy = 19.9 #distance to galaxy in Mpc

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
        galaxy="NGC1574",
        mom_0_filename=mom_0_filename,
        filename=filename,
        center_ra=center_ra,
        center_dec=center_dec,
        size_of_cutout=size_of_cutout,
        distance_to_galaxy=distance_to_galaxy,
    )
# ----------------------------------------------------------------------
inclination_of_galaxy = 26.75 #inclination of galaxy in degrees (actual value of 26.75 is too low for code to work "raise ValueError('Inclination too low for deprojection')" on jampy). I could comment out prooblematic lines but idk if it's correct to do so. Turns out... it doesn't work
                              #for mge_vcirc

arcsec_to_radian = (1/3600) * (np.pi / 180) #1 arcsec to rad
cos_inclination = np.cos(np.radians(inclination_of_galaxy)) #cos of the inclination of the galaxy


position_angle = np.radians(367) #position angle of galaxy in radians can i do 7 instead of 367?
gravitational_constant = 0.004301  # (km/s)^2 pc/Msun [6.674e-11 SI units (CODATA2018)]
galaxy_black_hole_mass = 1.0e8 
radius_range = np.geomspace(0.12, 2.4, 30)  # FIX: arcsec; spans R_SoI-R_disc (was np.geomspace(0.125, 2.4, 30))


pi = np.pi  # FIX: was 3.1415
'''
WISDOM project – XIV. SMBH mass in the early-type galaxies NGC 0612, NGC 1574, and NGC 4261 from CO dynamical modelling
Illaria Ruffa et al. 2023
'''
CO_conversion_factor = (4.35/0.7)

black_hole_soi = 12 #black hole sphere of influence in pc
co_disk_radius = 228 #radius of co disk in pc (93 pc/arcsec) (111.6)



'''
WISDOM project – XIV. SMBH mass in the early-type galaxies NGC 0612, NGC 1574, and NGC 4261 from CO dynamical modelling
Illaria Ruffa et al. 2023
'''


#mlinner = unumpy.uarray([2.78], [0.21])
#mlouter = unumpy.uarray([2.36], [0.12])
#mltotal = ((mlinner + mlouter)/2) #mean of th inner and outer mass to light ratios

#print(unumpy.nominal_values(np.array(mltotal))) #value for ml ratio
#print(unumpy.std_devs(np.array(mltotal))) #error for ml ratio


mass_to_light_ratio = 7.33 # ml ratio

surf, sigma, qobs = np.loadtxt('values_1574.txt').T

mass_to_light_ratio_error = 0.875 #1 sigma error
galaxy_inclination_error = 1.66# 1 sigma error actually +- 1.66
black_hole_mass_error = 0.2e8 #1  sigma error


'''
Surface luminosity, dispersion, and axial ratio are taken from MGE fitting
for the repsective galaxy.
'''

#removed final row of mge parameterisation values here and in .txt file

surface_luminosity = list(np.loadtxt('values_1574.txt')[:, 0])  # FIX: same MGE as mge_vcirc
dispersion = list(np.loadtxt('values_1574.txt')[:, 1])  # FIX: same MGE as mge_vcirc
axial_ratio = list(np.loadtxt('values_1574.txt')[:, 2])  # FIX: same MGE as mge_vcirc








'''
initialises data and runs moment maps 
'''
hdu, data, header = open_fits_file(filename) #open fits file

std, mask = create_masks(data) #create masks for moment maps

cube, moment_0, moment_1, moment_2 = generate_cubes(filename) #generates cubes and moment_0 

position, x_cen, y_cen = galaxy_coordinates(moment_0, center_ra, center_dec) # gets galaxy coordinates

moment_0_data = moment_0_image(position, size_of_cutout, moment_0, cos_inclination) #makes moment 0 map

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


'''
gets errors for my moment maps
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
cos_a, sin_a, x_proj, y_proj = values_for_galactocentric_radius(xi, yi, position_angle, inclination_of_galaxy, cos_inclination)
x_squared, y_squared, galactocentric_radius, gal_cutout, gcr_mask, selected_pixels, gal_cutout_selected_pixels, bin_width, max_radius, num_bins, bin_edges = get_gcradius(x_proj, y_proj, moment_2, position, size_of_cutout, BMAJ_projected, actual_size)



#%%

'''
run beta program (and finds kappa)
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
    


#%%

'''
run kappa map program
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
run stellar surface density map program
'''

stellar_density_values, stellar_density_values_and_error, stellar_density_error_values = plot_stellar_surface_density(surface_luminosity, moment_2_data, position, size_of_cutout, 
                                                                                        dispersion, axial_ratio, x_squared, y_squared,
                                                                                        ml_ratio_with_error, actual_size)



#%%


'''
run stellar velocity dispersion program
'''
surf_lum, sigma_lum, qobs_lum, surf_pot, sigma_pot, qobs_pot, xbin, ybin, mbh_vrms = values_needed_for_vrms_plot(surface_luminosity, dispersion, axial_ratio, 
                                                                                                                 galaxy_black_hole_mass, mass_to_light_ratio,
                                                                                                                 radius_range, actual_size)   
vrms, vrms_with_error, sixteenth_per_perturbed_vrms, eighty_fourth_per_perturbed_vrms = plot_for_vrms(surf_lum, sigma_lum, qobs_lum, surf_pot,
                                      sigma_pot, qobs_pot, mbh_vrms, xbin, ybin,
                                      inclination_of_galaxy, distance_to_galaxy,
                                      mass_to_light_ratio, actual_size, mass_to_light_ratio_error,
                                      black_hole_mass_error, co_disk_radius)





'''
run stellar velocity dispersion map program
'''
vrms_2d, vrms_2d_with_error = get_vrms_values(unique_radii, sorted_radii, xbin, vrms, 
                                                                                                              galactocentric_radius, vrms_with_error)

#%%
plot_vrms(vrms_2d, moment_2, position, size_of_cutout, vrms_2d_with_error)






#%%

'''
run Q_star map program
'''
Q_star, Q_star_to_plot = plot_Q_star(vrms_2d, kappa_2d, pi, gravitational_constant,
                     stellar_density_values, moment_2, position, 
                     size_of_cutout, vrms_2d_with_error, kappa_2d_with_error,
                     stellar_density_values_and_error)





#%%

'''
run Q_total map program
'''
Q_total, Q_total_to_plot, Q_total_cutout, selected_pixels_Q_total = plot_Q_total(Q, Q_star, moment_2, position, size_of_cutout, gal_cutout_selected_pixels)


#%%
Q_total_error_to_plot, Q_error_cutout, selected_pixels_Q_total_error = Q_total_error_map(moment_2, position, size_of_cutout, Q_total, gal_cutout_selected_pixels)




#%%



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


'''
run Q as a function of R program
'''


data_window, medians, lowpercentile, highpercentile, mean_bin_data, median_bin_data, binned_x = q_as_func_of_r(flat_gc, flat_q, qrfig, flat_q_error,
                                                                                                               Q_total_error_to_plot, axs, actual_size,
                                                                                                               Q_total_cutout, Q_error_cutout, black_hole_soi,
                                                                                                               co_disk_radius, inclination_of_galaxy,
                                                                                                                masked_flat_gc, masked_flat_q, masked_flat_q_error,
                                                                                                               selected_pixels_Q_total_error, selected_pixels_Q_total,
                                                                                                               bin_width, max_radius, num_bins, bin_edges, moment_2,
                                                                                                               bin_size, selected_pixels, flat_q_gas, flat_q_star)


#%%

two_dplot_gaseous_velocity_dispersion, two_dplot_gaseous_surface_density, two_dplot_stellar_velocity_dispersion, two_dplot_stellar_surface_density, two_dplot_epicyclic_frequency, flat_gvd, flat_gsd, flat_svd, flat_ssd, flat_ef, flat_gcr, ktau_Q_gvd, ktau_Q_svd, ktau_Q_gsd, flat_gvd_selected_pixels, flat_gsd_selected_pixels, flat_kappa, flat_kappa_selected_pixels , ktau_Q_kappa, masked_ktau_Q_kappa = components_of_both_Qs(small_sigma_and_error, big_sigma_and_error, vrms_2d_with_error,
                                                                                                                                                                                                                                                                                                                                                                         stellar_density_values_and_error, kappa_2d_with_error,
                                                                                                                                                                                                                                                                                                                                                                         galactocentric_radius, gal_cutout, actual_size, moment_2,
                                                                                                                                                                                                                                                                                                                                                                         position, size_of_cutout, medians, flat_gc, flat_q, lowpercentile,
                                                                                                                                                                                                                                                                                                                                                                         highpercentile, inclination_of_galaxy, black_hole_soi,
                                                                                                                                                                                                                                                                                                                                                                         co_disk_radius, gcr_mask, masked_flat_q,
                                                                                                                                                                                                                                                                                                                                                                         BMAJ_projected, gal_cutout_selected_pixels, bin_size, kappa_2d)


log_var_result = log_variance_decomposition(
    flat_gvd, flat_gsd, flat_ef,
    out_prefix="MGE_kappa_NGC1574"
)


#%%



plotderivedproducts(position, size_of_cutout, cube, sigma_map_data, moment_1_data, moment_0_data, moment_0, mean_velocity)

#%%


perturbed_gvd_first_median, perturbed_gvd_second_median, perturbed_gvd_full_median, perturbed_gsd_first_median, perturbed_gsd_second_median, perturbed_gsd_full_median, perturbed_gvd_first_error, perturbed_gvd_second_error, perturbed_gvd_full_error, perturbed_gsd_first_error, perturbed_gsd_second_error, perturbed_gsd_full_error, perturbed_pval_gvd_first_median, perturbed_pval_gvd_second_median, perturbed_pval_gvd_full_median, perturbed_pval_gsd_first_median, perturbed_pval_gsd_second_median, perturbed_pval_gsd_full_median = perturbedktau(flat_gvd_selected_pixels, flat_gsd_selected_pixels, flat_q,
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               flat_q_error, masked_flat_q, masked_flat_q_error)





#%%

plot_q_vs_parameters_side_by_side_debug(flat_q, flat_gsd, flat_gvd, flat_kappa, window_size=22)
#%%
# --- Point 8: Oort constant / shear check (MB, end of Section 4) ---
A_of_R, tau_A, tau_A_std, p_A = qt_vs_shear_check(
    flat_gc, flat_q,
    radius_pc=radius_range * actual_size,
    vcirc=vcirc,
)
print(f"NGC1574: Q_T vs Oort A -- tau = {tau_A:.3f} +/- {tau_A_std:.3f}, p = {p_A:.3g}")

#%%
# --- Point 12: molecular gas mass (MB, Section 5.1 SFE check) ---
pixel_size_pc = pixel_scale_x * actual_size
m_h2_ngc1574 = compute_total_molecular_gas_mass(
    two_dplot_gaseous_surface_density, pixel_size_pc=pixel_size_pc, cos_inclination=cos_inclination
)
GALAXY_M_H2_MSUN["NGC1574"] = m_h2_ngc1574
print(f"NGC1574: M_H2 = {m_h2_ngc1574:.3e} Msun")


#%%
# ======================================================================
# FIX (Sep 2026): authoritative clean analysis for NGC1574.
# All statistics on ONE joint, pixel-aligned mask (R_SoI < R <= R_disc, finite
# sigma_EW, Sigma_g, kappa, Q_*), computed from full-frame maps. Use the numbers
# written by this block (toomre_clean_NGC1574.json / _spaxels.npz / _Q_vs_R.png)
# for Tables 2-6 and Fig. 7, not the legacy prints above.
# Run combine_toomre_clean.py once all seven galaxies have been processed.
# ======================================================================
from astropy import units as _u
from uncertainties import unumpy as _unumpy
from toomre_corrections import analyse_galaxy

clean_summary_ngc1574 = analyse_galaxy(
    "NGC1574",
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
clean_summary_ngc1574_inner_beam = analyse_galaxy(
    "NGC1574",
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
    R_soi=max(_GP["NGC1574"]["R_soi"], my_beam.major.to(_u.arcsec).value * actual_size),
    out_dir="robust_inner_beam",
    make_plot=False,
)
