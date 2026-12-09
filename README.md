# WISDOM Project — Dynamical stability of molecular gas discs in seven early-type galaxies

Reproducibility package for the WISDOM study of molecular gas stability in seven early-type galaxies, prepared on 9 December 2026. The WISDOM series number is provisional. The verification scripts use the supplied derived data products.

| Directory | Contents |
| --- | --- |
| [`code/`](code/) | Saved-product verification and correlation plot generation |
| [`inputs/`](inputs/) | Galaxy-specific scripts, saved maps, spaxel arrays and comparison data |
| [`results/`](results/) | Reference audit tables and verification manifest |
| [`manuscript/`](manuscript/) | LaTeX source, bibliography and MNRAS styles |
| [`archive/`](archive/) | Original script snapshots and superseded comparison outputs |

## Reproduce the manuscript's verified statistics

Run these commands from the repository root with Python 3.11 (the author environment) or a compatible version.

```sh
python -m pip install -r requirements.txt
python code/verify_wisdom_saved.py --input inputs --out results_reproduced
python code/verify_uncertainties.py --input inputs --out results_reproduced
```

Both commands were run successfully with the supplied products. The first verifies the 32,801 spaxels, all seven nominal gas-Q equations, mask-map correspondence, inner beam sensitivity, covariance identity, 14 original PHANGS ratios, strict radial-grid and common-window comparisons, and saved forward-model medians and conditional fractions. The second reproduces 70 archived median/spread/bootstrap estimates, independently reconstructs the gas mask from full-frame products, and computes an illustrative uniform potential scaling (0.7 and 1.3 times nominal mass). Results in `results/` are generated from the archived inputs. The sampling errors are spaxel bootstrap errors multiplied by sqrt(N/N_eff), not a bootstrap of physically independent beams or total systematic errors. The archived kappa uncertainty maps are available but the individual original Monte Carlo draws are not.

## Pipeline and provenance

`inputs/` contains the original seven galaxy Call/Functions script pairs (restored import-compatible filenames), shared `toomre_corrections.py` version (3), `figstyle.py`, MGE values, saved maps/spaxels/summaries, PHANGS curves, and forward-model scripts and products. The original script snapshots in `archive/original_scripts/` are retained. The active shared module has a corrected mask docstring only. The active PHANGS driver reports descriptive capped ranks rather than an invalid combined percentile p-value; its fixed common window is 150–450 pc with complete coverage and a disc-radius requirement. It retains the original per-galaxy comparison procedure and original 150–500 pc plotting reference band. The active forward-model script now reports the below-unity fraction among finite corrected values, the finite coverage, and the original all-fiducial denominator separately. Historical JSONs in `archive/` contain superseded combined significance calculations and are not current scientific results. Other archived summaries are retained unmodified, including original forward-model fractions. Use `results/forward_model_audit.csv` for the revised manuscript fractions. The extra q3d directories are archival exploratory products, not used by these audits.

The revised PHANGS driver was run on a scratch copy of the input files. To rerun it, copy `inputs/` to a scratch directory and run `python phangs_kappa.py` from that directory. It writes output files in its working directory. The saved-product verifier does not change the inputs. All supplied Python scripts pass syntax checks; the full FITS and JAM pipelines were not executed. `requirements_full_pipeline.txt` lists additional packages needed by the galaxy scripts; their original package versions are not established.

Raw cube-level reproduction requires original FITS cubes, moment maps and strict masks, original MGE/model perturbation workflow and dependencies, optical images and registration scripts (including optional optical-only modules), and the original observing/data-reduction setup. Data URLs: https://almascience.eso.org/asax/ ; https://www.canfar.net/storage/vault/list/AstroDataCitationDOI/CISTI.CANFAR/23.0016 ; https://www.phangs.org/data . See the manuscript for project identifiers and published sources. Do not infer a new cube fit or a full systematic uncertainty propagation from the verification results.

`manuscript/` contains the latest supplied LaTeX source (no figure alt-text annotations), bibliography, MNRAS class/style files and cached bibliography. All finished figure files and compiled manuscript PDFs are deliberately excluded from this repository package. The separate Overleaf project contains the figure assets required for compilation. The seven updated correlation plots use a common horizontal radius colour bar and shared y-axis. The latest no-alt-text source is included as provided; it has not been independently recompiled for this package.

## Regenerate the updated Figure 5 and Appendix B correlation plots

```sh
python code/plot_correlation_panels.py --input inputs --out figures_reproduced
```

This script reads the accepted-spaxel arrays and regenerates the seven updated correlation plots with their manuscript filenames. It uses 200 paired-spaxel bootstrap draws (seed 0). The resulting error estimates are descriptive. The resampling treats paired spaxel values as the sampling units. Regenerating the other manuscript figures may require the original FITS data and optical registration workflow.

## Citation and reuse

See [the manuscript](manuscript/ToomreQ.tex) for the author list, observing project identifiers and data references. A repository-wide licence has yet to be assigned. Consult the original data providers for the terms that apply to their products.
