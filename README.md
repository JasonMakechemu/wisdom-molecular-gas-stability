# WISDOM Project
## Dynamical stability of molecular gas discs in seven early-type galaxies

Reproduce the manuscript’s statistics and correlation plots from the archived WISDOM data products. The study uses spatially resolved ALMA carbon monoxide observations and stellar dynamical models to estimate the gas Toomre parameter, a measure of disc stability.

[Quick start](#quick-start) · [What the scripts produce](#what-the-scripts-produce) · [Repository guide](#repository-guide) · [Data and methods](#data-and-methods) · [Citation and reuse](#citation-and-reuse)

| Galaxies in the sample | ALMA resolution | Spaxels checked |
| :---: | :---: | :---: |
| **7** | **16–71 pc** | **32,801** |

> **From the manuscript.** Fiducial median gas Toomre values span 1.7–50 within the adopted disc boundaries and outside the black-hole spheres of influence. In the beam-smearing sensitivity analysis, NGC 0383 is marginally stable and the NGC 4697 estimate is an upper limit. [Read the manuscript source](manuscript/ToomreQ.tex).

## Quick start

Use Python 3.11, the original analysis environment, or a compatible version. Run the commands from the repository root.

**1. Install the dependencies**

```sh
python -m pip install -r requirements.txt
```

**2. Verify the manuscript statistics**

```sh
python code/verify_wisdom_saved.py --input inputs --out results_reproduced
python code/verify_uncertainties.py --input inputs --out results_reproduced
```

**3. Regenerate Figure 5 and the Appendix B correlation plots**

```sh
python code/plot_correlation_panels.py --input inputs --out figures_reproduced
```

## What the scripts produce

| Script | What it checks or generates |
| --- | --- |
| [`verify_wisdom_saved.py`](code/verify_wisdom_saved.py) | Checks 32,801 spaxels, the gas Toomre calculation for each galaxy, mask–map correspondence, inner-beam sensitivity and the covariance identity. It also checks 14 original PHANGS ratios, matched-grid and common-window comparisons, and saved forward-model medians and fractions. |
| [`verify_uncertainties.py`](code/verify_uncertainties.py) | Reproduces 70 median, spread and bootstrap estimates. It rebuilds the gas masks from full-frame products and tests illustrative scalings of 0.7 and 1.3 times the nominal mass. |
| [`plot_correlation_panels.py`](code/plot_correlation_panels.py) | Regenerates seven correlation PDFs with the manuscript filenames, a shared vertical axis and a horizontal radius colour bar. It uses 200 paired-spaxel bootstrap draws with seed 0. |

Compare the regenerated tables with the [reference results](results/) and use the [forward-model audit](results/forward_model_audit.csv) for the revised manuscript fractions. The reported sampling errors scale the spaxel bootstrap errors by `sqrt(N/N_eff)` to approximate beam-scale correlations. A beam-level bootstrap and full propagation of systematic uncertainties are outside the scope of these scripts.

## Repository guide

| Path | Contents |
| --- | --- |
| [`code/`](code/) | Verification and correlation plotting scripts |
| [`inputs/`](inputs/) | Galaxy-specific scripts, maps, spaxel arrays, MGE parameters, PHANGS rotation curves and forward-model products |
| [`results/`](results/) | Reference audit tables and [verification manifest](results/manifest.json) |
| [`manuscript/`](manuscript/) | LaTeX source, bibliography and MNRAS styles |
| [`archive/`](archive/) | Original script snapshots and historical comparison outputs |

## Data and methods

The quick start uses the supplied derived products. Reproducing the full analysis from the original observations requires the FITS cubes, moment maps, strict masks, MGE and model-perturbation workflow, and optical images and registration tools. The full FITS and JAM pipelines were outside the verification run. See the [full pipeline dependency list](requirements_full_pipeline.txt) for additional packages. The original versions of those packages are undocumented.

- **Observations.** The manuscript lists project identifiers and published sources. Data are available through the [ALMA Science Archive](https://almascience.eso.org/asax/), [CANFAR](https://www.canfar.net/storage/vault/list/AstroDataCitationDOI/CISTI.CANFAR/23.0016) and [PHANGS](https://www.phangs.org/data).
- **Uncertainties.** The archive includes epicyclic-frequency uncertainty maps. Recreating the original perturbations would require the individual Monte Carlo draws.
- **Manuscript.** The LaTeX source includes a cached bibliography. Compiling it requires the figure assets from the separate Overleaf project. The full manuscript compilation was outside the verification run.

<details>
<summary>Pipeline provenance and PHANGS rerun</summary>

- The seven original galaxy script pairs have import-compatible filenames. The shared Toomre correction module is version 3 with a corrected gas-mask docstring. [Original script snapshots](archive/original_scripts/).
- The PHANGS driver reports descriptive capped ranks. Its common comparison window covers 150–450 pc and requires full coverage and a disc-radius cut. The original per-galaxy comparison and 150–500 pc plotting band are retained. To rerun the driver, copy `inputs/` to a scratch directory and run `python phangs_kappa.py` there. The driver writes to its working directory. [PHANGS driver](inputs/phangs_kappa.py).
- The forward-model script reports the fraction below unity among finite corrected values, the finite coverage and the original all-fiducial denominator. [Forward model](inputs/forward_model_smearing.py).
- The archived significance estimates are superseded. Archived forward-model summaries retain their original fractions. The extra Q3D folders contain exploratory products outside the manuscript audits. [Archive](archive/).

</details>

## Citation and reuse

Refer to the manuscript for the author list, study title and data references. The WISDOM series number is provisional. A repository-wide licence has yet to be assigned. Consult the original data providers for their reuse terms. [Manuscript source](manuscript/ToomreQ.tex).
