# genhopf-adni4

Code for the article

> A. Veronese, M. Allegra, S. Suweis, for the Alzheimer's Disease Neuroimaging Initiative.
> *Resting-state phase-locking dynamics in mild cognitive impairment are reproduced by a fitted, effectively linear whole-brain model.* (2026, in preparation)

The repository contains the preprocessing configuration, the voxel-level LEiDA analysis of ADNI4 resting-state fMRI (cognitively normal vs mild cognitive impairment), the generalized Stuart–Landau (GSL) whole-brain model with closed-form statistics and pipeline kernels, the two-stage group fits, the simulations, the surrogate tests and the code of the figures.

**No ADNI data are included.** Data are available from the ADNI database (adni.loni.usc.edu) to investigators who apply for access and accept the ADNI Data Use Agreement. Participant identifiers, participant-level data and derived participant-level files must not be committed (see `.gitignore`).

## Layout

| Folder | Content | Paper |
|---|---|---|
| `preprocessing/` | C-PAC 1.8.7 pipeline configuration (`.yml`); motion QC (`motion_qc_report.py`: mean FD per run, the motion covariate) | Methods, Preprocessing |
| `data_description/` | Sample description: demographics, scanners, visit diagnosis, clinical scores (Table 1) | Data |
| `leida_voxel/` | Voxel-level LEiDA: leading eigenvectors and spherical k-means (`LEiDA.py`, `leida_sweep.py`), projection labels on the frozen mode maps (`extract_mode_labels.py`), phase-4 metrics (`phase4_metrics.py`), group statistics with ComBat, permutation tests and ANCOVA (`group_statistics.py`) | Results 2.1–2.2, Methods LEiDA |
| `leida_parcel/` | Parcel-level LEiDA on the Schaefer-200 series (empirical reference for the simulations: parcel centroids, projection labels at parcel level) | Results 2.7, Supplementary Note 6 |
| `model/` | Step 1: linearisation and closed-form statistics; step 2: synthetic validation (checks A–F); step 3: ADNI4 fits (shared EC, group parameters, permutations, k profile, final model, SC-only, SC sensitivity, run-level G, GSL vs standard Hopf over splits); step 4: simulations, noise scan, LEiDA on simulated data, surrogates, re-clustering, test–retest | Results 2.3–2.9, Methods model |
| `paper_figures/` | Figure code (shared style block), sample tables, clinical associations | all figures |
| `config/` | Local configuration (`excluded_runs.txt`, not tracked) | |

## Order of execution

1. **Preprocessing** with C-PAC using `preprocessing/*.yml` (no spatial smoothing; band-pass 0.01–0.1 Hz), then `preprocessing/motion_qc_report.py`.
2. **Sample description**: `data_description/data_section_info.ipynb`.
3. **Voxel-level LEiDA**: `leida_voxel/leida_sweep.py` (clustering, K = 4–8, 200 initialisations; the K = 8 maps are frozen) → `extract_mode_labels.py` (projection labels) → `phase4_metrics.py` → `group_statistics.py` (run once with `COMBAT_EB = True`, the main analysis, and once with `False`, plus `HARMONIZE = "covariate"`, for the sensitivity analyses).
4. **Model**: `model/step1_linearization.ipynb` (closed forms checked against simulation), `model/step2_fit_recovery.ipynb` (synthetic fit recovery, Fig. of the synthetic validation), `model/step2b_synthetic_checks.ipynb` (synthetic validation, checks A–F; its parcellation cell extracts the Schaefer-200 series from the C-PAC outputs), `model/step3_adni4.ipynb` (ADNI4 fits; Cell 15 writes `genhopf_step3/final_model/`), `leida_parcel/LEiDA_parcel_Schaefer200.ipynb` (parcel centroids), then `model/step4_simulation_leida.ipynb` (simulations, LEiDA on simulated data, surrogates, re-clustering, test–retest, Yeo-7 overlap; its first cells are the voxel-mask analyses and the software versions). Cells 11b, 17 and 18 of step 3 are in `model/step3_*.py`.
5. **Figures and tables**: `paper_figures/paper_figures_cells.py` (model figures), `modes_figure_cell.py` (Fig. 1a), `paper_outputs_final3.py` and `cell_P2_figures.py` (Table 1, clinical analyses, Fig. 1b–c, Supplementary Figs. S1–S2).

Paths are set in the configuration block at the top of each script or notebook; edit them to your data location. Notebooks are self-contained cells (no imports from the repository except `leida_voxel/LEiDA.py` and `leida_sweep.py` for the LEiDA scripts).

## Environment

```bash
conda env create -f environment.yml
conda activate genhopf
nbstripout --install          # strip notebook outputs at commit (they may contain participant-level data)
```

Versions used for the paper: Python 3.11, NumPy 2.4, SciPy 1.17, pandas 3.0, statsmodels 0.14, scikit-learn 1.8, nibabel 5.4, nilearn 0.13, MNE 1.12, neuroCombat 0.2.12, Matplotlib 3.10, PyTorch 2.5 (double precision). Model fits were run on a CPU/GPU cluster; the full step-3 pipeline takes a few hours, the permutation test (200 permutations) about 13 h.

## Excluded runs

One MCI run with incomplete brain coverage (48% of the MNI brain mask; all others ≥ 92%) was excluded from all statistics. To reproduce the analyses, list it in `config/excluded_runs.txt` (format in `config/excluded_runs.example.txt`); the identifier is not distributed here, but the criterion reproduces it. The model notebooks also drop it automatically (parcels without signal). Run lists are read from `config/` (`excluded_runs.txt`; `excluded_runs_leida_parcel.txt` for the parcel-level LEiDA; `sensitivity_runs.txt` for the optional sensitivity analysis of step 3), none of which is tracked.

## Citation

See `CITATION.cff`. The archived version of this repository has a Zenodo DOI (badge to be added after the first release).

## License

MIT (see `LICENSE`).
