# =====================================================================================================
# v2 — switching the existing notebooks to Schaefer-200 + Tian S1 (one flag, PARC; 'S200' gives back v1)
# Run only after Cell S3 has passed. Order: step 3 (fit) -> parcel LEiDA -> step 4 (simulation + LEiDA).
# =====================================================================================================

# %% STEP 3 notebook — Cell 1: add at the END of the cell
PARC = 'S200+TianS1'                      # 'S200' -> v1 (200 cortical nodes)
if PARC == 'S200+TianS1':
    TS_DIR  = '/home/veronese/Project/colab/ADNI4/adni4_schaefer200_tianS1'
    SC_PATH = 'conn_data/SC_S200_TianS1_count.csv'                  # written by Cell S2
    OUT_DIR = 'genhopf_step3_s216'                                  # v1 results in genhopf_step3/ stay untouched
    os.makedirs(OUT_DIR, exist_ok=True)

# %% STEP 3 notebook — Cell 2: replace the line  HMAP = load_hmap()[IDX]  with
_h = load_hmap()                                   # T1w/T2w map exists for the 200 cortical parcels only; it is
HMAP = np.r_[_h, np.full(SC_full.shape[0] - len(_h), _h.mean())][IDX]   # unused (HETERO_K off) -> mean for subcortex

# %% STEP 3 notebook — Cell 15: keep lambda and k from v1 (no new selection on the same data)
# K_FINAL_HZ = 0.03 (unchanged);  LAMBDA_GRID = [1e-3]  instead of the 4-value grid.
# Run cells 1-7, then 15 (final model -> genhopf_step3_s216/final_model/), then 16 (SC-only baseline) if wanted.
# Cell 17 (SC sensitivity) and Cell 13 (EC diagnostic) read node names: set
#   ATLAS_CSV = 'conn_data/atlas_data_S200_TianS1.csv'   (Cell 17)
#   ATLAS_PATH = 'conn_data/Schaefer200_TianS1_MNI152NLin6Asym_2mm.nii.gz'   (Cell 13)

# %% PARCEL LEiDA notebook — Cell 1: add at the END of the cell
PARC = 'S200+TianS1'
if PARC == 'S200+TianS1':
    TS_DIR     = '/home/veronese/Project/colab/ADNI4/adni4_schaefer200_tianS1'
    ATLAS_PATH = 'conn_data/Schaefer200_TianS1_MNI152NLin6Asym_2mm.nii.gz'
    OUT_DIR    = 'leida_parcel_s216'

# %% STEP 4 notebook — Cell 1: add at the END of the cell
PARC = 'S200+TianS1'
if PARC == 'S200+TianS1':
    FINAL_DIR  = 'genhopf_step3_s216/final_model'
    TS_DIR     = '/home/veronese/Project/colab/ADNI4/adni4_schaefer200_tianS1'
    LEIDA_DIR  = '/home/veronese/Project/colab/leida_parcel_s216'
    ATLAS_PATH = 'conn_data/Schaefer200_TianS1_MNI152NLin6Asym_2mm.nii.gz'
    OUT_DIR    = 'genhopf_step4_s216'
    os.makedirs(OUT_DIR, exist_ok=True)
