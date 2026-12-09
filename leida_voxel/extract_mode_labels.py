"""
Extract mode temporal signatures for all subjects.
LEiDA K=8
"""
import os, json
import numpy as np
import nibabel as nib
import scipy.io
from scipy import signal as sp_signal
from glob import glob

# ── Config ──────────────────────────────────────────────────────────────
PIPELINE_NAME = "pipeline_cpac-adni-ants-mean-best-for-csf-noSTC"
CPAC_DIRS = {
    'CN':  f"/home/veronese/Project/colab/cpac_outputs_ants_mean_v4/output/{PIPELINE_NAME}/",
    'MCI': f"/home/veronese/Project/colab/MCI_cpac_outputs_ants_mean_v4/output/{PIPELINE_NAME}/",
}
#MODES_PATH = "/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA/sweep_K8_modes.nii.gz"  # old, unadjusted-clustering K=8
MODES_PATH = "/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA/updated_KM2_final/sweep_K8_modes.nii.gz"  # committed: age/sex-adjusted K=8
# The paper's labels (PHASE2_RESULTS_FINAL3) were made with this file; a byte-identical frozen copy is kept as
# PHASE2_RESULTS_FINAL3/global_regress_joint/adjK8agesex/modes_K8_frozen.nii.gz: point MODES_PATH there to reproduce them.
GROUP_MASK_PATH = os.environ.get('FSLDIR', '/data/sw/fsl-6.0.6.4') + '/data/standard/MNI152_T1_2mm_brain_mask.nii.gz'
#GROUP_MASK_PATH = '/home/veronese/Project/colab/ADNI4/cortex_mask_schaefer200.nii.gz'
OUTPUT_DIR_BASE = "/home/veronese/Project/colab/ADNI4/PHASE2_RESULTS_FINAL3/"
TR         = 1.5
BP_HIGH    = 0.10   # Hz
NORMALIZATION = "zscore"  # or "meancenter"

# --- mode-extraction method flag ------------------------------------------
# "independent"         : original behaviour — each mode's temporal signature
#                          is projected independently (tau_raw = modes_u.T @ fmri_z).
#                          Kept so earlier results stay exactly reproducible.
# "global_regress_joint": Mode at GLOBAL_MODE_IDX (the global-synchronization
#                          mode) is projected and regressed out of the BOLD
#                          FIRST, GSR-style, as a nuisance step. The remaining
#                          K-1 modes are then extracted with a SINGLE joint
#                          multiple regression on the residual (not a sequential
#                          chain), so none of modes 2..K gets an arbitrary
#                          "first pick" of shared spatial variance.
MODE_EXTRACTION = "global_regress_joint"   # <-- flip to "independent" to reproduce old runs
GLOBAL_MODE_IDX = 0   # index of Mode 1 (global sync. mode) in MODES_PATH's 4th dim
                       # — VERIFY this matches your established Mode-1..8 ordering before running

# Outputs are split per method so independent/global_regress_joint runs never
# collide or overwrite each other, and can be compared side by side.
# Outputs are split per method AND per modes-source, so switching MODES_PATH
# (e.g. old unadjusted K=8 vs. new age/sex-adjusted K=8) can never silently
# mix with, or get skip-if-exists'd against, incompatible prior results.
MODES_TAG = "adjK8agesex"   # bump this if MODES_PATH changes again
OUTPUT_DIR = os.path.join(OUTPUT_DIR_BASE, MODE_EXTRACTION, MODES_TAG)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def parse_subject_info(fname):
    """
    Parse BIDS filename → (run_id, subject, session).
    e.g., sub-XXXSYYYY_ses-init_task-rest... -> ('XXXSYYYY_init', 'XXXSYYYY', 'init')
    """
    base    = os.path.basename(fname)
    parts   = base.split('_')
    subject = parts[0].replace('sub-', '')
    session = parts[1].replace('ses-', '')
    run_id  = f"{subject}_{session}"
    return run_id, subject, session


def zscore_rows(x):
    """z-score each row across time (axis=1); guards against zero-variance rows."""
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return (x - mu) / sd


def extract_tau(fmri_z, modes_u, method, global_idx):
    """
    fmri_z  : (V, T) z-scored voxel timeseries
    modes_u : (V, K) spatially unit-normalised mode maps
    Returns tau_raw : (K, T)
    """
    K = modes_u.shape[1]

    if method == "independent":
        return modes_u.T @ fmri_z                       # (K, T) — original behaviour

    if method == "global_regress_joint":
        g    = global_idx
        rest = [k for k in range(K) if k != g]

        # 1) global mode: single-regressor projection. Since modes_u columns
        #    are unit-norm, this projection already equals the OLS coefficient,
        #    so it's identical to what "independent" would give for mode g.
        tau_g_raw = modes_u[:, [g]].T @ fmri_z           # (1, T)
        tau_g_z   = zscore_rows(tau_g_raw)

        # 2) regress the global mode's timecourse out of every voxel's BOLD
        #    (temporal GLM per voxel: fmri_z(v,:) = a + b*tau_g_z(t) + resid)
        T = fmri_z.shape[1]
        X = np.column_stack([np.ones(T), tau_g_z.ravel()])           # (T, 2)
        beta, *_ = np.linalg.lstsq(X, fmri_z.T, rcond=None)          # (2, V)
        fmri_resid = (fmri_z.T - X @ beta).T                         # (V, T)

        # 3) remaining K-1 modes: ONE joint multiple regression on the
        #    residual — all extracted simultaneously, no order imposed
        modes_rest = modes_u[:, rest]                                # (V, K-1)
        tau_rest_raw, *_ = np.linalg.lstsq(modes_rest, fmri_resid, rcond=None)  # (K-1, T)

        tau_raw = np.zeros((K, T))
        tau_raw[g]    = tau_g_raw
        tau_raw[rest] = tau_rest_raw
        return tau_raw

    raise ValueError(f"Unknown MODE_EXTRACTION: {method}")


def load_and_project(fmri_path, group_mask_path, modes_4d,
                     modes_affine, tr, bp_high=0.10,
                     normalization="zscore",
                     mode_extraction="independent", global_mode_idx=0):
    img   = nib.load(fmri_path)
    fmri  = img.get_fdata(dtype=np.float32)
    mask_img  = nib.load(group_mask_path)
    mask = mask_img.get_fdata() > 0.5
    if not np.allclose(img.affine, mask_img.affine, atol=1e-3):
        raise ValueError(f"fMRI/mask affine mismatch for {fmri_path}")
    if modes_4d.shape[:3] != mask.shape:
        raise ValueError(f"Modes grid {modes_4d.shape[:3]} != mask grid {mask.shape}")
    if not np.allclose(modes_affine, mask_img.affine, atol=1e-3):
        raise ValueError(f"Modes/mask affine mismatch")

    fmri_2d  = fmri[mask].astype(np.float64)      # (V, T)
    modes_2d = modes_4d[mask].astype(np.float64)  # (V, K)

    if normalization == "zscore":
        mu, sd = fmri_2d.mean(1, keepdims=True), fmri_2d.std(1, keepdims=True)
        sd[sd < 1e-10] = 1.0
        fmri_z = (fmri_2d - mu) / sd
    elif normalization == "meancenter":
        fmri_z = fmri_2d - fmri_2d.mean(axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown normalization: {normalization}")

    # Unit-normalise modes spatially
    norms = np.linalg.norm(modes_2d, axis=0, keepdims=True)
    norms[norms < 1e-12] = 1.0
    modes_u = modes_2d / norms                    # (V, K)

    # ── temporal signature extraction (method-dependent) ──────────────
    tau_raw = extract_tau(fmri_z, modes_u, mode_extraction, global_mode_idx)
    tau_z   = zscore_rows(tau_raw)

    # ── mode-label assignment: ALWAYS computed from the ORIGINAL data,
    #    independent of MODE_EXTRACTION, so FO/dwell-time results (incl. the
    #    Mode 1 finding) stay reproducible no matter which method is active ──
    fmri_z_norms = np.linalg.norm(fmri_z, axis=0, keepdims=True)
    fmri_z_norms[fmri_z_norms < 1e-12] = 1.0
    fmri_z_unit  = fmri_z / fmri_z_norms
    cosine_sim   = modes_u.T @ fmri_z_unit         # (K, T)
    labels       = np.argmax(np.abs(cosine_sim), axis=0).astype(np.int32)

    # Inter-mode FC — computed on the method-dependent tau_z
    fc = np.corrcoef(tau_z)

    # Power spectra (Welch) — peak search up to bp_high
    K, T    = tau_z.shape
    fs      = 1.0 / tr
    nperseg = min(T // 2, 256)
    freqs, psds, peaks = None, [], []
    for k in range(K):
        f, pxx = sp_signal.welch(tau_z[k], fs=fs, nperseg=nperseg)
        psds.append(pxx)
        if freqs is None:
            freqs = f
        band = (f >= 0.01) & (f <= bp_high)        # ← 0.10 Hz ceiling
        peaks.append(float(f[band][np.argmax(pxx[band])]) if band.any() else float("nan"))

    return tau_raw, tau_z, labels, fc, freqs, np.array(psds), np.array(peaks)


# Main
def main():
    print(f"Loading LEiDA K=8 modes ...  (MODE_EXTRACTION = '{MODE_EXTRACTION}')")
    img_modes = nib.load(MODES_PATH)
    modes_4d  = img_modes.get_fdata()
    modes_affine    = img_modes.affine
    K = modes_4d.shape[3]
    print(f"  Modes array: {modes_4d.shape}  ({K} modes)")
    print(f"  Output dir : {OUTPUT_DIR}\n")

    fmri_files = []
    for group, d in CPAC_DIRS.items():
        search_pattern = os.path.join(d, "sub-*", "ses-*", "func", "*space-MNI152NLin6ASym_desc-preproc_bold.nii.gz")
        found = sorted(glob(search_pattern))
        print(f"  {group} Directory: {len(found)} files found")

        for filepath in found:
            fmri_files.append((filepath, group))

    print(f"\nTotal: {len(fmri_files)} files across {len(CPAC_DIRS)} groups\n")

    done, skipped, failed = [], [], []
    for fmri_path, group in fmri_files:
        run_id, subject, session = parse_subject_info(fmri_path)
        out_dir = os.path.join(OUTPUT_DIR, run_id)
        pfx     = os.path.join(out_dir, run_id)
        if os.path.exists(f"{pfx}_tau_zscore.npy"):
            print(f"[SKIP] {run_id}")
            skipped.append(run_id)
            continue
        os.makedirs(out_dir, exist_ok=True)
        print(f"[+] {run_id}  ({group})", end=" ... ", flush=True)
        try:
            tau_raw, tau_z, labels, fc, freqs, psd, peaks = \
                load_and_project(fmri_path, GROUP_MASK_PATH, modes_4d, modes_affine, TR,
                                 bp_high=BP_HIGH, normalization=NORMALIZATION,
                                 mode_extraction=MODE_EXTRACTION, global_mode_idx=GLOBAL_MODE_IDX)
            np.save(f"{pfx}_tau_raw.npy",     tau_raw)
            np.save(f"{pfx}_tau_zscore.npy",  tau_z)
            np.save(f"{pfx}_mode_labels.npy", labels)
            np.save(f"{pfx}_fc_modes.npy",    fc)
            np.save(f"{pfx}_psd.npy",         psd)
            np.save(f"{pfx}_psd_freqs.npy",   freqs)
            fo   = np.array([np.mean(labels == k) for k in range(K)])
            meta = {
                "run_id"          : run_id,
                "subject"         : subject,
                "session"         : session,
                "group"           : group,
                "tr"              : TR,
                "n_modes"         : K,
                "n_timepoints"    : int(tau_z.shape[1]),
                "bandpass_hz"     : [0.01, BP_HIGH],
                "wm_csf_regr"     : False,
                "mode_extraction" : MODE_EXTRACTION,
                "modes_path"      : MODES_PATH,
                "global_mode_idx" : GLOBAL_MODE_IDX if MODE_EXTRACTION == "global_regress_joint" else None,
                "peak_freqs_hz"   : peaks.tolist(),
                "fractional_occ"  : fo.tolist(),
            }
            with open(f"{pfx}_meta.json", "w") as fh:
                json.dump(meta, fh, indent=2)
            print(f"done  |  FO: {np.round(fo, 3)}")
            done.append(run_id)
        except Exception as e:
            print(f"FAILED — {e}")
            failed.append((run_id, str(e)))
    print(f"\n── Summary ───────────────────────────────")
    print(f"  Done:    {len(done)}")
    print(f"  Skipped: {len(skipped)}")
    print(f"  Failed:  {len(failed)}")
    for s, e in failed:
        print(f"    {s}: {e}")


if __name__ == "__main__":
    main()