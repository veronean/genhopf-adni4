# leida_sweep.py
import os
import glob
import numpy as np
import nibabel as nib
import pandas as pd
from scipy import stats as sstats
from scipy.optimize import linear_sum_assignment

from LEiDA import (
    spherical_kmeans_replicates,
    spatial_roughness,
    MNI_MASK_PATH,
)

OUTPUT_DIR = "/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA/updated_KM2_final"
CACHE_DIR = "/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA"
MOTION_CSV = "/home/veronese/Project/colab/ADNI4/motion_qc_report_ALL.csv"
BIDS_DIRS = {
    '/data/veronese/ADNI4_BIDS/':     'CN',
    '/data/veronese/ADNI4_BIDS_MCI/': 'MCI',
}


def select_best_clustering(V1_pooled, mask_data, mask_img, n_clusters,
                            n_replicates=100, keep_top=5, batch_size=2048, base_seed=42):
    """Runs replicates, picks the lowest-roughness candidate among the
    lowest-inertia ones, sorts by occupancy, and relabels consistently.
    This is exactly the logic from your main(), generalized to any K."""
    top_rep = spherical_kmeans_replicates(
        V1_pooled, n_clusters=n_clusters, n_replicates=n_replicates,
        batch_size=batch_size, base_seed=base_seed, keep_top=keep_top
    )

    best_roughness = np.inf
    final_best = None
    for rank, (inertia, centroids, labels, counts) in enumerate(top_rep):
        mean_roughness = 0.0
        for k in range(n_clusters):
            mode_vol = np.zeros(mask_img.shape, dtype=np.float32)
            mode_vol[mask_data] = centroids[k, :]
            mean_roughness += spatial_roughness(mode_vol, mask_data)
        mean_roughness /= n_clusters
        print(f"    K={n_clusters}  Rank {rank+1} (Inertia {inertia:.2f}) -> Roughness: {mean_roughness:.6f}")
        if mean_roughness < best_roughness:
            best_roughness = mean_roughness
            final_best = (centroids, labels, counts)

    centroids, labels, occupancy = final_best

    # Sort by occupancy and relabel consistently (same fix as your main())
    sort_idx = np.argsort(occupancy)[::-1]
    centroids_sorted = centroids[sort_idx]
    inverse_map = np.zeros(n_clusters, dtype=np.int32)
    for new_idx, old_idx in enumerate(sort_idx):
        inverse_map[old_idx] = new_idx
    labels_sorted = inverse_map[labels]
    occupancy_sorted = occupancy[sort_idx]

    return centroids_sorted, labels_sorted, occupancy_sorted


def fractional_occupancy(labels, scan_num, K):
    n_subjects = scan_num.max()
    P = np.zeros((n_subjects, K))
    for s in range(1, n_subjects + 1):
        mask = scan_num == s
        for c in range(K):
            P[s - 1, c] = np.mean(labels[mask] == c)
    return P


def dwell_time(labels, scan_num, K, tr):
    """
    Mean dwell time (seconds) per state per scan: average length of
    contiguous runs in that state within a scan. 0 if the state never
    occurs in that scan (matches the convention fractional_occupancy
    already uses for absent states).
    """
    n_scans = scan_num.max()
    D = np.full((n_scans, K), np.nan)
    for s in range(1, n_scans + 1):
        seq = labels[scan_num == s]
        for c in range(K):
            in_state = (seq == c).astype(int)
            if in_state.sum() == 0:
                continue
            diff = np.diff(np.concatenate([[0], in_state, [0]]))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            D[s - 1, c] = (ends - starts).mean() * tr
    return D


def transition_matrix(labels, scan_num, K, norm="row"):
    """norm='row'  : P(j | i), rows sum to 1, NaN row if state i never occurs in the scan
       norm='joint': P(i -> j) over all transitions in the scan (old behaviour)"""
    n_scans = scan_num.max()
    T = np.full((n_scans, K, K), np.nan)
    for s in range(1, n_scans + 1):
        seq = labels[scan_num == s]
        counts = np.zeros((K, K))
        np.add.at(counts, (seq[:-1], seq[1:]), 1)
        if norm == "joint":
            T[s - 1] = counts / counts.sum() if counts.sum() > 0 else 0.0
        else:
            rs = counts.sum(axis=1, keepdims=True)
            T[s - 1] = np.divide(counts, rs, out=np.full_like(counts, np.nan), where=rs > 0)
    return T


def hedges_g(a, b):
    n1, n2 = len(a), len(b)
    s_pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return abs(a.mean() - b.mean()) / s_pooled if s_pooled > 0 else np.nan


def permutation_test(a, b, n_permutations=10000, seed=42):
    rng = np.random.default_rng(seed)
    levene_p = sstats.levene(a, b).pvalue
    equal_var = levene_p >= 0.05

    observed = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    n1 = len(a)

    null_diffs = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(pooled)
        null_diffs[i] = perm[:n1].mean() - perm[n1:].mean()

    p_two_sided = np.mean(np.abs(null_diffs) >= abs(observed))
    eff = hedges_g(a, b)
    return p_two_sided, eff, levene_p, equal_var


def run_k_sweep(V1_pooled, mask_data, mask_img, scan_num, scan_group, k_values,
                 n_replicates=20, keep_top=5, n_permutations=10000, save_outputs=True):
    is_cn = np.asarray(scan_group) == 'CN'
    results = []

    for K in k_values:
        print(f"\n=== K={K} ===")
        centroids, labels, occupancy = select_best_clustering(
            V1_pooled, mask_data, mask_img, n_clusters=K,
            n_replicates=n_replicates, keep_top=keep_top
        )

        if save_outputs:
            out_volume = np.zeros(mask_img.shape + (K,), dtype=np.float32)
            for k in range(K):
                out_volume[mask_data, k] = centroids[k, :]
            out_img = nib.Nifti1Image(out_volume, mask_img.affine, mask_img.header)
            nib.save(out_img, os.path.join(OUTPUT_DIR, f"sweep_K{K}_modes.nii.gz"))
            np.save(os.path.join(OUTPUT_DIR, f"sweep_K{K}_labels.npy"), labels)

        P = fractional_occupancy(labels, scan_num, K)
        P_cn, P_mci = P[is_cn], P[~is_cn]

        for c in range(K):
            p_val, eff, levene_p, equal_var = permutation_test(
                P_cn[:, c], P_mci[:, c], n_permutations=n_permutations
            )
            results.append({
                "K": K, "state": c + 1, "p_value": p_val, "effect_size": eff,
                "levene_p": levene_p, "equal_var": equal_var,
                "occupancy_CN": P_cn[:, c].mean(), "occupancy_MCI": P_mci[:, c].mean(),
            })
            print(f"  State {c+1}: p={p_val:.4f}  g={eff:.2f}")

    return results

def load_cosine_labels_aligned(scan_run_ids, scan_num, phase2_dir):
    out = np.empty(len(scan_num), dtype=np.int32)
    for s, rid in enumerate(scan_run_ids, start=1):
        rid = str(rid)
        cos = np.load(os.path.join(phase2_dir, rid, f"{rid}_mode_labels.npy"))
        idx = np.where(scan_num == s)[0]
        d = len(cos) - len(idx)
        if d < 0 or d % 2:
            raise ValueError(f"{rid}: {len(cos)} BOLD frames vs {len(idx)} LEiDA timepoints")
        out[idx] = cos[d // 2 : len(cos) - d // 2]   # assumes symmetric edge trimming
    return out

# ── Covariate regression (pre-clustering) ─────────────────────────────────
def load_scan_covariates(scan_run_ids, bids_dirs, motion_csv, regress_motion):
    """
    Build a (n_scans,) covariate table aligned to scan_run_ids, at RUN-level
    granularity (not aggregated across a subject's sessions like the ANCOVA
    script does), since each pooled scan index needs its own session's values.
    """
    run_ids = [str(r) for r in scan_run_ids]
    run_id_set = set(run_ids)

    rows = []
    for bids_dir, diagnosis in bids_dirs.items():
        participants_file = os.path.join(bids_dir, 'participants.tsv')
        participants_data = {}
        if os.path.exists(participants_file):
            p_df = pd.read_csv(participants_file, sep='\t')
            if 'participant_id' in p_df.columns:
                p_df['clean_id'] = p_df['participant_id'].str.replace('sub-', '')
                participants_data = p_df.set_index('clean_id').to_dict('index')

        for subj_dir in glob.glob(os.path.join(bids_dir, 'sub-*')):
            sub_id = os.path.basename(subj_dir).replace('sub-', '')
            sex = participants_data.get(sub_id, {}).get('sex', np.nan)

            ses_file = os.path.join(bids_dir, f'sub-{sub_id}', f'sub-{sub_id}_sessions.tsv')
            if not os.path.exists(ses_file):
                continue
            ses_df = pd.read_csv(ses_file, sep='\t')
            for _, row in ses_df.iterrows():
                session = str(row['session_id']).replace('ses-', '')
                run_id = f"{sub_id}_{session}"
                if run_id not in run_id_set:
                    continue
                rows.append({'run_id': run_id, 'age': row.get('age', np.nan), 'sex': sex})

    demo_df = pd.DataFrame(rows).drop_duplicates(subset='run_id').set_index('run_id')

    cov = pd.DataFrame(index=run_ids)
    cov['age'] = demo_df.reindex(run_ids)['age'].values
    cov['sex'] = demo_df.reindex(run_ids)['sex'].values

    if regress_motion:
        motion_df = pd.read_csv(motion_csv)
        motion_df['run_id'] = motion_df['subject'].astype(str) + '_' + motion_df['session'].astype(str)
        motion_df = motion_df.drop_duplicates(subset='run_id').set_index('run_id')
        cov['motion'] = motion_df['mean_fd'].reindex(run_ids).values

    return cov


def regress_out_covariates(V1_pooled, scan_num, scan_group, scan_run_ids,
                            cov_df, voxel_batch=4000, keep_grand_mean=False):
    """
    Removes the linear age/sex(/motion) contribution from every voxel's
    pooled eigenvector timeseries (a per-voxel GLM across all pooled
    timepoints, using each timepoint's scan-level covariate value), then
    re-normalizes each timepoint back to unit L2 norm.

    Scans with any missing required covariate are EXCLUDED entirely
    (complete-case), matching the philosophy already used in the ANCOVA
    script. Returns filtered+adjusted (V1_adj, scan_num_new, scan_group_new,
    scan_run_ids_new).

    V1_adj is held fully in RAM (an ordinary ndarray, not a memmap) — it's a
    disposable, one-off intermediate for this screening run, so there's no
    reason to duplicate the ~14GB original cache on disk. Needs enough free
    RAM in the job for (T_kept x V) float32 — check your SLURM --mem before
    running if T_kept/V are large.
    """

    n_scans = len(scan_group)
    assert len(scan_run_ids) == n_scans

    sex_code = cov_df['sex'].astype(str).str.upper().str[0].map({'F': 1.0, 'M': 0.0})
    design_cols = {'age': cov_df['age'].values.astype(float), 'sex': sex_code.values.astype(float)}
    if 'motion' in cov_df.columns:
        design_cols['motion'] = cov_df['motion'].values.astype(float)

    complete = np.ones(n_scans, dtype=bool)
    for col in design_cols.values():
        complete &= ~np.isnan(col)

    n_excluded = int((~complete).sum())
    if n_excluded:
        excluded_ids = [str(scan_run_ids[i]) for i in range(n_scans) if not complete[i]]
        print(f"[covariate regression] excluding {n_excluded}/{n_scans} scans "
              f"with missing covariates: {excluded_ids}")

    keep_scan_old_idx = np.where(complete)[0]                          # 0-based old scan idx
    old_to_new = -np.ones(n_scans, dtype=np.int64)
    old_to_new[keep_scan_old_idx] = np.arange(len(keep_scan_old_idx))

    # scan_num is 1-indexed in the existing pipeline
    row_keep_mask = np.isin(scan_num - 1, keep_scan_old_idx)
    kept_row_idx = np.where(row_keep_mask)[0]
    scan_num_new = old_to_new[scan_num[kept_row_idx] - 1] + 1           # back to 1-indexed
    scan_group_new = np.asarray(scan_group)[keep_scan_old_idx]
    scan_run_ids_new = np.asarray(scan_run_ids)[keep_scan_old_idx]

    T_kept = int(len(kept_row_idx))
    if T_kept == 0:
        raise RuntimeError("No timepoints left after excluding scans with missing covariates.")
    print(f"[covariate regression] keeping {T_kept}/{len(scan_num)} timepoints "
          f"across {len(keep_scan_old_idx)}/{n_scans} scans")

    per_scan_design = np.column_stack([design_cols[k] for k in design_cols])   # (n_scans, p)
    per_scan_design_kept = per_scan_design[keep_scan_old_idx]                  # (n_kept_scans, p)
    X_full = np.column_stack([np.ones(T_kept), per_scan_design_kept[scan_num_new - 1]])  # (T_kept, p+1)
    XtX_inv_Xt = np.linalg.pinv(X_full)     # (p+1, T_kept), computed once, reused per voxel batch

    V = V1_pooled.shape[1]
    approx_gb = T_kept * V * 4 / 1e9
    print(f"[covariate regression] holding adjusted eigenvectors in RAM: "
          f"~{approx_gb:.1f} GB ({T_kept} x {V} float32)")
    V1_adj = np.empty((T_kept, V), dtype=np.float32)

    if keep_grand_mean:
        X_sub = X_full[:, 1:] - X_full[:, 1:].mean(axis=0)   # centred covariates only

    for start in range(0, V, voxel_batch):
        end = min(start + voxel_batch, V)
        block = np.asarray(V1_pooled[kept_row_idx, start:end], dtype=np.float64)  # (T_kept, batch)
        beta = XtX_inv_Xt @ block                                                 # (p+1, batch)
        resid = block - (X_sub @ beta[1:] if keep_grand_mean else X_full @ beta)
        V1_adj[:, start:end] = resid.astype(np.float32)
        print(f"  regressed voxels {start}:{end}/{V}", end='\r')
    print()

    # re-normalize each timepoint row to unit L2 norm — spherical k-means
    # expects unit-norm eigenvectors; harmless if it already normalizes
    # internally, but confirm that before trusting this blindly either way.
    row_norms = np.zeros(T_kept, dtype=np.float64)
    for start in range(0, V, voxel_batch):
        end = min(start + voxel_batch, V)
        row_norms += np.sum(np.asarray(V1_adj[:, start:end], dtype=np.float64) ** 2, axis=1)
    row_norms = np.sqrt(row_norms)
    row_norms[row_norms < 1e-12] = 1.0
    for start in range(0, V, voxel_batch):
        end = min(start + voxel_batch, V)
        V1_adj[:, start:end] = (np.asarray(V1_adj[:, start:end], dtype=np.float64)
                                 / row_norms[:, None]).astype(np.float32)

    np.save(os.path.join(OUTPUT_DIR, f"scan_run_ids_adj.npy"), scan_run_ids_new)

    return V1_adj, scan_num_new, scan_group_new, scan_run_ids_new

# ── K-selection utilities (need only the saved sweep_K*_modes/labels files) ──
def load_sweep_run(k_values, mask_data, out_dir=OUTPUT_DIR):
    run = {}
    for K in k_values:
        vol = nib.load(os.path.join(out_dir, f"sweep_K{K}_modes.nii.gz")).get_fdata()
        centroids = vol[mask_data].T.astype(np.float64)                      # (K, V)
        labels = np.load(os.path.join(out_dir, f"sweep_K{K}_labels.npy"))
        run[K] = (centroids, labels)
    return run


def mode_quality(centroids, labels, K):
    """Group-blind checks: redundancy between modes and rarest-mode occupancy."""
    C = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    R = C @ C.T
    np.fill_diagonal(R, 0)
    occ = np.bincount(labels, minlength=K) / len(labels)
    return dict(K=K, max_abs_r=np.abs(R).max(), max_r=R.max(), min_occ=occ.min())


def subject_metrics(labels, scan_num, scan_run_ids, scan_group, K, tr=1.5):
    """Per-scan FO/dwell -> one row per unique subject (sessions averaged)."""
    subj = np.array([str(r).split('_')[0] for r in scan_run_ids])
    uniq = np.array(sorted(set(subj)))
    P = fractional_occupancy(labels, scan_num, K)
    D = dwell_time(labels, scan_num, K, tr)
    fo = np.stack([np.nanmean(P[subj == s], axis=0) for s in uniq])
    dw = np.stack([np.nanmean(D[subj == s], axis=0) for s in uniq])
    grp = np.array([np.asarray(scan_group)[np.where(subj == s)[0][0]] for s in uniq])
    return uniq, grp, fo, dw


def welch_t(X, m):
    a, b = X[m], X[~m]
    na, nb = np.sum(~np.isnan(a), axis=0), np.sum(~np.isnan(b), axis=0)
    va, vb = np.nanvar(a, axis=0, ddof=1), np.nanvar(b, axis=0, ddof=1)
    return (np.nanmean(a, axis=0) - np.nanmean(b, axis=0)) / np.sqrt(va / na + vb / nb)


def max_stat_across_K(run, scan_num, scan_run_ids, scan_group, tr=1.5,
                      metrics=("fo", "dwell"), n_perm=10000, seed=0):
    """Family-wise p for every (K, state, metric): permute CN/MCI across subjects,
    keep the max |t| over ALL columns each time. Labels don't depend on diagnosis,
    so nothing is re-clustered."""
    cols, names = [], []
    for K, (_, labels) in run.items():
        uniq, grp, fo, dw = subject_metrics(labels, scan_num, scan_run_ids, scan_group, K, tr)
        for name, arr in (("fo", fo), ("dwell", dw)):
            if name in metrics:
                cols.append(arr)
                names += [(K, c + 1, name) for c in range(K)]
    X = np.hstack(cols)
    is_cn = grp == "CN"
    t_obs = np.nan_to_num(welch_t(X, is_cn))
    rng = np.random.default_rng(seed)
    null_max = np.array([np.nanmax(np.abs(welch_t(X, rng.permutation(is_cn))))
                         for _ in range(n_perm)])
    p_fwe = (1 + (null_max[:, None] >= np.abs(t_obs)).sum(axis=0)) / (1 + n_perm)
    df = pd.DataFrame(names, columns=["K", "state", "metric"])
    df["t_CN_minus_MCI"] = t_obs          # signed, unlike Hedges' g above
    df["p_fwe"] = p_fwe
    return df.sort_values("p_fwe")


def split_half_stability(V1, scan_num, scan_run_ids, scan_group, K,
                         n_splits=3, n_replicates=10, time_stride=2, seed=0):
    """Cluster two subject-halves (stratified by group, sessions kept together),
    match centroids with the Hungarian algorithm, return (mean, worst) matched cosine."""
    subj_of_scan = np.array([str(r).split('_')[0] for r in scan_run_ids])
    grp_of_subj = dict(zip(subj_of_scan, scan_group))
    by_grp = {g: np.array(sorted(s for s in grp_of_subj if grp_of_subj[s] == g))
              for g in ('CN', 'MCI')}
    subj_of_row = subj_of_scan[scan_num - 1]
    rng, out = np.random.default_rng(seed), []
    for i in range(n_splits):
        A = np.concatenate([rng.permutation(v)[:len(v) // 2] for v in by_grp.values()])
        in_A = np.isin(subj_of_row, A)
        cents = []
        for rows in (in_A, ~in_A):
            idx = np.where(rows)[0][::time_stride]       # stride: consecutive TRs are autocorrelated
            X = np.asarray(V1[idx])
            top = spherical_kmeans_replicates(X, n_clusters=K, n_replicates=n_replicates,
                                               batch_size=2048, base_seed=seed + i, keep_top=1)
            c = top[0][1]
            cents.append(c / np.linalg.norm(c, axis=1, keepdims=True))
        C = cents[0] @ cents[1].T                        # use np.abs(C) if eigenvector sign is arbitrary
        r, c = linear_sum_assignment(-C)
        out.append((C[r, c].mean(), C[r, c].min()))
    return np.mean(out, axis=0)

if __name__ == "__main__":
    RUN = ("sweep", "k_quality")
    #RUN = ("sweep", "k_quality", "k_maxT")
    #RUN = ("k_stability",)
    K_VALUES       = [8]
    N_REPLICATES   = 200
    N_PERMUTATIONS = 1000
    SAVE_OUTPUTS   = True

    ADJUST_COVARIATES = True    # regress age/sex out of pooled eigenvectors before clustering
    REGRESS_MOTION    = False   # also regress out mean framewise displacement (only if ADJUST_COVARIATES)
    KEEP_GRAND_MEAN   = True

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # where k_quality / k_maxT read the saved sweep from (default: the sweep just made).
    # For the old mean-removed run use LOAD_DIR=".../CUSTOM_LEIDA/updated", LOAD_TAG="".
    LOAD_DIR = OUTPUT_DIR

    scan_num     = np.load(os.path.join(CACHE_DIR, "scan_num.npy"))
    scan_group   = np.load(os.path.join(CACHE_DIR, "scan_group.npy"))
    scan_run_ids = np.load(os.path.join(CACHE_DIR, "scan_run_ids.npy"))
    mask_img  = nib.load(MNI_MASK_PATH)
    mask_data = mask_img.get_fdata() > 0

    if {"sweep", "k_stability"} & set(RUN):
        T, V_voxels = np.load(os.path.join(CACHE_DIR, "V1_cache_8mm_shape.npy"))
        V1_pooled = np.memmap(os.path.join(CACHE_DIR, "V1_cache_8mm.dat"),
                               dtype=np.float32, mode='r', shape=(int(T), int(V_voxels)))
        if ADJUST_COVARIATES:
            cov_df = load_scan_covariates(scan_run_ids, BIDS_DIRS, MOTION_CSV, REGRESS_MOTION)
            V1_pooled, scan_num, scan_group, scan_run_ids = regress_out_covariates(
                V1_pooled, scan_num, scan_group, scan_run_ids, cov_df, 
                keep_grand_mean=KEEP_GRAND_MEAN)

    if "sweep" in RUN:
        raw = run_k_sweep(V1_pooled, mask_data, mask_img, scan_num, scan_group,
                          k_values=K_VALUES, n_replicates=N_REPLICATES, keep_top=5,
                          n_permutations=N_PERMUTATIONS, save_outputs=SAVE_OUTPUTS)
        pd.DataFrame(raw).to_csv(os.path.join(OUTPUT_DIR, f"k_sweep_screening_results.csv"),
                                 index=False)      # scan-level p-values: ignore for K choice

    if {"k_quality", "k_maxT"} & set(RUN):
        run = load_sweep_run(K_VALUES, mask_data, out_dir=LOAD_DIR)
        for K, (_, lab) in run.items():
            assert len(lab) == len(scan_num), f"K={K}: labels/scan_num length mismatch"
        if "k_quality" in RUN:
            q = pd.DataFrame([mode_quality(c, l, K) for K, (c, l) in run.items()])
            print(q.round(3).to_string(index=False))
            q.to_csv(os.path.join(OUTPUT_DIR, f"k_quality.csv"), index=False)
        if "k_maxT" in RUN:
            dfm = max_stat_across_K(run, scan_num, scan_run_ids, scan_group, n_perm=10000)
            print(dfm.head(15).to_string(index=False))
            dfm.to_csv(os.path.join(OUTPUT_DIR, f"k_maxT.csv"), index=False)

    if "k_stability" in RUN:
        rows = [(K, *split_half_stability(V1_pooled, scan_num, scan_run_ids, scan_group, K))
                for K in K_VALUES]
        st = pd.DataFrame(rows, columns=["K", "split_half_mean_cos", "split_half_worst_cos"])
        print(st.round(3).to_string(index=False))
        st.to_csv(os.path.join(OUTPUT_DIR, f"k_stability.csv"), index=False)