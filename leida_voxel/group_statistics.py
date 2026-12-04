import os, sys, glob, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, chi2_contingency, kruskal
from statsmodels.stats.multitest import fdrcorrection
import statsmodels.formula.api as smf
from neuroCombat import neuroCombat

sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from leida_sweep import permutation_test

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
OUTPUT_DIR  = "/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA/"
RESULTS_DIR = "/home/veronese/Project/colab/ADNI4/PHASE4_RESULTS/"   # phase-4 metrics from the FINAL3 labels
MOTION_CSV  = "/home/veronese/Project/colab/ADNI4/motion_qc_report_ALL.csv"
BIDS_DIRS   = ["/data/veronese/ADNI4_BIDS/", "/data/veronese/ADNI4_BIDS_MCI/"]
K = 8

TARGET            = "both"            # "fo" | "dwell" | "both"
TARGET_MODE       = 1
ADJUST_FOR_MOTION = True

HARMONIZE         = "combat"        # "none" | "covariate" | "combat"
BATCH_LEVEL       = "manufacturer"  # "manufacturer" | "model" | "serial"
MIN_PER_BATCH     = 3
COMBAT_EB         = True            # main analysis; False = sensitivity analysis
COMBAT_MEAN_ONLY  = False
HARMONIZE_TRANSITIONS = True

MAX_PLAUSIBLE_AGE = None             # ages above this threshold -> missing (None = no check)

SUFFIX = (f"{TARGET}_m{TARGET_MODE}_{'motion_adj' if ADJUST_FOR_MOTION else 'no_motion'}_{HARMONIZE}"
          + (f"-{BATCH_LEVEL}" if HARMONIZE != "none" else ""))
if HARMONIZE == "combat" and not COMBAT_EB:          # sensitivity runs do not overwrite the main one
    SUFFIX += "_noEB"
if HARMONIZE == "combat" and COMBAT_MEAN_ONLY:
    SUFFIX += "_meanonly"

FO_COLS = [f"fo_mode{k+1}" for k in range(K)]
DW_COLS = [f"dwell_mode{k+1}" for k in range(K)]
T_COLS  = [f"T_{i+1}_{j+1}" for i in range(K) for j in range(K)]

# ---------------------------------------------------------------------------
# 1) Subject-level metrics + transition matrices
# ---------------------------------------------------------------------------
metrics = pd.read_csv(os.path.join(RESULTS_DIR, "phase4_metrics_per_subject.csv"))
metrics["subject_id"] = metrics["subject_id"].astype(str)

T_rows, missing_T = [], []
for sid in metrics["subject_id"]:
    p = os.path.join(RESULTS_DIR, f"{sid}_transition_matrix_avg.npy")
    if os.path.exists(p):
        T_rows.append(np.load(p).ravel())
    else:
        T_rows.append(np.full(K * K, np.nan)); missing_T.append(sid)
if missing_T:
    print(f"WARNING: {len(missing_T)} subjects without transition matrix (excluded)")
metrics = pd.concat([metrics.reset_index(drop=True),
                     pd.DataFrame(np.vstack(T_rows), columns=T_COLS)], axis=1)

# runs used = those in phase 4 (exclusions already applied there)
sess = pd.read_csv(os.path.join(RESULTS_DIR, "phase4_metrics_per_session.csv"))
run_id_set = set(sess["session_id"].astype(str))
print(f"Runs in phase 4: {len(run_id_set)} | subjects: {len(metrics)}")

# ---------------------------------------------------------------------------
# 2) Per-run demographics + scanner info (BIDS sessions.tsv + bold.json)
# ---------------------------------------------------------------------------
def read_run_info(bids_dirs, run_id_set):
    rows = []
    for bids_dir in bids_dirs:
        part = {}
        pf = os.path.join(bids_dir, "participants.tsv")
        if os.path.exists(pf):
            p_df = pd.read_csv(pf, sep="\t")
            p_df["clean_id"] = p_df["participant_id"].astype(str).str.replace("sub-", "", regex=False)
            part = p_df.set_index("clean_id").to_dict("index")
        for subj_dir in sorted(glob.glob(os.path.join(bids_dir, "sub-*"))):
            sub = os.path.basename(subj_dir).replace("sub-", "")
            sf = os.path.join(subj_dir, f"sub-{sub}_sessions.tsv")
            if not os.path.exists(sf):
                continue
            for _, r in pd.read_csv(sf, sep="\t").iterrows():
                ses = str(r["session_id"]).replace("ses-", "")
                run_id = f"{sub}_{ses}"
                if run_id not in run_id_set:
                    continue
                jsons = sorted(glob.glob(os.path.join(subj_dir, f"ses-{ses}", "func", "*bold.json")))
                meta = json.load(open(jsons[0])) if jsons else {}
                man = str(meta.get("Manufacturer", "NA")).strip().upper().split()[0]
                rows.append(dict(subject_id=sub, run_id=run_id,
                                 age=r.get("age", np.nan),
                                 sex=part.get(sub, {}).get("sex", np.nan),
                                 manufacturer=man,
                                 model=f"{man}_{meta.get('ManufacturersModelName', 'NA')}",
                                 serial=f"{man}_{meta.get('DeviceSerialNumber', 'NA')}"))
    return pd.DataFrame(rows)

runs = read_run_info(BIDS_DIRS, run_id_set)
print(f"Runs matched: {len(runs)}/{len(run_id_set)} | runs without bold.json: {(runs.manufacturer == 'NA').sum()}")

runs["age"] = pd.to_numeric(runs["age"], errors="coerce")
if MAX_PLAUSIBLE_AGE is not None:
    bad_age = runs["age"] > MAX_PLAUSIBLE_AGE
    print(f"Runs with age > {MAX_PLAUSIBLE_AGE}: {bad_age.sum()} -> set to missing")
    runs.loc[bad_age, "age"] = np.nan

n_batch = runs.groupby("subject_id")[BATCH_LEVEL].nunique()
if (n_batch > 1).any():
    print(f"WARNING: {(n_batch > 1).sum()} subjects scanned on >1 {BATCH_LEVEL} (assigned to the most frequent)")

subj_info = runs.groupby("subject_id").agg(
    age=("age", "mean"), sex=("sex", "first"),
    manufacturer=("manufacturer", lambda s: s.mode()[0]),
    batch=(BATCH_LEVEL, lambda s: s.mode()[0]))
subj_info.loc[subj_info["manufacturer"] == "NA", "batch"] = np.nan

motion_df = pd.read_csv(MOTION_CSV)
motion_df["run_id"] = motion_df["subject"].astype(str) + "_" + motion_df["session"].astype(str)
motion_df = motion_df[motion_df["run_id"].isin(run_id_set)]
subj_motion = motion_df.groupby(motion_df["subject"].astype(str))["mean_fd"].mean().rename("motion")

# ---------------------------------------------------------------------------
# 3) Master table, complete cases
# ---------------------------------------------------------------------------
df = (metrics.merge(subj_info, left_on="subject_id", right_index=True, how="left")
             .merge(subj_motion, left_on="subject_id", right_index=True, how="left"))

need = ["age", "sex"] + (["motion"] if ADJUST_FOR_MOTION else []) + T_COLS \
       + (["batch"] if HARMONIZE != "none" else [])
bad = df[need].isna().any(axis=1)
excluded = df.loc[bad, "subject_id"].tolist()
if excluded:
    why = df.loc[bad, need].isna()
    print(f"Excluded: {len(excluded)} subjects "
          f"(CN {(df.loc[bad, 'group'] == 'CN').sum()}, MCI {(df.loc[bad, 'group'] == 'MCI').sum()}) | "
          f"missing: {', '.join(c for c in ['age', 'sex', 'motion', 'batch'] if c in why and why[c].any())}"
          + (", T" if why[T_COLS].any().any() else ""))
df = df.loc[~bad].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 4) Batch definition + confounding check
# ---------------------------------------------------------------------------
if HARMONIZE != "none":
    counts = df["batch"].value_counts()
    small = counts[counts < MIN_PER_BATCH].index
    if len(small) and BATCH_LEVEL != "manufacturer":
        msk = df["batch"].isin(small)
        df.loc[msk, "batch"] = df.loc[msk, "manufacturer"] + "_other"
    counts = df["batch"].value_counts()
    print(f"\nBatch sizes ({BATCH_LEVEL}):\n{counts.to_string()}")
    if (counts < 2).any():
        raise ValueError("A batch has <2 subjects: use a coarser BATCH_LEVEL")
    ct = pd.crosstab(df["batch"], df["group"])
    print(f"\nBatch x group:\n{ct}\nchi2 p = {chi2_contingency(ct)[1]:.4f}  "
          "(small p = scanner confounded with diagnosis)")

def batch_pvals(d, cols):
    out = []
    for c in cols:
        try:
            out.append(kruskal(*[g[c].values for _, g in d.groupby("batch")]).pvalue)
        except ValueError:
            out.append(np.nan)
    return np.array(out)

# ---------------------------------------------------------------------------
# 5) ComBat harmonization
# ---------------------------------------------------------------------------
df_raw = df.copy()
if HARMONIZE == "combat":
    feats = FO_COLS + DW_COLS + (T_COLS if HARMONIZE_TRANSITIONS else [])
    feats_ok = [c for c in feats if all(g[c].std() > 0 for _, g in df.groupby("batch"))]
    print(f"\nComBat on {len(feats_ok)}/{len(feats)} features "
          f"(dropped, constant within a batch: {sorted(set(feats) - set(feats_ok))})")

    covars = pd.DataFrame({"batch": pd.factorize(df["batch"])[0],
                           "group": pd.factorize(df["group"])[0],
                           "sex":   pd.factorize(df["sex"])[0],
                           "age":   df["age"].astype(float)})
    cat_cols, cont_cols = ["group", "sex"], ["age"]
    if ADJUST_FOR_MOTION:
        covars["motion"] = df["motion"].astype(float); cont_cols.append("motion")

    out = neuroCombat(dat=df[feats_ok].to_numpy(float).T, covars=covars, batch_col="batch",
                      categorical_cols=cat_cols, continuous_cols=cont_cols,
                      eb=COMBAT_EB, parametric=True, mean_only=COMBAT_MEAN_ONLY)
    df[feats_ok] = out["data"].T

    for name, cols_ in [("FO", FO_COLS), ("Dwell", DW_COLS)]:
        p0, p1 = batch_pvals(df_raw, cols_), batch_pvals(df, cols_)
        print(f"  {name}: batch-effect Kruskal p<0.05 in {np.sum(p0 < .05)}/{K} modes before, "
              f"{np.sum(p1 < .05)}/{K} after (min p {np.nanmin(p0):.4f} -> {np.nanmin(p1):.4f})")

# ---------------------------------------------------------------------------
# 6) Arrays for the tests
# ---------------------------------------------------------------------------
subj_ids   = df["subject_id"].values
subj_group = df["group"].values
subj_fo    = df[FO_COLS].values
subj_dwell = df[DW_COLS].values
subj_T     = df[T_COLS].values.reshape(-1, K, K)
is_cn = subj_group == "CN"
print(f"\nAnalysed: {len(df)} subjects (CN={is_cn.sum()}, MCI={(~is_cn).sum()}) | "
      f"harmonization: {HARMONIZE}{'' if HARMONIZE == 'none' else ' / ' + BATCH_LEVEL}")

age_cn, age_mci = df.loc[is_cn, "age"], df.loc[~is_cn, "age"]
p_age = mannwhitneyu(age_cn, age_mci).pvalue
print(f"\nAge — CN: {age_cn.mean():.1f}±{age_cn.std():.1f}, MCI: {age_mci.mean():.1f}±{age_mci.std():.1f}, p={p_age:.4f}")
mot_cn, mot_mci = df.loc[is_cn, "motion"].dropna(), df.loc[~is_cn, "motion"].dropna()
p_mot = mannwhitneyu(mot_cn, mot_mci).pvalue
print(f"Motion — CN: {mot_cn.mean():.3f}, MCI: {mot_mci.mean():.3f}, p={p_mot:.4f}")
sex_table = pd.crosstab(df["sex"], subj_group)
p_sex = chi2_contingency(sex_table)[1]
print(f"Sex distribution — p={p_sex:.4f}\n{sex_table}\n")

# ---------------------------------------------------------------------------
# 7) Group tests (permutation + FDR)
# ---------------------------------------------------------------------------
fo_results, dwell_results = [], []
for k in range(K):
    a, b = subj_fo[is_cn, k], subj_fo[~is_cn, k]
    p, g, _, _ = permutation_test(a, b, n_permutations=50000, seed=42)
    fo_results.append({"mode": k + 1, "p_value": p, "effect_size": np.sign(a.mean() - b.mean()) * g})
    a, b = subj_dwell[is_cn, k], subj_dwell[~is_cn, k]
    p_d, g_d, _, _ = permutation_test(a, b, n_permutations=50000, seed=42)
    dwell_results.append({"mode": k + 1, "p_value": p_d, "effect_size": np.sign(a.mean() - b.mean()) * g_d})
fo_p    = [r["p_value"] for r in fo_results]
dwell_p = [r["p_value"] for r in dwell_results]
print("signed g: > 0 = CN > MCI\n")

pvals = np.ones((K, K))
for i in range(K):
    for j in range(K):
        pvals[i, j] = mannwhitneyu(subj_T[is_cn, i, j], subj_T[~is_cn, i, j]).pvalue
pvals = np.nan_to_num(pvals, nan=1.0)

fo_reject,    fo_p_fdr    = fdrcorrection(fo_p, alpha=0.05)
dwell_reject, dwell_p_fdr = fdrcorrection(dwell_p, alpha=0.05)
trans_reject, trans_p_fdr = fdrcorrection(pvals.ravel(), alpha=0.05)
trans_reject, trans_p_fdr = trans_reject.reshape(K, K), trans_p_fdr.reshape(K, K)

print("=== Fractional Occupancy (FDR, n=8) ===")
for k in range(K):
    print(f"  Mode {k+1}: p_raw={fo_p[k]:.4f}  p_fdr={fo_p_fdr[k]:.4f}  g={fo_results[k]['effect_size']:.3f}"
          + (" *" if fo_reject[k] else ""))
print("\n=== Dwell Time (FDR, n=8) ===")
for k in range(K):
    print(f"  Mode {k+1}: p_raw={dwell_p[k]:.4f}  p_fdr={dwell_p_fdr[k]:.4f}  g={dwell_results[k]['effect_size']:.3f}"
          + (" *" if dwell_reject[k] else ""))
print(f"\n=== Transition Matrix (FDR, n={K*K}) ===")
sig = [(i, j) for i in range(K) for j in range(K) if trans_reject[i, j]]
for i, j in sig:
    print(f"  M{i+1}→M{j+1}: p_raw={pvals[i,j]:.4f}  p_fdr={trans_p_fdr[i,j]:.4f}")
if not sig:
    print("  (none survive)")
    i0, j0 = np.unravel_index(np.argmin(pvals), pvals.shape)
    print(f"  smallest: M{i0+1}→M{j0+1} p_raw={pvals[i0,j0]:.4f} p_fdr={trans_p_fdr[i0,j0]:.4f}")

# ---------------------------------------------------------------------------
# 8) ANCOVA + bootstrap CI
# ---------------------------------------------------------------------------
def bootstrap_diff_ci(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)])
    return np.percentile(diffs, [2.5, 97.5])

METRIC_SPECS = {
    "fo":    dict(values=subj_fo,    res=fo_results,    p=fo_p,    p_fdr=fo_p_fdr,
                  label="Fractional Occupancy", unit="",     fmt=".3f"),
    "dwell": dict(values=subj_dwell, res=dwell_results, p=dwell_p, p_fdr=dwell_p_fdr,
                  label="Mean Dwell Time",      unit=" (s)", fmt=".2f"),
}
targets = ["fo", "dwell"] if TARGET == "both" else [TARGET]
m = TARGET_MODE - 1

cols = ["group", "age", "sex"] + (["motion"] if ADJUST_FOR_MOTION else []) \
       + (["batch"] if HARMONIZE == "covariate" else [])
formula = ("y ~ group + age + sex" + (" + motion" if ADJUST_FOR_MOTION else "")
           + (" + batch" if HARMONIZE == "covariate" else ""))

per_target = {}
for t in targets:
    spec = METRIC_SPECS[t]
    ancova_df = df[cols].copy()
    ancova_df["group"] = pd.Categorical(ancova_df["group"], categories=["CN", "MCI"])  # CN = reference
    if HARMONIZE == "covariate":
        ancova_df["batch"] = ancova_df["batch"].astype(str)
    ancova_df["y"] = spec["values"][:, m]
    ancova_df = ancova_df.dropna()

    model = smf.ols(formula, data=ancova_df).fit()
    group_term = "group[T.MCI]"
    ci_model = model.conf_int().loc[group_term].values
    ci = bootstrap_diff_ci(spec["values"][is_cn, m], spec["values"][~is_cn, m])

    print(f"\n=== ANCOVA Mode {TARGET_MODE} {spec['label']} ({SUFFIX}) — n={len(ancova_df)} ===")
    print(f"formula: {formula}")
    print(model.summary())
    print(f"Group effect (MCI − CN, adjusted): coef={model.params[group_term]:.4f}, "
          f"95% CI [{ci_model[0]:{spec['fmt']}}, {ci_model[1]:{spec['fmt']}}], p={model.pvalues[group_term]:.4f}")
    print(f"Bootstrap 95% CI on CN − MCI (unadjusted): [{ci[0]:{spec['fmt']}}, {ci[1]:{spec['fmt']}}]")

    per_target[t] = dict(n=len(ancova_df),
                         ancova_group_coef_MCI_minus_CN=float(model.params[group_term]),
                         ancova_group_ci_MCI_minus_CN=ci_model.tolist(),
                         ancova_group_p=float(model.pvalues[group_term]),
                         bootstrap_ci_CN_minus_MCI=ci.tolist(),
                         p_raw=float(spec["p"][m]), p_fdr=float(spec["p_fdr"][m]),
                         effect_size=float(spec["res"][m]["effect_size"]))

# ---------------------------------------------------------------------------
# 9) Save (the subject table is the input of paper_figures/paper_outputs_final3.py)
# ---------------------------------------------------------------------------
df.to_csv(os.path.join(RESULTS_DIR, f"subject_table_{SUFFIX}.csv"), index=False)
with open(os.path.join(RESULTS_DIR, f"final_stats_summary_{SUFFIX}.json"), "w") as fh:
    json.dump({
        "label_source": "PHASE2_RESULTS_FINAL3/global_regress_joint/adjK8agesex",
        "n_runs": len(run_id_set),
        "target": TARGET, "target_mode": TARGET_MODE,
        "adjust_for_motion": ADJUST_FOR_MOTION, "ancova_formula": formula,
        "harmonize": HARMONIZE, "batch_level": BATCH_LEVEL if HARMONIZE != "none" else None,
        "combat_eb": COMBAT_EB, "combat_mean_only": COMBAT_MEAN_ONLY,
        "max_plausible_age": MAX_PLAUSIBLE_AGE,
        "batch_counts": df["batch"].value_counts().to_dict() if HARMONIZE != "none" else None,
        "per_target": per_target,
        "fo": fo_results, "dwell": dwell_results,
        "fo_p_fdr": fo_p_fdr.tolist(), "dwell_p_fdr": dwell_p_fdr.tolist(),
        "trans_p_raw": pvals.tolist(), "trans_p_fdr": trans_p_fdr.tolist(),
        "age_balance_p": float(p_age), "motion_balance_p": float(p_mot), "sex_balance_p": float(p_sex),
    }, fh, indent=2, default=str)
print(f"\nSaved to {RESULTS_DIR} (suffix: {SUFFIX})")
