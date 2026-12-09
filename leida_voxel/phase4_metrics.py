# Phase 4: per-run and per-participant LEiDA metrics from the projection labels of phase 2
# (extract_mode_labels.py): fractional occupancy, dwell time, transition matrix (Vohryzek et al.)
# and mean synchrony, metastability, reconfiguration speed of the mode time courses (Hancock et al.).
# Writes phase4_metrics_per_session.csv and phase4_metrics_per_subject.csv, read by group_statistics.py.
import numpy as np
import os, json, re, csv
from scipy.signal import hilbert
from glob import glob
from collections import defaultdict

# Config
PHASE2_DIR  = "/home/veronese/Project/colab/ADNI4/PHASE2_RESULTS_FINAL3/global_regress_joint/adjK8agesex/"  # labels of the paper
PHASE4_PATH = "/home/veronese/Project/colab/ADNI4/PHASE4_RESULTS/"
os.makedirs(PHASE4_PATH, exist_ok=True)

TR      = 1.5
n_modes = 8
BP_HIGH = 0.10     # Hz

# excluded runs: config/excluded_runs.txt, one run per line as <subject>_<session> (not in the repository, ADNI DUA)
EXCLUDE_FILE = "config/excluded_runs.txt"
EXCLUDE = ({re.sub(r"^(CN|MCI)_", "", l.strip()) for l in open(EXCLUDE_FILE) if l.strip() and not l.startswith("#")}
           if os.path.exists(EXCLUDE_FILE) else set())

def is_excluded(session_id):
    return any(session_id == e or session_id.startswith(e + "_") for e in EXCLUDE)

def compute_vohryzek_metrics(labels, K, TR):
    # --- Fractional Occupancy and Dwell Time ---
    fo = np.array([(labels == k).mean() for k in range(K)])
    dwell_times = []
    for k in range(K):
        runs, count = [], 0
        for label in labels:
            if label == k:
                count += 1
            elif count > 0:
                runs.append(count * TR)
                count = 0
        if count > 0:
            runs.append(count * TR)
        dwell_times.append(np.mean(runs) if runs else 0.0)

    # Transition Matrix (self-transitions included, rows normalised)
    T_mat = np.zeros((K, K))
    for t in range(len(labels) - 1):
        T_mat[labels[t], labels[t + 1]] += 1

    row_sums = T_mat.sum(axis=1, keepdims=True)
    T_mat = np.divide(T_mat, row_sums, out=np.zeros_like(T_mat), where=row_sums > 0)

    return fo, np.array(dwell_times), T_mat

def compute_hancock_metrics(tau_z, TR):
    analytic      = hilbert(tau_z, axis=1)
    phases        = np.angle(analytic)
    R_t           = np.abs(np.mean(np.exp(1j * phases), axis=0))
    mean_sync     = R_t.mean()
    metastability = R_t.std()
    dphase        = np.diff(phases, axis=1)
    dphase        = (dphase + np.pi) % (2 * np.pi) - np.pi
    reconfig_speed = np.mean(np.abs(dphase)) / TR
    return mean_sync, metastability, reconfig_speed, R_t

print(f"Pipeline: K={n_modes} | BP 0.01–{BP_HIGH} Hz | excluded runs: {len(EXCLUDE)}\n")

session_rows = []
for d in sorted(glob(os.path.join(PHASE2_DIR, "*_*"))):
    pfx = os.path.join(d, os.path.basename(d))
    if not os.path.exists(f"{pfx}_meta.json"):
        continue
    with open(f"{pfx}_meta.json") as f:
        meta = json.load(f)

    sess_id    = meta.get("run_id", os.path.basename(d))
    group      = meta["group"]
    subject_id = meta["subject"]

    if is_excluded(sess_id):
        print(f"  [EXCLUDED] {sess_id}")
        continue

    labels = np.load(f"{pfx}_mode_labels.npy")
    tau_z  = np.load(f"{pfx}_tau_zscore.npy")

    fo, dwell, T_mat               = compute_vohryzek_metrics(labels, n_modes, TR)
    mean_sync, meta_, reconfig, Rt = compute_hancock_metrics(tau_z, TR)

    np.save(os.path.join(PHASE4_PATH, f"{sess_id}_transition_matrix.npy"), T_mat)
    np.save(os.path.join(PHASE4_PATH, f"{sess_id}_Rt.npy"), Rt)

    row = dict(session_id=sess_id, subject_id=subject_id, group=group,
               mean_sync=mean_sync, metastability=meta_,
               reconfig_speed=reconfig, T_mat=T_mat)
    for k in range(n_modes):
        row[f"fo_mode{k+1}"]    = fo[k]
        row[f"dwell_mode{k+1}"] = dwell[k]

    session_rows.append(row)
    print(f"  {sess_id} ({group}): FO={np.round(fo, 3)}, "
          f"meta={meta_:.4f}, sync={mean_sync:.4f}, reconfig={reconfig:.4f} rad/s")

print(f"\nSessions processed: {len(session_rows)}")

SCALAR_KEYS = (["mean_sync", "metastability", "reconfig_speed"] +
               [f"fo_mode{k+1}"    for k in range(n_modes)] +
               [f"dwell_mode{k+1}" for k in range(n_modes)])

by_subject = defaultdict(list)
for r in session_rows:
    by_subject[r["subject_id"]].append(r)

subject_rows = []
for subj_id, sessions in sorted(by_subject.items()):
    n_sess = len(sessions)
    group  = sessions[0]["group"]
    avg    = dict(subject_id=subj_id, group=group, n_sessions=n_sess,
                  session_ids="|".join(s["session_id"] for s in sessions))
    for key in SCALAR_KEYS:
        avg[key] = float(np.mean([s[key] for s in sessions]))
    avg_T = np.mean([s["T_mat"] for s in sessions], axis=0)
    np.save(os.path.join(PHASE4_PATH, f"{subj_id}_transition_matrix_avg.npy"), avg_T)
    subject_rows.append(avg)
    fo_str = " ".join(f"{avg[f'fo_mode{k+1}']:.3f}" for k in range(n_modes))
    tag    = f"({n_sess} session{'s' if n_sess > 1 else ''})"
    print(f"  {subj_id} ({group}) {tag}: FO=[{fo_str}]")

print(f"\nUnique subjects after averaging: {len(subject_rows)}")

# Save CSVs
subj_csv    = os.path.join(PHASE4_PATH, "phase4_metrics_per_subject.csv")
subj_fields = ["subject_id", "group", "n_sessions", "session_ids"] + SCALAR_KEYS
with open(subj_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=subj_fields)
    writer.writeheader()
    for r in subject_rows:
        writer.writerow({k: r[k] for k in subj_fields})
print(f"Saved (subject-level): {subj_csv}")

sess_csv    = os.path.join(PHASE4_PATH, "phase4_metrics_per_session.csv")
sess_fields = ["session_id", "subject_id", "group"] + SCALAR_KEYS
with open(sess_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sess_fields)
    writer.writeheader()
    for r in session_rows:
        writer.writerow({k: r[k] for k in sess_fields})
print(f"Saved (session-level): {sess_csv}")
