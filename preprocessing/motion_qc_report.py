# Motion QC from the C-PAC outputs: mean framewise displacement (FD) per run, number and share of volumes
# with FD > FD_THRESHOLD. Writes motion_qc_report_<group>.csv and motion_qc_report_ALL.csv; the mean FD is
# the motion covariate of the statistics and of the model fits (runs flagged "HIGH MOTION" if > 20 % of volumes
# exceed the threshold).
import os
import pandas as pd
import glob

FD_THRESHOLD = 0.7
PIPELINE_NAME = "pipeline_cpac-adni-ants-mean-best-for-csf-noSTC"

GROUPS = {
    'CN': {
        'bids_dir': '/data/veronese/ADNI4_BIDS/',
        'cpac_dir': f'/home/veronese/Project/colab/cpac_outputs_ants_mean_v4/output/{PIPELINE_NAME}/',
        'cleaned_dir': '/home/veronese/Project/colab/ADNI4/ADNI4_CLEANED/',
    },
    'MCI': {
        'bids_dir': '/data/veronese/ADNI4_BIDS_MCI/',
        'cpac_dir': f'/home/veronese/Project/colab/MCI_cpac_outputs_ants_mean_v4/output/{PIPELINE_NAME}/',
        'cleaned_dir': '/home/veronese/Project/colab/ADNI4/ADNI4_CLEANED_MCI/',
    },
}
COMBINED_CSV = '/home/veronese/Project/colab/ADNI4/motion_qc_report_ALL.csv'

all_dfs = []

for diagnosis, dirs in GROUPS.items():
    bids_dir = dirs['bids_dir']
    cpac_dir = dirs['cpac_dir']
    cleaned_dir = dirs['cleaned_dir']

    os.makedirs(cleaned_dir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"  GROUP: {diagnosis}  |  Extracting Motion from C-PAC")
    print(f"{'='*80}")

    qc_log = []
    sub_folders = sorted(glob.glob(os.path.join(bids_dir, 'sub-*')))

    for sub_path in sub_folders:
        sub_id = os.path.basename(sub_path)
        ses_folders = glob.glob(os.path.join(sub_path, 'ses-*'))

        for ses_path in ses_folders:
            ses_id = os.path.basename(ses_path)
            run_id = f"{sub_id}_{ses_id}"

            if not glob.glob(os.path.join(ses_path, 'func', '*_task-rest_bold.nii.gz')):
                continue

            tsv_pattern = os.path.join(cpac_dir, sub_id, ses_id, 'func', '*_motion.tsv')
            raw_matches = glob.glob(tsv_pattern)

            # leave out the summary file
            tsv_matches = [f for f in raw_matches if 'summary' not in os.path.basename(f)]

            if not tsv_matches:
                continue

            motion_path = tsv_matches[0]
            motion_df = pd.read_csv(motion_path, sep='\t')

            # Framewise Displacement column
            fd_cols = [c for c in motion_df.columns if 'fd' in c.lower() or 'framewise' in c.lower()]

            if fd_cols:
                fd = motion_df[fd_cols[0]].fillna(0).values

                n_vols = len(fd)
                mean_fd = fd.mean()
                n_bad = (fd > FD_THRESHOLD).sum()
                pct_bad = n_bad / n_vols * 100

                cleaned_exists = os.path.exists(
                    os.path.join(cleaned_dir, f"{run_id}_MNI_cleaned.nii.gz")
                )

                flag = "HIGH MOTION" if pct_bad > 20 else "OK"

                qc_log.append({
                    'diagnosis':        diagnosis,
                    'subject':          sub_id.replace('sub-', ''),
                    'session':          ses_id.replace('ses-', ''),
                    'mean_fd':          round(mean_fd, 4),
                    'n_bad_timepoints': int(n_bad),
                    'pct_bad':          round(pct_bad, 1),
                    'n_volumes':        n_vols,
                    'cleaning_done':    cleaned_exists,
                    'status':           flag
                })

    if not qc_log:
        print(f"No motion files found yet for {diagnosis}.")
        continue

    df = pd.DataFrame(qc_log)
    print(df.drop(columns=['subject']).to_string(index=False))   # no participant IDs in printed output (ADNI DUA)

    print(f"\n[{diagnosis}] OK: {(df['status']=='OK').sum()} | "
          f"High motion: {(df['status']=='HIGH MOTION').sum()} | "
          f"Cleaning done: {df['cleaning_done'].sum()}/{len(df)}")

    csv_path = os.path.join(cleaned_dir, f'motion_qc_report_{diagnosis}.csv')
    df.to_csv(csv_path, index=False)
    print(f"Saved to: {csv_path}")

    all_dfs.append(df)

if all_dfs:
    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(COMBINED_CSV, index=False)

    print(f"\n{'='*80}")
    print(f"  COMBINED REPORT (CN + MCI)")
    print(f"{'='*80}")
    print(f"  Total runs processed: {len(combined_df)}")
    print(f"  OK:                   {(combined_df['status']=='OK').sum()}")
    print(f"  High motion:          {(combined_df['status']=='HIGH MOTION').sum()}")
    print(f"  Cleaning done:        {combined_df['cleaning_done'].sum()}")
    print(f"  Combined CSV saved to: {COMBINED_CSV}")
    print(f"{'='*80}\n")
