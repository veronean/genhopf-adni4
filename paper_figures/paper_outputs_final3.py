# %% Cell P — all remaining paper outputs on FINAL3 (Table 1, visit diagnosis, clinical, figures)
# Self-contained. Needs only files already on disk:
#   - the harmonised subject table written by the statistics script (main analysis: ComBat, eb=True)
#   - runs_full.csv written by data_section_info (per-run clinical scores, visit diagnosis, scanner, age, FD)
# Prints only group-level numbers (no participant IDs) and saves the four figures in the paper style.
#   mode1.png (Fig. 1b) | diag_sev.png (Fig. 1c) | trans_mat.png (Supp. Fig. S1) | severity.png (Supp. Fig. S2)
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection
import statsmodels.formula.api as smf

RESULTS_DIR = '/home/veronese/Project/colab/ADNI4/PHASE4_RESULTS/'
MAIN_TABLE  = os.path.join(RESULTS_DIR, 'subject_table_both_m1_motion_adj_combat-manufacturer.csv')   # eb=True run
RUNS_FULL   = '/home/veronese/Project/colab/ADNI4/data_section/runs_full.csv'
FIG_DIR     = '/home/veronese/Project/colab/paper_figures'
EXCLUDE_FILE = 'config/excluded_runs.txt'                   # one run id per line; not in the repository (ADNI DUA)
EXCLUDE = [l.strip() for l in open(EXCLUDE_FILE) if l.strip() and not l.startswith('#')] if os.path.exists(EXCLUDE_FILE) else []
N_PERM      = 50000
K = 8
os.makedirs(FIG_DIR, exist_ok=True)

# ---- style (same as the other paper figures) ----
WIDTH, SIZES = 5.2, (9, 8, 7)
mpl.rcParams.update({'font.size': SIZES[0], 'axes.titlesize': SIZES[0], 'axes.labelsize': SIZES[0],
    'legend.fontsize': SIZES[1], 'xtick.labelsize': SIZES[2], 'ytick.labelsize': SIZES[2],
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42, 'figure.constrained_layout.use': True})
GC = {'CN': '#4D4D4D', 'MCI': '#CC79A7'}          # CN dark grey, MCI reddish purple (Okabe-Ito; not used for models)
def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name)); plt.show()
    print('saved', os.path.join(FIG_DIR, name))

FO = [f'fo_mode{k+1}' for k in range(K)]
DW = [f'dwell_mode{k+1}' for k in range(K)]
METRICS = FO + DW
MLAB = {**{f'fo_mode{k+1}': f'FO {k+1}' for k in range(K)}, **{f'dwell_mode{k+1}': f'dwell {k+1}' for k in range(K)}}
T_COLS = [f'T_{i+1}_{j+1}' for i in range(K) for j in range(K)]

# =====================================================================================================================
# 1. Runs: exclusion, Table 1, scanner counts, visit diagnosis
# =====================================================================================================================
runs = pd.read_csv(RUNS_FULL, dtype={'subject': str, 'session': str})
runs = runs[~runs['run_id'].isin(EXCLUDE)].copy()
runs['age'] = pd.to_numeric(runs['age_bids'], errors='coerce')
SC4 = ['MOCA', 'ADAS13', 'CDRSB', 'FAQ']
subj_r = runs.groupby('subject').agg(group=('group', 'first'), sex=('sex', 'first'), age=('age', 'mean'),
                                     fd=('mean_fd', 'mean'), n_runs=('run_id', 'size'),
                                     man=('Manufacturer', lambda x: x.mode()[0]),
                                     **{c: (c, 'mean') for c in ['MOCA', 'MMSE', 'ADAS13', 'CDRSB', 'FAQ']})
disc_run = runs['dx_visit'] != runs['group']                                     # discordant or missing
subj_r['discordant'] = runs.assign(d=disc_run).groupby('subject')['d'].any()

print(f"=== 1. Sample: {len(runs)} runs, {len(subj_r)} participants ===")
cn, mci = subj_r[subj_r.group == 'CN'], subj_r[subj_r.group == 'MCI']
def ms(x, f='.1f'): return f"${x.mean():{f}} \\pm {x.std():{f}}$"
def mw(a, b): return f"{stats.mannwhitneyu(a.dropna(), b.dropna()).pvalue:.2f}"
rows = [('Participants / runs', f"{len(cn)} / {cn.n_runs.sum()}", f"{len(mci)} / {mci.n_runs.sum()}", ''),
        ('Participants with two runs', str((cn.n_runs > 1).sum()), str((mci.n_runs > 1).sum()), ''),
        ('Sex (F / M)', f"{(cn.sex == 'F').sum()} / {(cn.sex == 'M').sum()}", f"{(mci.sex == 'F').sum()} / {(mci.sex == 'M').sum()}",
         f"{stats.chi2_contingency(pd.crosstab(subj_r.group, subj_r.sex))[1]:.2f}"),
        ('Age (years)', ms(cn.age), ms(mci.age), mw(cn.age, mci.age)),
        ('Mean FD (mm)', ms(cn.fd, '.3f'), ms(mci.fd, '.3f'), mw(cn.fd, mci.fd))]
ctm = pd.crosstab(subj_r.group, subj_r.man)
rows.append(('Manufacturer ' + ' / '.join(ctm.columns) + ' (participants)', ' / '.join(map(str, ctm.loc['CN'])),
             ' / '.join(map(str, ctm.loc['MCI'])), f"{stats.chi2_contingency(ctm)[1]:.2f}"))
ctd = pd.crosstab(runs.group, runs.dx_visit).reindex(columns=['CN', 'MCI', 'dementia', 'missing'], fill_value=0)
rows.append(('Visit diagnosis CN / MCI / dementia / missing (runs)', ' / '.join(map(str, ctd.loc['CN'])),
             ' / '.join(map(str, ctd.loc['MCI'])), ''))
for c, lab in [('MOCA', 'MoCA'), ('MMSE', 'MMSE'), ('ADAS13', 'ADAS-Cog 13'), ('CDRSB', 'CDR-SB'), ('FAQ', 'FAQ')]:
    n1, n2 = cn[c].notna().sum(), mci[c].notna().sum()
    nn = '' if (n1 == len(cn) and n2 == len(mci)) else f" ($n$ = {n1} / {n2})"
    rows.append((lab + nn, ms(cn[c]), ms(mci[c]), mw(cn[c], mci[c])))
print('%%% Table 1 (LaTeX rows)')
for r in rows:
    print(f"{r[0]} & {r[1]} & {r[2]} & {r[3]} \\\\")
print(f"\nAge range: CN {cn.age.min():.0f}-{cn.age.max():.0f}, MCI {mci.age.min():.0f}-{mci.age.max():.0f} years")
print("\nRuns per scanner (group x manufacturer / model):")
print(pd.crosstab([runs.Manufacturer, runs.ManufacturersModelName], runs.group).to_string())
print("\nVolumes per manufacturer:\n" + pd.crosstab(runs.Manufacturer, runs.n_vol).to_string())
print(f"\nVisit diagnosis matched for {(runs.dx_visit != 'missing').sum()}/{len(runs)} runs; "
      f"discordant or missing: {disc_run.sum()} runs | participants with a discordant/missing run: "
      f"CN {cn.discordant.sum()}, MCI {mci.discordant.sum()}")

# =====================================================================================================================
# 2. Imaging metrics (ComBat-harmonised, main analysis) + clinical scores, participant level
# =====================================================================================================================
D = pd.read_csv(MAIN_TABLE, dtype={'subject_id': str})
D = D.merge(subj_r[SC4 + ['discordant']], left_on='subject_id', right_index=True, how='left')
print(f"\n=== 2. Harmonised table: {len(D)} participants (CN {(D.group == 'CN').sum()}, MCI {(D.group == 'MCI').sum()}); "
      f"clinical match {D.MOCA.notna().sum()}/{len(D)} ===")
D['MOCA_inv'] = -D['MOCA']                                       # oriented: higher = more impaired
z = lambda x: (x - x.mean()) / x.std()
D['composite'] = pd.concat([z(D.MOCA_inv), z(D.ADAS13)], axis=1).mean(axis=1)   # mean of the available z-scores
SCORES = {'MOCA_inv': 'MoCA', 'CDRSB': 'CDR-SB', 'ADAS13': 'ADAS-13', 'FAQ': 'FAQ'}
is_cn = (D.group == 'CN').to_numpy()

def hedges_g(a, b):                                               # > 0 : a > b
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))

def perm_p(a, b, n=N_PERM, seed=42):
    rng = np.random.default_rng(seed); x = np.r_[a, b]; obs = abs(a.mean() - b.mean()); na = len(a); c = 0
    for _ in range(n):
        p = rng.permutation(x); c += abs(p[:na].mean() - p[na:].mean()) >= obs
    return (c + 1) / (n + 1)

def ancova(d, y, extra=''):
    dd = d[['group', 'age', 'sex', 'motion', y]].dropna().copy()
    dd['group'] = pd.Categorical(dd['group'], categories=['CN', 'MCI'])
    m = smf.ols(f'{y} ~ group + age + sex + motion' + extra, data=dd).fit()
    t = 'group[T.MCI]'
    return m.params[t], m.conf_int().loc[t].to_numpy(), m.pvalues[t], int(m.nobs)

def group_test(d, label):
    print(f"\n--- {label}: CN {(d.group == 'CN').sum()}, MCI {(d.group == 'MCI').sum()} ---")
    for y, f in (('fo_mode1', '.3f'), ('dwell_mode1', '.2f')):
        a, b = d.loc[d.group == 'CN', y].to_numpy(), d.loc[d.group == 'MCI', y].to_numpy()
        coef, ci, p, n = ancova(d, y)
        print(f"Mode 1 {y.split('_')[0]:5s}: g {hedges_g(a, b):+.2f} (> 0: CN > MCI), perm p {perm_p(a, b):.3f} | "
              f"ANCOVA MCI-CN {coef:{f}} [{ci[0]:{f}}, {ci[1]:{f}}], p {p:.3f}, n {n}")

# =====================================================================================================================
# 3. Sensitivity: participants whose visit diagnosis agrees with the release group
# =====================================================================================================================
print("\n=== 3. Group comparison, Mode 1 ===")
group_test(D, 'all participants (check: must match the statistics script)')
group_test(D[D.discordant == False], 'visit diagnosis concordant only')

# =====================================================================================================================
# 4. Clinical associations: partial Spearman (rank, residualise on covariates, Pearson of residuals)
# =====================================================================================================================
def partial_spearman(d, x, y, covs):
    dd = d[[x, y] + covs].dropna()
    if len(dd) < 8:
        return np.nan, np.nan, len(dd)
    R = pd.DataFrame({c: stats.rankdata(dd[c]) if dd[c].dtype != object else dd[c] for c in [x, y] + covs})
    Z = pd.get_dummies(R[covs], drop_first=True, dtype=float)
    Z = np.c_[np.ones(len(R)), Z.to_numpy(float)]
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    rx, ry = res(R[x].to_numpy(float)), res(R[y].to_numpy(float))
    r = np.corrcoef(rx, ry)[0, 1]
    df = len(dd) - 2 - (Z.shape[1] - 1)
    t = r * np.sqrt(df / max(1e-12, 1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), df), len(dd)

BASE = ['age', 'sex', 'motion']
ANALYSES = {'pooled': (None, BASE), 'pooled+group': (None, BASE + ['group']), 'CN': ('CN', BASE), 'MCI': ('MCI', BASE)}

def clin_table(d, scores):
    out = []
    for an, (g, covs) in ANALYSES.items():
        dd = d if g is None else d[d.group == g]
        for m in METRICS:
            for s in scores:
                r, p, n = partial_spearman(dd, m, s, covs)
                out.append(dict(analysis=an, metric=m, score=s, rho=r, p=p, n=n))
    T = pd.DataFrame(out)
    T['q'] = np.nan
    for an in ANALYSES:                                            # FDR within each analysis
        msk = (T.analysis == an) & T.p.notna()
        T.loc[msk, 'q'] = fdrcorrection(T.loc[msk, 'p'])[1]
    return T

TS1 = clin_table(D, list(SCORES))                                  # 16 metrics x 4 scores = 64 tests per analysis
TC = clin_table(D, ['composite'])                                  # 16 tests per analysis
print("\n=== 4. Clinical associations ===")
print("min q (64 tests, individual scores): " + ', '.join(f"{a} {TS1.loc[TS1.analysis == a, 'q'].min():.2f}" for a in ANALYSES))
print("min q (16 tests, composite):         " + ', '.join(f"{a} {TC.loc[TC.analysis == a, 'q'].min():.2f}" for a in ANALYSES))
print("\nComposite, rho (p, q) — pooled | pooled+group | CN | MCI:")
for m in METRICS:
    cells = []
    for a in ANALYSES:
        r = TC[(TC.analysis == a) & (TC.metric == m)].iloc[0]
        cells.append(f"{r.rho:+.2f} ({r.p:.3f}, {r.q:.2f})")
    print(f"  {MLAB[m]:9s} " + ' | '.join(cells))
print("\nIndividual scores with uncorrected p < 0.05 (pooled+group):")
sub = TS1[(TS1.analysis == 'pooled+group') & (TS1.p < 0.05)].sort_values('p')
for r in sub.itertuples():
    print(f"  {MLAB[r.metric]:9s} {SCORES[r.score]:8s} rho {r.rho:+.2f} p {r.p:.3f} q {r.q:.2f} n {r.n}")

# sensitivity: without the two most impaired MCI participants (highest composite)
top2 = D[D.group == 'MCI'].nlargest(2, 'composite').index
print(f"\nSensitivity without the two most impaired MCI participants (composite z {', '.join(f'{v:.1f}' for v in D.loc[top2, 'composite'])}):")
TC2 = clin_table(D.drop(index=top2), ['composite'])
for m in METRICS:
    a, b = [TC[(TC.analysis == 'pooled+group') & (TC.metric == m)].iloc[0], TC2[(TC2.analysis == 'pooled+group') & (TC2.metric == m)].iloc[0]]
    if a.p < 0.1 or b.p < 0.1:
        print(f"  {MLAB[m]:9s} pooled+group rho {a.rho:+.2f} (p {a.p:.3f}) -> {b.rho:+.2f} (p {b.p:.3f}); "
              f"MCI only {TC[(TC.analysis == 'MCI') & (TC.metric == m)].iloc[0].rho:+.2f} -> "
              f"{TC2[(TC2.analysis == 'MCI') & (TC2.metric == m)].iloc[0].rho:+.2f}")

# LaTeX rows for Supplementary Table S1
def cell(r):
    s = f"${r.rho:+.2f}$ ({r.p:.3f})"
    return f"\\textbf{{{s}}}" if r.p < 0.05 else s
print("\n%%% Supplementary Table S1 (LaTeX rows): rho (p); bold p < 0.05; q in the caption")
for m in METRICS:
    for i, s in enumerate(SCORES):
        rr = {a: TS1[(TS1.analysis == a) & (TS1.metric == m) & (TS1.score == s)].iloc[0] for a in ANALYSES}
        print(f"{MLAB[m] if i == 0 else ''} & {SCORES[s]} & {rr['pooled'].n} & "
              + ' & '.join(cell(rr[a]) for a in ANALYSES) + ' \\\\')
TS1.to_csv(os.path.join(FIG_DIR, 'clinical_partial_spearman_scores.csv'), index=False)
TC.to_csv(os.path.join(FIG_DIR, 'clinical_partial_spearman_composite.csv'), index=False)

# =====================================================================================================================
# 5. Figures
# =====================================================================================================================
rng = np.random.default_rng(0)

# --- mode1.png (Fig. 1b): Mode 1 FO and dwell time, CN vs MCI
# Methods: 1. Participant-level Mode 1 FO and dwell time (FINAL3 labels, 76 runs averaged within participant),
# 2. ComBat-harmonised for manufacturer (eb=True); 3. points = participants, black bar = group mean;
# 4. text: covariate-adjusted ANCOVA p (age, sex, mean FD).
fig, axs = plt.subplots(1, 2, figsize=(0.38 * WIDTH * 1.05, 2.7))
for ax, (y, lab) in zip(axs, (('fo_mode1', 'Mode 1 FO'), ('dwell_mode1', 'Mode 1 dwell time (s)'))):
    for i, g in enumerate(('CN', 'MCI')):
        v = D.loc[D.group == g, y].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=7, color=GC[g], alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color='k', lw=1.4)
    ax.set_title(f"p = {ancova(D, y)[2]:.2f}", fontsize=SIZES[2], loc='center')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CN', 'MCI']); ax.set_xlim(-0.5, 1.5); ax.set_ylabel(lab)
save(fig, 'mode1.png')

# --- diag_sev.png (Fig. 1c): adjusted group difference (SD units) and correlation with the composite
# Methods: 1. Left: ANCOVA (age, sex, mean FD) of each z-scored mode metric, CN - MCI coefficient with 95% CI;
# 2. Right: partial Spearman rho with the impairment composite (MoCA + ADAS-Cog 13), adjusted for age, sex, mean FD
#    and diagnostic group; 3. filled markers: uncorrected p < 0.05; none survives FDR.
diff = []
for m in METRICS:
    Dz = D.copy(); Dz[m] = z(Dz[m])
    coef, ci, p, _ = ancova(Dz, m)
    diff.append((-coef, -ci[1], -ci[0], p))                       # CN - MCI
diff = np.array(diff)
rc = TC[TC.analysis == 'pooled+group'].set_index('metric').loc[METRICS]
yy = np.arange(len(METRICS))[::-1]
fig, axs = plt.subplots(1, 2, figsize=(0.58 * WIDTH * 1.05, 3.6), sharey=True)
for i, m in enumerate(METRICS):
    col = '#0072B2' if m.startswith('fo') else '#D55E00'
    for ax, (v, lo, hi, p) in zip(axs, ((diff[i, 0], diff[i, 1], diff[i, 2], diff[i, 3]),
                                        (rc.rho.iloc[i], np.nan, np.nan, rc.p.iloc[i]))):
        if np.isfinite(lo):
            ax.plot([lo, hi], [yy[i]] * 2, color=col, lw=0.8)
        ax.scatter(v, yy[i], s=14, color=col if p < 0.05 else 'white', edgecolor=col, lw=0.9, zorder=3)
for ax, t in zip(axs, ('CN $-$ MCI (SD)', r'$\rho$ with impairment')):
    ax.axvline(0, color='0.6', lw=0.7); ax.set_xlabel(t)
axs[0].set_yticks(yy); axs[0].set_yticklabels([MLAB[m] for m in METRICS])
save(fig, 'diag_sev.png')

# --- trans_mat.png (Supp. Fig. S1): MCI - CN difference of transition probabilities and uncorrected p
# Methods: 1. Participant-level transition matrices (row-normalised, self-transitions included), ComBat-harmonised;
# 2. Left: difference of group means MCI - CN; 3. Right: -log10 uncorrected Mann-Whitney p (dots: p < 0.05);
# 4. FDR across the 64 entries: none survives.
Tm = D[T_COLS].to_numpy(float).reshape(-1, K, K)
dT = Tm[~is_cn].mean(0) - Tm[is_cn].mean(0)
pT = np.array([[stats.mannwhitneyu(Tm[is_cn, i, j], Tm[~is_cn, i, j]).pvalue for j in range(K)] for i in range(K)])
qT = fdrcorrection(pT.ravel())[1].reshape(K, K)
print(f"\nTransitions: min p {pT.min():.4f} (M{np.unravel_index(pT.argmin(), pT.shape)[0]+1}->"
      f"M{np.unravel_index(pT.argmin(), pT.shape)[1]+1}, MCI-CN {dT.ravel()[pT.argmin()]:+.3f}), min q {qT.min():.2f}")
order = np.argsort(pT.ravel())[:5]
print("five smallest p: " + '; '.join(f"M{o // K + 1}->M{o % K + 1} p {pT.ravel()[o]:.3f} ({'MCI<CN' if dT.ravel()[o] < 0 else 'MCI>CN'})" for o in order))
fig, axs = plt.subplots(1, 2, figsize=(0.85 * WIDTH, 2.0), gridspec_kw=dict(wspace=0.15))
vm = np.abs(dT).max()
im0 = axs[0].imshow(dT, cmap='RdBu_r', vmin=-vm, vmax=vm)
im1 = axs[1].imshow(-np.log10(pT), cmap='Greys', vmin=0, vmax=max(2, -np.log10(pT.min())))
yi, xi = np.where(pT < 0.05); axs[1].scatter(xi, yi, s=6, color='#D55E00')
for ax, im, lab in ((axs[0], im0, 'MCI $-$ CN'), (axs[1], im1, r'$-\log_{10} p$')):
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(range(1, K + 1)); ax.set_yticklabels(range(1, K + 1))
    ax.set_xlabel('to mode'); ax.set_ylabel('from mode')
    for s in ax.spines.values(): s.set_visible(False)
    cax = ax.inset_axes([1.06, 0.2, 0.05, 0.6])
    fig.colorbar(im, cax=cax, label=lab)
save(fig, 'trans_mat.png')

# --- severity.png (Supp. Fig. S2): Mode 1 FO and the two metrics most associated with the composite
# Methods: 1. Participant-level ComBat-harmonised metrics against the impairment composite (z, MoCA + ADAS-Cog 13;
# higher = more impaired); 2. lines: within-group least-squares fits (display only); 3. rho: partial Spearman
# adjusted for age, sex, mean FD and diagnostic group.
top = [m for m in rc.sort_values('p').index if m != 'fo_mode1'][:2]
fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 1.9))
for ax, m in zip(axs, ['fo_mode1'] + top):
    for g in ('CN', 'MCI'):
        d = D[(D.group == g)][['composite', m]].dropna()
        ax.scatter(d.composite, d[m], s=7, color=GC[g], alpha=0.8, lw=0, label=g)
        if len(d) > 3:
            b = np.polyfit(d.composite, d[m], 1); xs = np.linspace(d.composite.min(), d.composite.max(), 2)
            ax.plot(xs, np.polyval(b, xs), color=GC[g], lw=1)
    ax.set_title(f"{MLAB[m]}: $\\rho$ = {rc.loc[m, 'rho']:+.2f}, p = {rc.loc[m, 'p']:.3f}", fontsize=SIZES[1])
    ax.set_xlabel('impairment (z)'); ax.set_ylabel(MLAB[m] + (' (s)' if m.startswith('dwell') else ''))
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='outside upper right', ncol=2, handletextpad=0.2)
save(fig, 'severity.png')
print("\nSend back everything printed above; figures are in", FIG_DIR)
