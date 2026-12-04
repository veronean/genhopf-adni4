# =====================================================================================================================
# GenHopf manuscript — all model / simulation figures redrawn from saved files (no refitting, no re-simulation)
# Self-contained notebook cells. Run Cell F0 first, then any of F1-F5 in any order. Every figure is one PNG with the
# file name the manuscript expects (figures/<name>.png); panel letters (a, b, ...) are added by LaTeX, not here.
# To tweak: change WIDTH / SIZES / colours in F0, or edit a single cell.
#
#   F1  step 4 : sigma_scan.png, fc_matrices.png, fo_profiles_projection.png, timelines.png      (Fig. 5)
#   F2  step 4 : group_differences_data_vs_model.png                                              (Fig. 6)
#   F3  step 4 : surrogates.png                                                                   (Fig. 7)
#   F4  step 4 : recluster.png                                                                    (new figure)
#   F5  step 3 : step3_val.png, step3_param.png, step3_ec.png                                     (Figs. 3, 4)
#   F6  style block to paste at the top of your own LEiDA / step-2 scripts (Figs. 1, 2, Supplementary)
# =====================================================================================================================

# %% Cell F0 — paths, style, helpers
import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment

STEP3_DIR = '/home/veronese/Project/colab/genhopf_step3_final'          # notebook-3 OUT_DIR
FINAL_DIR = os.path.join(STEP3_DIR, 'final_model')                       # W.npy, SC.npy, final_params.json
PKL_MAIN  = os.path.join(STEP3_DIR, 'plot_state.pkl')                    # copy without permutations (Cells 1-7, 14-16)
PKL_PERM  = os.path.join(STEP3_DIR, 'plot_state_perm.pkl')               # copy with permutations (Cells 1-10)
STEP4_DIR = '/home/veronese/Project/colab/genhopf_step4'                  # step-4 OUT_DIR  <-- check
FIG_DIR   = '/home/veronese/Project/colab/paper_figures'
os.makedirs(FIG_DIR, exist_ok=True)

WIDTH = 5.2                  # inches = text width of the draft (372 pt); use 7.2 for a 183-mm journal page width
SIZES = (9, 8, 7)            # base (titles, axis labels), legend/annotations, tick labels  — smallest >= 7 pt in print
mpl.rcParams.update({
    'font.size': SIZES[0], 'axes.titlesize': SIZES[0], 'axes.labelsize': SIZES[0],
    'legend.fontsize': SIZES[1], 'xtick.labelsize': SIZES[2], 'ytick.labelsize': SIZES[2],
    'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'lines.linewidth': 1.4, 'lines.markersize': 4, 'legend.frameon': False, 'legend.handlelength': 1.5,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.constrained_layout.use': True,
})
# one colour per entity, the same in every figure (Okabe-Ito, colour-blind safe)
C = {'data': '#000000', 'GSL': '#0072B2', 'linear': '#009E73', 'a0': '#E69F00', 'SC': '#999999', 'EC': '#0072B2'}
NAME = {'data': 'data', 'GSL': 'GSL model', 'linear': 'linear surrogate', 'a0': 'standard Hopf (a = 0)'}
MODE_CMAP = ListedColormap(plt.cm.Set2(np.arange(8)))                     # 8 modes, pastel: never confused with models
K = 8

def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path); plt.close(fig)
    print('saved', path)

def load_pkl(path):
    try:
        return pickle.load(open(path, 'rb'))
    except Exception as e:                                                 # torch needed for the state dicts
        print(f'could not read {path}: {e}'); return {}

def fo_profile(df, pre='fo_p2'):
    return np.array([df[f'{pre}{k + 1}'].mean() for k in range(K)])

EMP = {g: pd.read_csv(os.path.join(STEP4_DIR, f'figdata_emp_{g}.csv')) for g in ('CN', 'MCI')}
SIM = {(m, g): pd.read_csv(os.path.join(STEP4_DIR, f'figdata_sim_{m}_{g}.csv'))
       for m in ('GSL', 'linear', 'a0') for g in ('CN', 'MCI')}
FD4 = np.load(os.path.join(STEP4_DIR, 'figdata_step4.npz'), allow_pickle=True)
TR = float(FD4['TR'])
print({g: len(d) for g, d in EMP.items()}, 'empirical runs |', len(SIM[('GSL', 'CN')]), 'simulated runs per condition')


# %% Cell F1 — Fig. 5: noise scan, FC matrices, occupancy profiles, label time courses
# Methods (sigma_scan.png):
# 1. The fitted GSL model and the standard Hopf control (a = 0, same slow time scale, G and EC) were simulated at
#    seven noise levels, expressed as the RMS fluctuation predicted by the linearised model, 40 runs per group.
# 2. Each simulated run went through the empirical preprocessing (C-PAC filter) and the projection labels.
# 3. Left: mean absolute FC error against the empirical group FC (CN and MCI averaged); the lowest error selects sigma.
# 4. Middle: simulated / linear-theory RMS (1 = linear regime). Right: Mode 1 occupancy of CN, horizontal line = data.
SCAN = pd.read_csv(os.path.join(STEP4_DIR, 'sigma_scan.csv'))
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.9))
STY = {'GSL': dict(marker='o', ls='-'), 'a0': dict(marker='s', ls='--', mfc='none')}   # a0 drawn open/dashed: the two overlap
for m in ('GSL', 'a0'):
    s = SCAN[SCAN.model == m].sort_values('rms')
    ax[0].plot(s.rms, s.fc_mae, color=C[m], label=NAME[m], **STY[m])
    ax[1].plot(s.rms, s.nonlin_CN, color=C[m], **STY[m])
    ax[2].plot(s.rms, s.fo_p21_CN, color=C[m], **STY[m])
best = SCAN[SCAN.model == 'GSL'].sort_values('fc_mae').iloc[0]
ax[0].plot(best.rms, best.fc_mae, 'o', ms=9, mfc='none', mec='k', mew=1)
ax[1].axhline(1, color='0.6', lw=0.8, ls='--')
ax[2].axhline(EMP['CN'].fo_p21.mean(), color=C['data'], lw=1)
ax[2].text(SCAN.rms.min(), EMP['CN'].fo_p21.mean(), 'data', ha='left', va='top', fontsize=SIZES[1])
for a_, yl in zip(ax, ('FC error (MAE)', 'simulated / linear RMS', 'Mode 1 FO (CN)')):
    a_.set_xscale('log'); a_.set(xlabel='noise (linear RMS)', ylabel=yl)
ax[0].legend(loc='upper left')
save(fig, 'sigma_scan.png')

# Methods (fc_matrices.png):
# 1. Group FC (Pearson correlation of parcel time series, averaged over runs) of the CN data and of 100 simulated CN
#    runs of the GSL model and of its linear surrogate at the selected noise level; parcels in Schaefer-200 order.
FCs = [(FD4['FC_emp_CN'], 'data, CN'), (FD4['FC_GSL_CN'], 'GSL'), (FD4['FC_linear_CN'], 'linear')]
iu = np.triu_indices(FCs[0][0].shape[0], 1)
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95))
for i, (M, t) in enumerate(FCs):
    im = ax[i].imshow(M, vmin=-0.2, vmax=0.8, cmap='RdBu_r', interpolation='nearest')
    r = np.corrcoef(M[iu], FCs[0][0][iu])[0, 1]
    ax[i].set_title(t if i == 0 else f'{t} (r = {r:.2f})', fontsize=SIZES[1])
    ax[i].set_xticks([]); ax[i].set_yticks([])
    for s_ in ax[i].spines.values(): s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.set_label('FC (r)'); cb.set_ticks([-0.2, 0, 0.4, 0.8])
save(fig, 'fc_matrices.png')

# Methods (fo_profiles_projection.png):
# 1. Fractional occupancy of the eight modes with projection labels (maximum |cosine| between each parcel BOLD
#    pattern and the voxel mode maps averaged in parcels), mean over runs.
# 2. Data: 37 CN and 39 MCI runs; models: 100 simulated runs per group (GSL, linear surrogate, standard Hopf).
fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.9), sharey=True)
x = np.arange(1, K + 1); w = 0.2
for j, g in enumerate(('CN', 'MCI')):
    ax[j].bar(x - 1.5 * w, fo_profile(EMP[g]), w, color=C['data'], label=NAME['data'])
    for s_, m in enumerate(('GSL', 'linear', 'a0')):
        ax[j].bar(x + (s_ - 0.5) * w, fo_profile(SIM[(m, g)]), w, color=C[m], label=NAME[m])
    ax[j].set(xticks=x, xlabel='mode'); ax[j].set_title(g)
ax[0].set_ylabel('fractional occupancy')
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='outside upper center', ncol=4, handlelength=1)
save(fig, 'fo_profiles_projection.png')

# Methods (timelines.png):
# 1. Projection labels of the first five CN runs of the data and of the GSL model at the selected noise level;
#    each row is one run, each colour one mode.
fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 1.9), sharex=True)
for i, (key, t) in enumerate((('lab_emp_CN', 'data, CN'), ('lab_GSL_CN', 'GSL model, CN'))):
    labs = list(FD4[key])[:5]
    for r_, lab in enumerate(labs):
        lab = np.asarray(lab, int)
        ax[i].imshow(lab[None, :], aspect='auto', cmap=MODE_CMAP, vmin=-.5, vmax=K - .5, interpolation='nearest',
                     extent=[0, len(lab) * TR, r_ + .08, r_ + .92])
    ax[i].set(ylim=(len(labs), 0), yticks=[], xlim=(0, max(len(np.asarray(l)) for l in labs) * TR))
    ax[i].set_ylabel(t, rotation=0, ha='right', va='center', fontsize=SIZES[1])
    for s_ in ('left',): ax[i].spines[s_].set_visible(False)
ax[1].set_xlabel('time (s)')
handles = [mpl.patches.Patch(color=MODE_CMAP(k), label=f'{k + 1}') for k in range(K)]
fig.legend(handles=handles, title='mode', loc='outside right center', ncol=1, handlelength=1, fontsize=SIZES[2],
           title_fontsize=SIZES[2])
save(fig, 'timelines.png')


# %% Cell F2 — Fig. 6: MCI - CN differences, data vs models (effect size d = difference / pooled SD)
# Methods (group_differences_data_vs_model.png):
# 1. For each metric, MCI - CN difference of the run means divided by the pooled within-group SD (Cohen's d).
# 2. Data: 37 CN and 39 MCI runs, 95% bootstrap interval from 5,000 resamples of runs within group.
# 3. Models: 100 simulated runs per group for the GSL model, its linear surrogate and the standard Hopf control.
METRICS = [('fo_p21', 'Mode 1 FO'), ('dw_p21', 'Mode 1 dwell time'), ('switch_p2', 'switches / min'),
           ('sync', 'synchrony'), ('metastability', 'metastability'), ('fc_mean', 'mean FC')]
def d_eff(c, m):
    return (m.mean() - c.mean()) / np.sqrt((c.var(ddof=1) + m.var(ddof=1)) / 2)
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.3))
ys = np.arange(len(METRICS))[::-1]
for i, (key, lab) in enumerate(METRICS):
    c, m = EMP['CN'][key].to_numpy(float), EMP['MCI'][key].to_numpy(float)
    boot = [d_eff(rng.choice(c, len(c)), rng.choice(m, len(m))) for _ in range(5000)]
    ax.errorbar(d_eff(c, m), ys[i] + 0.21, xerr=[[d_eff(c, m) - np.percentile(boot, 2.5)], [np.percentile(boot, 97.5) - d_eff(c, m)]],
                fmt='o', color=C['data'], ms=4, lw=1, capsize=0, label=NAME['data'] if i == 0 else None)
    for s_, mdl in enumerate(('GSL', 'linear', 'a0')):
        ax.plot(d_eff(SIM[(mdl, 'CN')][key], SIM[(mdl, 'MCI')][key]), ys[i] + 0.07 - 0.14 * s_, 'D', color=C[mdl], ms=3.5,
                label=NAME[mdl] if i == 0 else None)
ax.axvline(0, color='0.6', lw=0.8)
ax.set(yticks=ys, yticklabels=[l for _, l in METRICS], xlabel='MCI − CN (Cohen\'s d)')
ax.set_title('The models shift every metric in the direction of the data', fontsize=SIZES[1])
h_, l_ = ax.get_legend_handles_labels(); order = [l_.index(NAME[k]) for k in ('data', 'GSL', 'linear', 'a0')]
ax.legend([h_[i] for i in order], [l_[i] for i in order], loc='center left', bbox_to_anchor=(1.02, 0.5))
save(fig, 'group_differences_data_vs_model.png')


# %% Cell F3 — Fig. 7: data vs phase-randomised surrogates
# Methods (surrogates.png):
# 1. 200 multivariate phase-randomised surrogates of each empirical run (common random phases across parcels,
#    preserving every regional spectrum and the zero-lag FC), labelled exactly as the data.
# 2. Left: for each metric and group, z = (data group mean - mean of the 200 surrogate group means) / their SD;
#    the grey band is |z| < 1.96.
# 3. Middle and right: occupancy of the eight modes, data (black) and the 2.5-97.5% range of surrogate group means.
SZ = np.load(os.path.join(STEP4_DIR, 'surrogates_metrics.npz'), allow_pickle=True)
keys = [str(k) for k in SZ['keys']]
MAIN = [('fo_p21', 'Mode 1 FO'), ('dw_p21', 'Mode 1 dwell'), ('switch_p2', 'switches / min'),
        ('sync', 'synchrony'), ('metastability', 'metastability')]
GCOL = {'CN': '#4D4D4D', 'MCI': '#CC79A7'}
fig = plt.figure(figsize=(WIDTH, 2.0)); gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1])
ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1]); ax2 = fig.add_subplot(gs[2], sharey=ax1)
ys = np.arange(len(MAIN))[::-1]
ax0.axvspan(-1.96, 1.96, color='0.92', lw=0)
for g, off in (('CN', 0.12), ('MCI', -0.12)):
    S = SZ[g]                                                             # runs x surrogates x keys
    if len(EMP[g]) != S.shape[0]:
        print(f'WARNING {g}: {len(EMP[g])} empirical runs vs {S.shape[0]} in the surrogate file')
    for i, (key, _) in enumerate(MAIN):
        null = np.nanmean(S[:, :, keys.index(key)], axis=0); obs = EMP[g][key].mean()
        ax0.plot((obs - null.mean()) / null.std(), ys[i] + off, 'o', color=GCOL[g], ms=4, label=g if i == 0 else None)
    a_ = ax1 if g == 'CN' else ax2
    idx = [keys.index(f'fo_p2{k + 1}') for k in range(K)]
    nm = np.nanmean(S[:, :, idx], axis=0)                                 # surrogates x modes
    lo, hi = np.percentile(nm, [2.5, 97.5], axis=0); xk = np.arange(1, K + 1)
    a_.fill_between(xk, lo, hi, color='0.8', lw=0, label='surrogates')
    a_.plot(xk, fo_profile(EMP[g]), 'o-', color=C['data'], ms=3, lw=1, label='data')
    a_.set(xticks=xk, xlabel='mode'); a_.set_title(g, color=GCOL[g])
ax0.axvline(0, color='0.6', lw=0.8)
ax0.set(yticks=ys, yticklabels=[l for _, l in MAIN], xlabel='z (data vs surrogates)')
ax0.legend(loc='lower right', handletextpad=0.2)
ax1.set_ylabel('fractional occupancy'); plt.setp(ax2.get_yticklabels(), visible=False)
ax1.legend(loc='upper right', handlelength=1)
save(fig, 'surrogates.png')


# %% Cell F4 — modes re-derived by clustering: data, model and controls
# Methods (recluster.png):
# 1. Leading eigenvectors of all runs of each data set (data: 76 runs; each model: 200 simulated runs) clustered on
#    their own with spherical k-means, K = 8, 50 initialisations.
# 2. Left: cosine between each voxel mode of the paper (averaged in parcels) and its matched centroid (Hungarian).
# 3. Right: matched cosines between model and data centroids, sorted; grey = range over 20 split halves of the
#    empirical runs (half vs half), i.e. the agreement expected from sampling alone.
RC = np.load(os.path.join(STEP4_DIR, 'recluster.npz'))
def matched(A, B):
    S = A @ B.T; r, c = linear_sum_assignment(-S); return np.sort(S[r, c])[::-1]
fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.0))
xk = np.arange(1, K + 1)
for s_, (nm_, off) in enumerate((('data', -0.24), ('GSL', -0.08), ('linear', 0.08), ('a0', 0.24))):
    ax[0].plot(xk + off, RC[f'cosref_{nm_}'], 'o', color=C[nm_], ms=3.5, label=NAME[nm_])
ax[0].set(xticks=xk, xlabel="paper's mode", ylabel='cosine with matched centroid', ylim=(0, 1.05))
ax[0].set_title('Each data set re-finds the paper\'s modes', fontsize=SIZES[1])
ax[0].legend(loc='lower left')
sp = RC['split']; rank = np.arange(1, K + 1)
ax[1].fill_between(rank, sp.min(0), sp.max(0), color='0.85', lw=0, label='data, half vs half')
for nm_ in ('GSL', 'linear', 'a0'):
    ax[1].plot(rank, matched(RC[f'C_{nm_}'], RC['C_data']), 'o-', color=C[nm_], ms=3, lw=1, label=NAME[nm_])
ax[1].set(xticks=rank, xlabel='matched pair (sorted)', ylabel='cosine with data centroid', ylim=(0, 1.05))
ax[1].set_title('Model modes match the data\'s as well as its halves do', fontsize=SIZES[1])
ax[1].legend(loc='lower left')
save(fig, 'recluster.png')


# %% Cell F5 — Figs. 3 and 4: validation, parameters, effective connectivity (step 3)
# Numbers printed by the notebooks are used only where the saved state does not hold them (fallbacks below).
FP = json.load(open(os.path.join(FINAL_DIR, 'final_params.json')))
W = np.load(os.path.join(FINAL_DIR, 'W.npy')); SC = np.load(os.path.join(FINAL_DIR, 'SC.npy'))
PM, PP = load_pkl(PKL_MAIN), load_pkl(PKL_PERM)
PROF = pd.DataFrame(PM.get('PROF', []))
if PROF.empty:
    print('PROF not in', PKL_MAIN, '-> k profile panels skipped')
LAM = pd.DataFrame(FP['lambda_scan'])
VAL_A0 = 0.01422                                    # Cell 8: standard Hopf (a = 0, k free) validation loss
AZ = PP.get('AZ')
if isinstance(AZ, dict) and 'val' in AZ: VAL_A0 = float(AZ['val'])
CEILING = 0.939                                     # Cell 8: split-half FC ceiling
SC_ONLY = dict(val=0.03992, r=0.413, fc_sd=0.010)   # Cell 16
EC_FIT = dict(val=float(LAM.val.min()), r=float(LAM.sort_values('val').iloc[0].r_FC_B), fc_sd=0.123)   # fc_sd: Cell 8
EMP_FC_SD = 0.132
K_FINAL = FP['k_Hz']

# Methods (step3_val.png):
# 1. Left: validation loss (half B of the participants) of the model refitted at fixed node rate k, with the
#    effective connectivity of the final model frozen; dashed line = standard Hopf node (a = 0, k free).
# 2. Middle: excitability parameter a at each k (a < 1 Type II, a >= 1 Type I).
# 3. Right: held-out FC correlation for four strengths of the prior on the effective-connectivity gains;
#    dashed line = split-half ceiling of the data. The lowest validation loss chose lambda.
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.9))
if not PROF.empty:
    ax[0].plot(PROF.k_Hz, PROF.val, 'o-', color=C['GSL'], label='GSL')
    ax[0].axhline(VAL_A0, color=C['a0'], ls='--', lw=1, label='standard Hopf')
    ax[0].axvline(K_FINAL, color='0.7', lw=0.8, zorder=0)
    ax[0].set(xscale='log', xlabel='node rate k (Hz)', ylabel='validation loss')
    ax[0].legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, columnspacing=0.8)
    ax[1].plot(PROF.k_Hz, PROF.a, 'o-', color=C['GSL']); ax[1].axhline(1, color='0.6', ls='--', lw=0.8)
    xm = np.sqrt(PROF.k_Hz.min() * PROF.k_Hz.max())
    ax[1].text(xm, 1.02, 'Type I', ha='left', va='bottom', fontsize=SIZES[1])
    ax[1].text(xm, 0.98, 'Type II', ha='left', va='top', fontsize=SIZES[1])
    ax[1].axvline(K_FINAL, color='0.7', lw=0.8, zorder=0)
    ax[1].set(xscale='log', xlabel='node rate k (Hz)', ylabel='a')
lam = LAM.sort_values('lam')
ax[2].plot(lam.lam, lam.r_FC_B, 'o-', color=C['EC'])
ax[2].axhline(CEILING, color='0.6', ls='--', lw=0.8); ax[2].text(lam.lam.min(), CEILING, 'ceiling', va='bottom', fontsize=SIZES[1])
ax[2].set(xscale='log', xlabel='EC prior strength λ', ylabel='held-out FC r', ylim=(0.7, 0.97))
save(fig, 'step3_val.png')

# Methods (step3_param.png):
# 1. Left: MCI - CN difference of the slow time scale at each node rate k (EC frozen), group parameters fitted on
#    all participants of each group.
# 2. Other panels: MCI - CN differences of G, a and tau_slow at k = 0.03 Hz (vertical line) against 200 permutations
#    of the group labels across participants, each refitted from the harmonised features.
perm_csv = os.path.join(STEP3_DIR, 'perm_results.csv')
NULL = pd.read_csv(perm_csv) if os.path.exists(perm_csv) else None
OBS = PP.get('OBS') or {'G': -0.078, 'a': -0.045, 'tau_slow_s': -1.026}           # fallback: Cell 9 printout
fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.8))
if not PROF.empty:
    ax[0].plot(PROF.k_Hz, PROF.d_tau_slow_s, 'o-', color=C['GSL']); ax[0].axhline(0, color='0.6', lw=0.8)
    ax[0].set(xscale='log', xlabel='node rate k (Hz)', ylabel='Δ τ$_{slow}$ (s), MCI − CN')
for a_, (key, lab) in zip(ax[1:], (('G', 'G'), ('a', 'a'), ('tau_slow_s', 'τ$_{slow}$ (s)'))):
    if NULL is not None:
        nl = NULL[key].to_numpy(float); p = (1 + np.sum(np.abs(nl) >= abs(OBS[key]))) / (1 + len(nl))
        a_.hist(nl, bins=25, color='0.8')
        a_.axvline(OBS[key], color=C['GSL'], lw=1.5)
        a_.set_title(f'p = {p:.2f}', fontsize=SIZES[1])
    a_.set(xlabel=f'Δ {lab}', yticks=[])
    a_.spines['left'].set_visible(False)
save(fig, 'step3_param.png')

# Methods (step3_ec.png):
# 1. Left: cumulative distribution over nodes of the largest input weight (row maximum of the row-normalised matrix),
#    learned effective connectivity vs the structural connectivity it is masked by.
# 2. Middle: each connection's learned weight vs its structural weight (both row-normalised, log scales).
# 3. Right: held-out FC correlation (relative to the split-half ceiling) and SD of the model FC across connections
#    (relative to the data), with learned EC and with SC only (Cell 16); dashed line = data.
Wsc = SC / SC.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.9))
for M_, k_, lab, yq in ((Wsc, 'SC', 'SC', 0.9), (W, 'EC', 'learned EC', 0.25)):
    v = np.sort(M_.max(1)); ax[0].step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=C[k_])
    ax[0].text(np.quantile(v, yq) + 0.04, yq, lab, color=C[k_], va='center', fontsize=SIZES[1])   # direct label
ax[0].axvline(0.5, color='0.4', ls='--', lw=0.8)
ax[0].set(xlabel='largest input weight', ylabel='fraction of nodes', xlim=(0, 1), ylim=(0, 1.02))
ax[0].set_title(f'{int((W.max(1) > 0.5).sum())}/{W.shape[0]} nodes dominated by one input', fontsize=SIZES[1])
msk = SC > 0
ax[1].scatter(Wsc[msk], W[msk], s=1, color=C['EC'], alpha=0.25, lw=0, rasterized=True)
lim = [max(1e-5, min(Wsc[msk].min(), W[msk][W[msk] > 0].min())), 1]
ax[1].plot(lim, lim, color='0.5', lw=0.8, ls='--')
ax[1].set(xscale='log', yscale='log', xlabel='SC weight', ylabel='EC weight', xlim=lim, ylim=lim)
bars = [('FC r\n/ ceiling', EC_FIT['r'] / CEILING, SC_ONLY['r'] / CEILING), ('FC SD\n/ data', EC_FIT['fc_sd'] / EMP_FC_SD, SC_ONLY['fc_sd'] / EMP_FC_SD)]
xb = np.arange(len(bars))
ax[2].bar(xb - 0.18, [b[1] for b in bars], 0.34, color=C['EC'], label='learned EC')
ax[2].bar(xb + 0.18, [b[2] for b in bars], 0.34, color=C['SC'], label='SC only')
ax[2].axhline(1, color='k', ls='--', lw=0.8)
ax[2].set(xticks=xb, xticklabels=[b[0] for b in bars], ylim=(0, 1.35), ylabel='fraction of data')
ax[2].legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1, columnspacing=0.6)
save(fig, 'step3_ec.png')


# %% Cell F6 — style block for your own scripts (mode maps, Mode 1 group plot, severity, step-2 figures)
# Paste these lines at the top of the script / notebook, before any plotting, and make each figure
# figsize=(WIDTH, height) with WIDTH = 5.2 (draft text width) — then fonts come out at 7-9 pt in the PDF.
# For nilearn plot_stat_map pass e.g. annotate=True and set colorbar fontsize via the returned display.
#
# import matplotlib as mpl
# WIDTH, SIZES = 5.2, (9, 8, 7)
# mpl.rcParams.update({'font.size': SIZES[0], 'axes.titlesize': SIZES[0], 'axes.labelsize': SIZES[0],
#     'legend.fontsize': SIZES[1], 'xtick.labelsize': SIZES[2], 'ytick.labelsize': SIZES[2],
#     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
#     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
