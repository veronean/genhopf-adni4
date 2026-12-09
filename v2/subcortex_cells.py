# =====================================================================================================
# v2 — cortical + subcortical parcellation (Schaefer-200 + Tian S1, 216 nodes)
# Cells to add to the PARCELLATION notebook, in this order:
#   S1  build the combined atlas (Schaefer 1-200 unchanged, Tian S1 as 201-216)        seconds
#   --  existing parcellation cell, with the PARC flag (edit below)                     ~ as in v1
#   S2  216 x 216 SC: our HCP counts for cortex + ENIGMA HCP SC for the subcortex       seconds
#   S3  checks before fitting: coverage, signal, FC reliability, voxel-mode capture     ~ 1-2 min
# =====================================================================================================

# %% Cell S1 — combined atlas: Schaefer-200 (labels 1-200, unchanged) + Tian S1 subcortex (labels 201-216)
# Node k of the model = atlas label k + 1, as in v1, so every downstream cell (atl == i + 1) keeps working.
# Tian S1 must be the FSL / MNI152NLin6Asym version (the C-PAC outputs are in MNI152NLin6ASym), i.e. the file
# WITHOUT "2009cAsym" in its name. Voxels claimed by both atlases stay cortical (Schaefer wins); the cell counts them.
import os, numpy as np, pandas as pd, nibabel as nib
from nilearn.image import resample_to_img

SCHAEFER_PATH = 'conn_data/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz'
SCHAEFER_INFO = 'conn_data/atlas_data.csv'                    # ROI Label, ROI Name, R, A, S (200 rows)
TIAN_PATH     = 'conn_data/Tian_Subcortex_S1_3T.nii.gz'       # <- Tian2020MSA, 3T, Subcortex-Only, scale 1
TIAN_LABELS   = 'conn_data/Tian_Subcortex_S1_3T_label.txt'    # <- its label file (one name per line); optional
DROP_TIAN     = []      # structures to leave out in BOTH hemispheres if Cell S3 says their coverage is too poor, e.g. ['AMY']
OUT_ATLAS     = 'conn_data/Schaefer200_TianS1_MNI152NLin6Asym_2mm.nii.gz'
OUT_INFO      = 'conn_data/atlas_data_S200_TianS1.csv'

sch_img = nib.load(SCHAEFER_PATH)
sch = np.asarray(sch_img.dataobj).astype(int)
tian_img = nib.load(TIAN_PATH)
tian_native = np.asarray(tian_img.dataobj).astype(int)
print(f'Schaefer: grid {sch.shape}, voxel {sch_img.header.get_zooms()[:3]}, labels {sch.max()}')
print(f'Tian:     grid {tian_native.shape}, voxel {tian_img.header.get_zooms()[:3]}, labels {np.unique(tian_native[tian_native > 0]).size} (max {tian_native.max()})')
assert sch.max() == 200, 'expected the 200-parcel Schaefer atlas'
assert np.unique(tian_native[tian_native > 0]).size == 16, 'expected Tian scale S1 (16 regions)'
if np.allclose(tian_img.affine, sch_img.affine) and tian_native.shape == sch.shape:
    tian = tian_native
else:                                                          # nearest neighbour: labels stay labels
    tian = np.asarray(resample_to_img(tian_img, sch_img, interpolation='nearest', force_resample=True,
                                      copy_header=True).dataobj).astype(int)
assert os.path.exists(TIAN_LABELS), f'{TIAN_LABELS} missing: it comes with the atlas (needed to map Tian regions onto the SC)'
names = [l.strip() for l in open(TIAN_LABELS) if l.strip()]
assert len(names) == 16, f'{TIAN_LABELS}: {len(names)} names, expected 16'

keep = [k for k in range(1, 17) if names[k - 1].split('-')[0] not in DROP_TIAN]
newlab = {k: 200 + j + 1 for j, k in enumerate(keep)}                # consecutive labels 201 ... 200 + len(keep)
comb = sch.copy()
overlap = (sch > 0) & (tian > 0)
for k in keep:
    comb[(sch == 0) & (tian == k)] = newlab[k]
aff = sch_img.affine
rows = pd.read_csv(SCHAEFER_INFO).to_dict('records')
for k in keep:
    v_nat = int((tian_native == k).sum()) * float(np.prod(tian_img.header.get_zooms()[:3])) / 8.0   # in 2-mm voxels
    ijk = np.argwhere(comb == newlab[k])
    xyz = (aff @ np.c_[ijk, np.ones(len(ijk))].T)[:3].mean(1) if len(ijk) else np.full(3, np.nan)
    hemi = 'LH' if xyz[0] < 0 else 'RH'
    struct = names[k - 1].split('-')[0]
    rows.append({'ROI Label': newlab[k], 'ROI Name': f'Tian_{hemi}_Subcortex_{struct}', 'R': round(xyz[0], 1), 'A': round(xyz[1], 1), 'S': round(xyz[2], 1)})
    print(f'  {newlab[k]}: {names[k - 1]:10s} -> {rows[-1]["ROI Name"]:26s} {len(ijk):5d} voxels (expected ~{v_nat:.0f}), '
          f'{int((overlap & (tian == k)).sum()):3d} given to Schaefer, centroid {np.round(xyz, 1)}')
info = pd.DataFrame(rows)
nib.save(nib.Nifti1Image(comb.astype(np.int16), aff, sch_img.header), OUT_ATLAS)
info.to_csv(OUT_INFO, index=False)
print(f'\n{OUT_ATLAS}: {np.unique(comb[comb > 0]).size} labels | Tian voxels lost to Schaefer: {overlap.sum()} '
      f'of {(tian > 0).sum()} | hemispheres: {(info["ROI Name"].str.contains("Tian_LH")).sum()} LH, {(info["ROI Name"].str.contains("Tian_RH")).sum()} RH')
assert np.unique(comb[comb > 0]).size == 200 + len(keep), 'some Tian region vanished in the resampling'
print(f'{200 + len(keep)} nodes' + (f' (left out: {DROP_TIAN})' if DROP_TIAN else ''))


# %% EDIT of the existing parcellation cell — replace the two lines ATLAS_PATH = ... and OUT_TS = ... with:
PARC = 'S200+TianS1'                     # 'S200' -> the v1 extraction (200 cortical parcels)
ATLAS_PATH = {'S200': 'conn_data/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz',
              'S200+TianS1': 'conn_data/Schaefer200_TianS1_MNI152NLin6Asym_2mm.nii.gz'}[PARC]
OUT_TS = {'S200': '/home/veronese/Project/colab/ADNI4/adni4_schaefer200',
          'S200+TianS1': '/home/veronese/Project/colab/ADNI4/adni4_schaefer200_tianS1'}[PARC]
# (keep GROUP_DIRS, FILE_GLOB, EXCLUDE as they are; DRY_RUN = False). Nothing else changes: the cell reads N_PARC
# from the atlas, so it writes (T x 216) arrays and the same manifest.csv.


# %% Cell S2 — 216 x 216 SC for the model (counts, so the step-3 loader log1p + Frobenius works unchanged)
# Cortex-cortex: our HCP count matrix, unchanged (so the v1 cortical SC is exactly the same).
# Subcortex rows/columns: SC_SOURCE = 'enigma' -> HCP group SC of the ENIGMA Toolbox (Schaefer-200 + 14 FreeSurfer
#   structures: accumbens, amygdala, caudate, hippocampus, pallidum, putamen, thalamus x 2), mapped onto Tian S1
#   (HIP<-hippocampus, AMY<-amygdala, aTHA and pTHA<-thalamus, NAc<-accumbens, GP<-pallidum, PUT<-putamen,
#   CAU<-caudate), and put on our count scale by quantile matching on the cortical edges both matrices have.
#   SC_SOURCE = 'full' -> no tractography for the subcortex: every subcortical row/column is connected to every
#   node with the median cortical weight (the EC decides). In the model the SC acts mainly as a mask (Cell 17).
# ENIGMA: clone https://github.com/MICA-MNI/ENIGMA and set ENIGMA_DIR; the cell first tries the Python API, then
# looks for the HCP csv files itself.
import os, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr

SC_SOURCE  = 'enigma'                                   # 'enigma' | 'full'
SC_CTX     = 'conn_data/Schaefer2018_200Parcels_7Networks_count.csv'
ENIGMA_DIR = os.path.expanduser('~/software/ENIGMA')     # <- where the ENIGMA repository was cloned
OUT_SC     = 'conn_data/SC_S200_TianS1_count.csv'
info = pd.read_csv('conn_data/atlas_data_S200_TianS1.csv')
TIAN_TO_ASEG = {'HIP': 'hippo', 'AMY': 'amyg', 'aTHA': 'thal', 'pTHA': 'thal', 'NAc': 'accumb', 'GP': 'pal', 'PUT': 'put', 'CAU': 'caud'}

C200 = np.loadtxt(SC_CTX); np.fill_diagonal(C200, 0)
iu = np.triu_indices(200, 1)
N_CTX, N_ALL = 200, len(info)
SC216 = np.zeros((N_ALL, N_ALL)); SC216[:N_CTX, :N_CTX] = C200
sub_names = info['ROI Name'].iloc[N_CTX:].tolist()                    # Tian_LH_Subcortex_HIP ...
sub_hemi = [s.split('_')[1][0] for s in sub_names]                    # 'L' / 'R'
sub_struct = [s.split('_')[3] for s in sub_names]

def enigma_sc():
    """returns (ctx 200x200, sctx 14 x (200 [+14]), sctx labels) from the ENIGMA HCP data"""
    try:
        from enigmatoolbox.datasets import load_sc
        ctx, ctx_lab, sctx, sctx_lab = load_sc(parcellation='schaefer_200')
        return np.asarray(ctx, float), np.asarray(sctx, float), [str(s) for s in sctx_lab], 'enigmatoolbox.load_sc'
    except Exception as err:
        print('ENIGMA python API not usable here (', type(err).__name__, err, ') -> reading the csv files')
    cand = sorted(glob.glob(os.path.join(ENIGMA_DIR, '**', 'hcp_connectivity', '*'), recursive=True))
    pick = lambda *keys: [f for f in cand if all(k in os.path.basename(f).lower() for k in keys)]
    f_ctx = [f for f in pick('struc', 'schaefer_200') if 'sctx' not in os.path.basename(f).lower() and f.endswith('.csv') and 'label' not in f.lower()]
    f_sctx = [f for f in pick('struc', 'sctx', 'schaefer_200') if f.endswith('.csv') and 'label' not in f.lower()]
    f_lab = [f for f in pick('sctx', 'label') if f.endswith('.csv')] or [f for f in cand if 'sctx' in f.lower() and 'label' in f.lower()]
    print('ENIGMA files found:', [os.path.basename(f) for f in f_ctx + f_sctx + f_lab])
    if not (len(f_ctx) == 1 and len(f_sctx) == 1 and f_lab):
        raise FileNotFoundError(f'could not identify the ENIGMA schaefer_200 structural files under {ENIGMA_DIR}; '
                                f'candidates: {[os.path.basename(f) for f in cand][:40]}')
    lab = pd.read_csv(f_lab[0], header=None).iloc[:, 0].astype(str).tolist()
    return np.loadtxt(f_ctx[0], delimiter=','), np.loadtxt(f_sctx[0], delimiter=','), lab, 'csv'

if SC_SOURCE == 'enigma':
    E_ctx, E_sctx, E_lab, how = enigma_sc()
    E_lab = [l for l in E_lab if l.lower() not in ('', 'nan')][:E_sctx.shape[0]]
    print(f'ENIGMA via {how}: cortex {E_ctx.shape}, subcortex {E_sctx.shape}, labels {E_lab}')
    assert E_ctx.shape == (200, 200) and E_sctx.shape[0] == 14 and E_sctx.shape[1] in (200, 214), 'unexpected ENIGMA shapes'
    both = (C200[iu] > 0) & (E_ctx[iu] > 0)
    rho = spearmanr(C200[iu][both], E_ctx[iu][both]).correlation
    print(f'cortical block, ours vs ENIGMA: {both.mean():.0%} of pairs in both, Spearman {rho:.2f} on shared edges '
          f'| density ours {(C200[iu] > 0).mean():.0%}, ENIGMA {(E_ctx[iu] > 0).mean():.0%}')
    if rho < 0.5:
        print('WARNING: low agreement -> node order or units differ; check before using the ENIGMA rows')
    # quantile map ENIGMA weight -> our log1p(count), fitted on the shared cortical edges
    qs = np.linspace(0, 1, 201)
    e_q = np.quantile(E_ctx[iu][both], qs); o_q = np.quantile(np.log1p(C200[iu][both]), qs)
    to_count = lambda v: np.where(v > 0, np.expm1(np.interp(v, e_q, o_q)), 0.0)
    if E_sctx.shape[1] == 214:      # 14 subcortical + 200 cortical columns: the subcortical block is the symmetric one
        asym = lambda B: np.abs(B - B.T).sum() / max(np.abs(B).sum(), 1e-12)
        first, last = E_sctx[:, :14], E_sctx[:, 200:]
        S_sub, S_ctx = (first, E_sctx[:, 14:]) if asym(first) <= asym(last) else (last, E_sctx[:, :200])
        print(f'subcortical block taken from the {"first" if asym(first) <= asym(last) else "last"} 14 columns '
              f'(asymmetry {min(asym(first), asym(last)):.3f} vs {max(asym(first), asym(last)):.3f})')
    else:
        S_sub, S_ctx = None, E_sctx
    def aseg_row(hemi, struct):
        key = TIAN_TO_ASEG[struct]
        hits = [i for i, l in enumerate(E_lab) if key in l.lower() and l.strip()[0].upper() == hemi]
        assert len(hits) == 1, f'{hemi} {struct}: ENIGMA labels {E_lab}'
        return hits[0]
    rows_e = [aseg_row(h, s) for h, s in zip(sub_hemi, sub_struct)]
    for a, ra in enumerate(rows_e):
        w = to_count(S_ctx[ra])
        SC216[N_CTX + a, :N_CTX] = w; SC216[:N_CTX, N_CTX + a] = w
        for b, rb in enumerate(rows_e):
            if a == b: continue
            if S_sub is not None and ra != rb:
                SC216[N_CTX + a, N_CTX + b] = to_count(S_sub[ra, rb])
            elif ra == rb:     # aTHA <-> pTHA: one FreeSurfer thalamus, no tractography between the two -> a strong edge
                SC216[N_CTX + a, N_CTX + b] = np.expm1(np.quantile(np.log1p(C200[C200 > 0]), 0.9))   # (my pick: 90th pct)
    if S_sub is None:
        print('ENIGMA gives no subcortex-subcortex block here -> those edges are set to the median cortical weight (mask only)')
        blk = SC216[N_CTX:, N_CTX:]; blk[blk == 0] = np.median(C200[C200 > 0]); np.fill_diagonal(blk, 0)
elif SC_SOURCE == 'full':
    med = np.median(C200[C200 > 0])
    SC216[N_CTX:, :] = med; SC216[:, N_CTX:] = med; SC216[:N_CTX, :N_CTX] = C200; np.fill_diagonal(SC216, 0)
else:
    raise ValueError(SC_SOURCE)

SC216 = np.maximum(SC216, SC216.T)                                 # symmetric, as the cortical block
assert np.allclose(SC216[:N_CTX, :N_CTX], C200), 'cortical block changed'
np.savetxt(OUT_SC, SC216)
# what the model will see after its own normalisation (log1p, Frobenius, row normalisation)
L = np.log1p(SC216); Wr = L / L.sum(1, keepdims=True)
print(f'\nsaved {OUT_SC} ({SC_SOURCE}) | density: cortex {(C200[iu] > 0).mean():.0%}, subcortex rows {(SC216[N_CTX:] > 0).mean():.0%}')
print('share of each subcortical node\'s input coming from subcortex (row-normalised log1p SC):')
print('  ' + ', '.join(f'{n.split("_")[1]}-{n.split("_")[3]} {Wr[N_CTX + i, N_CTX:].sum():.2f}' for i, n in enumerate(sub_names)))
print(f'share of cortical input coming from subcortex: median {np.median(Wr[:N_CTX, N_CTX:].sum(1)):.3f}, max {Wr[:N_CTX, N_CTX:].sum(1).max():.3f}')


# %% Cell S3 — checks before fitting (run after the extraction): is the subcortical signal usable?
# Reads both extractions (v1 S200 and S200+TianS1). Prints:
#  a) identity: the 200 cortical series must be identical in the two extractions (Schaefer voxels unchanged)
#  b) coverage of each subcortical parcel across runs (C-PAC functional mask) and its signal SD vs cortex
#  c) FC reliability per node: split-half (random halves of participants, 200 splits) correlation of each node's
#     FC row, cortex vs subcortex; mean FC of subcortex with cortex and within subcortex
#  d) how much of each voxel LEiDA mode the parcel representation captures, 200 vs 216 parcels (R^2 of the
#     parcel-mean approximation inside the brain mask, and inside the subcortical GM)
# Decision rules, fixed before looking:  a parcel enters the fit if its coverage is >= 50 % in >= 95 % of runs;
# the fit is worth running if the subcortical median split-half r is >= 0.5 (else it is fitted mostly to noise).
import os, numpy as np, pandas as pd, nibabel as nib
from nilearn.image import resample_to_img
TS_OLD   = '/home/veronese/Project/colab/ADNI4/adni4_schaefer200'
TS_NEW   = '/home/veronese/Project/colab/ADNI4/adni4_schaefer200_tianS1'
MODES    = '/home/veronese/Project/colab/ADNI4/PHASE2_RESULTS_FINAL3/global_regress_joint/adjK8agesex/modes_K8_frozen.nii.gz'
ATLAS216 = 'conn_data/Schaefer200_TianS1_MNI152NLin6Asym_2mm.nii.gz'
BRAIN    = '/data/sw/fsl-6.0.6.4/data/standard/MNI152_T1_2mm_brain_mask.nii.gz'
EXCLUDED = 'config/excluded_runs.txt'          # one run id per line (group_sub_ses), as in the repository; optional
N_SPLIT, MIN_COV, MIN_RUNS = 200, 0.5, 0.95

def load_set(d):
    m = pd.read_csv(os.path.join(d, 'manifest.csv'), dtype={'sub': str, 'ses': str, 'low_coverage_parcels': str})
    m['run'] = m['group'] + '_' + m['sub'] + '_' + m['ses']
    return m.set_index('run')
mo, mn = load_set(TS_OLD), load_set(TS_NEW)
excl = [l.strip() for l in open(EXCLUDED)] if os.path.exists(EXCLUDED) else []
runs = [r for r in mn.index if r in mo.index and r not in excl]
print(f'{len(runs)} runs in both extractions ({len(excl)} excluded) | CN {sum(r.startswith("CN") for r in runs)}, MCI {sum(r.startswith("MCI") for r in runs)}')
fpath = lambda m, r, d: m.loc[r, 'ts_file'] if os.path.exists(m.loc[r, 'ts_file']) else os.path.join(d, os.path.basename(m.loc[r, 'ts_file']))
TS = {r: np.load(fpath(mn, r, TS_NEW)) for r in runs}
N_ALL = next(iter(TS.values())).shape[1]; SUB = np.arange(200, N_ALL)
names = pd.read_csv('conn_data/atlas_data_S200_TianS1.csv')['ROI Name'].tolist()

# a) identity of the cortical series
dmax = max(np.abs(TS[r][:, :200] - np.load(fpath(mo, r, TS_OLD))).max() for r in runs)
print(f'a) max |difference| of the 200 cortical series between extractions: {dmax:.2e}  (expect 0)')

# b) coverage and signal
cov_low = np.zeros(N_ALL)
for r in runs:
    s = str(mn.loc[r, 'low_coverage_parcels'])
    if s not in ('', 'nan'):
        for p in s.split():
            cov_low[int(float(p)) - 1] += 1
frac_ok = 1 - cov_low / len(runs)
sd = np.array([TS[r].std(0) for r in runs])                                  # runs x nodes
sd_rel = np.median(sd / np.median(sd[:, :200], 1, keepdims=True), 0)
zero = np.array([(TS[r].std(0) == 0) for r in runs]).sum(0)
print('b) subcortical parcels: runs with coverage >= 50 % | median SD relative to cortex | runs with zero signal')
for i in SUB:
    flag = '' if frac_ok[i] >= MIN_RUNS and zero[i] == 0 else '   <- fails the coverage rule'
    print(f'   {names[i]:26s} {frac_ok[i]:5.0%} | {sd_rel[i]:.2f} | {zero[i]}{flag}')
KEEP_SUB = [i for i in SUB if frac_ok[i] >= MIN_RUNS and zero[i] == 0]
print(f'   -> {len(KEEP_SUB)}/{len(SUB)} subcortical parcels pass')

# c) FC reliability per node
def fc(r):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.corrcoef(TS[r].T)
FCs = {r: np.nan_to_num(fc(r)) for r in runs}
subj = pd.Series({r: '_'.join(r.split('_')[:2]) for r in runs})
usub = subj.unique(); rng = np.random.default_rng(0)
rel = np.zeros((N_SPLIT, N_ALL))
for s in range(N_SPLIT):
    perm = rng.permutation(usub); A = set(perm[:len(usub) // 2])
    FA = np.mean([FCs[r] for r in runs if subj[r] in A], 0); FB = np.mean([FCs[r] for r in runs if subj[r] not in A], 0)
    for i in range(N_ALL):
        m = np.arange(N_ALL) != i
        rel[s, i] = np.corrcoef(FA[i, m], FB[i, m])[0, 1]
relm = rel.mean(0)
FCm = np.mean([FCs[r] for r in runs], 0)
print(f'c) split-half r of FC rows (mean over {N_SPLIT} participant splits): cortex median {np.median(relm[:200]):.2f} '
      f'(5th pct {np.percentile(relm[:200], 5):.2f}) | subcortex median {np.median(relm[SUB]):.2f} (min {relm[SUB].min():.2f})')
print(f'   mean FC: cortex-cortex {FCm[:200, :200][np.triu_indices(200, 1)].mean():.3f} | subcortex-cortex '
      f'{FCm[np.ix_(SUB, np.arange(200))].mean():.3f} | subcortex-subcortex {FCm[np.ix_(SUB, SUB)][np.triu_indices(len(SUB), 1)].mean():.3f}')
for i in SUB:
    print(f'   {names[i]:26s} split-half r {relm[i]:.2f} | mean FC with cortex {FCm[i, :200].mean():+.3f}')
print(f'   -> rule: subcortical median split-half r {np.median(relm[SUB]):.2f} {">=" if np.median(relm[SUB]) >= 0.5 else "<"} 0.5')

# d) voxel-mode capture by the parcel representation
mimg = nib.load(MODES); M = np.asarray(mimg.dataobj, float)
atl = np.asarray(resample_to_img(nib.load(ATLAS216), mimg, interpolation='nearest', force_resample=True, copy_header=True).dataobj).astype(int)
brain = np.asarray(resample_to_img(nib.load(BRAIN), mimg, interpolation='nearest', force_resample=True, copy_header=True).dataobj) > 0.5 if os.path.exists(BRAIN) else (np.abs(M).sum(-1) > 0)
brain &= np.abs(M).sum(-1) > 0
def capture(maxlab, region):
    lab = np.where((atl > 0) & (atl <= maxlab), atl, 0)[region]
    out = []
    for k in range(M.shape[-1]):
        v = M[..., k][region]
        means = np.bincount(lab, weights=v, minlength=maxlab + 1) / np.maximum(np.bincount(lab, minlength=maxlab + 1), 1)
        approx = np.where(lab > 0, means[lab], 0.0)
        out.append(1 - ((v - approx)**2).sum() / (v**2).sum())
    return np.array(out)
subgm = brain & (atl > 200)
c200, c216 = capture(200, brain), capture(216, brain)
s200, s216 = capture(200, subgm), capture(216, subgm)
print('d) share of each voxel mode (squared norm) captured by parcel means:')
print('   mode | whole brain: 200 -> 216 parcels | inside Tian S1 voxels: 200 -> 216')
for k in range(M.shape[-1]):
    print(f'   {k + 1}    | {c200[k]:.3f} -> {c216[k]:.3f} | {s200[k]:.3f} -> {s216[k]:.3f}')
pd.DataFrame({'node': names, 'coverage_ok_frac': frac_ok, 'sd_rel_cortex': sd_rel, 'zero_runs': zero,
              'splithalf_r': relm, 'mean_fc_cortex': FCm[:, :200].mean(1)}).to_csv(os.path.join(TS_NEW, 'node_qc.csv'), index=False)
print(f'\nsaved {os.path.join(TS_NEW, "node_qc.csv")}')
