# %% Cell 11b — run-level G with the FINAL model (k and EC of Cell 15, read from disk)
# Needs cells 1-7 only (any kernel where they have run, e.g. the one used for Cell 17). About 1.5 h.
# For each run, G is fitted alone (EC frozen; mu and a fixed at the pooled values of the final model).
# Saves after every 10 runs: if the kernel dies, running the cell again continues where it stopped.
import json, statsmodels.formula.api as smf
FD_ = os.path.join(OUT_DIR, 'final_model')
fp_ = json.load(open(os.path.join(FD_, 'final_params.json')))
WLL_F = np.load(os.path.join(FD_, 'wll.npy'))
K_F = fp_['k_Hz']
P0 = fp_['groups']['pooled']
N_EP_RUN_ = globals().get('N_EP_RUN', N_EP_STAGE2)
EXCLUDE_FILE = 'config/excluded_runs.txt'                   # one run id per line; not in the repository (ADNI DUA)
EXCLUDE = [l.strip() for l in open(EXCLUDE_FILE) if l.strip() and not l.startswith('#')] if os.path.exists(EXCLUDE_FILE) else []
RUN_CSV = os.path.join(OUT_DIR, 'run_level_G_final.csv')

def fit_G_run(tg):
    m = GSLNet(SC, HMAP, mu0=P0['mu'], a0=P0['a'], k0=2 * np.pi * K_F, G0=P0['G'], wll0=WLL_F,
               T_list=tg['T_list'], learn_ec=False, fit_k=False)
    m.u_r.requires_grad_(False); m.u_th.requires_grad_(False)   # node parameters fixed: only G is fitted
    fit(m, tg, n_epochs=N_EP_RUN_, min_epochs=N_EP_RUN_, verbose=False)
    return m.summary()['G']

drop = meta['run_key'].astype(str).apply(lambda s: any(e in s for e in EXCLUDE))
print(f"k {K_F} Hz | start: pooled final model (a {P0['a']:.3f}, mu {P0['mu']:+.3f}, G {P0['G']:.3f}) | "
      f"{N_EP_RUN_} epochs per run | excluded: {meta.loc[drop, 'run_key'].tolist() or 'none found in meta'}")
keys = meta.loc[~drop, 'run_key'].tolist()
rows = pd.read_csv(RUN_CSV).to_dict('records') if os.path.exists(RUN_CSV) else []
done = {r['run_key'] for r in rows}
t0 = time.time()
for i, k in enumerate(keys):
    if k in done:
        continue
    rows.append(dict(run_key=k, G_run=fit_G_run(empirical_targets([TS[k]]))))
    if len(rows) % 10 == 0 or i == len(keys) - 1:
        pd.DataFrame(rows).to_csv(RUN_CSV, index=False)
        print(f'run {len(rows)}/{len(keys)} | {time.time() - t0:.0f}s')

RUNG = meta.merge(pd.DataFrame(rows), on='run_key')
RUNG.to_csv(RUN_CSV.replace('.csv', '_meta.csv'), index=False)
subj = RUNG.groupby('sub').agg(group=('group', 'first'), G=('G_run', 'mean'), age=('age', 'mean'), sex=('sex', 'first'),
                               motion=('motion', 'mean'), manufacturer=(BATCH_COL, lambda s: s.mode()[0]))
subj.to_csv(os.path.join(OUT_DIR, 'subject_level_G_final.csv'))
ols = smf.ols('G ~ group + age + C(sex) + motion + C(manufacturer)', data=subj.reset_index()).fit()
gt = [t for t in ols.params.index if t.startswith('group')][0]
sd_ = subj.groupby('group')['G'].agg(['mean', 'std', 'count'])
print(f"\n=== run-level G, final model (k {K_F} Hz) ===")
print(f"runs {len(RUNG)} | subjects: " + ', '.join(f"{g} {int(r['count'])}" for g, r in sd_.iterrows()))
print('subject-level G: ' + ', '.join(f"{g} {r['mean']:.3f} (SD {r['std']:.3f})" for g, r in sd_.iterrows()))
print(f"ANCOVA (age, sex, motion, manufacturer): group coef {ols.params[gt]:+.3f}, SE {ols.bse[gt]:.3f}, "
      f"p = {ols.pvalues[gt]:.4f}, n = {int(ols.nobs)}")
print(f"group-level fit for comparison (Cell 15): CN {fp_['groups']['CN']['G']:.3f}, MCI {fp_['groups']['MCI']['G']:.3f}")


# %% Cell 18 — GSL vs standard Hopf (a = 0) over several splits of the participants into halves A/B
# Needs cells 1-7 only. For each split: stage 1 of the GSL (k fixed, start of the winning Cell 8 start) and the standard
# Hopf (a = 0, k free), both trained on half A with early stopping on half B, exactly as in Cell 8.
# Seed 7 is the split used for all fits: it should give back the Cell 8 values (GSL 0.01306, a = 0 0.01422).
# About 30 min per split (two stage-1 fits). Saves after every split; running the cell again skips finished splits.
import json
SPLIT_SEEDS = [7, 11, 23, 31, 47, 59, 71, 83]
GSL_START = dict(mu0=0.1, a0=0.6)
fp_ = json.load(open(os.path.join(OUT_DIR, 'final_model', 'final_params.json')))
K_F = fp_['k_Hz']
CSV18 = os.path.join(OUT_DIR, 'gsl_vs_a0_splits.csv')

def halves(seed):                                              # same rule as Cell 7 (subject level, within group)
    rng = np.random.default_rng(seed)
    H = np.empty(len(meta), dtype='<U1')
    for g in ('CN', 'MCI'):
        subs = meta.loc[meta.group == g, 'sub'].unique(); subs = subs[rng.permutation(len(subs))]
        a_set = set(subs[:len(subs) // 2])
        for i in np.flatnonzero(meta.group == g):
            H[i] = 'A' if meta['sub'][i] in a_set else 'B'
    return H

def r_fc(m, tB):
    with torch.no_grad():
        fcm = m()['FC'].cpu().numpy()
    return float(np.corrcoef(fcm[IU], tB['FC'][IU])[0, 1])

print(f"k {K_F} Hz | LAMBDA_WLL {LAMBDA_WLL} | split seed 7 reproduces Cell 7 halves: {(halves(SPLIT_SEED) == HALF).all()}")
R18 = pd.read_csv(CSV18).to_dict('records') if os.path.exists(CSV18) else []
t0 = time.time()
for seed in SPLIT_SEEDS:
    if seed in {r['seed'] for r in R18}:
        continue
    H = halves(seed)
    tA, tB = targets_from(FEAT, meta, np.flatnonzero(H == 'A')), targets_from(FEAT, meta, np.flatnonzero(H == 'B'))
    m = GSLNet(SC, HMAP, k0=2 * np.pi * K_F, G0=1.0, T_list=tA['T_list'], fit_k=False, **GSL_START)
    h = fit(m, tA, val_targets=tB, verbose=False); s = m.summary()
    mz = GSLNet(SC, HMAP, mu0=-0.05, k0=2 * np.pi * K_F, G0=1.0, T_list=tA['T_list'], fit_k=True, a_zero=True)
    hz = fit(mz, tA, val_targets=tB, verbose=False); sz = mz.summary()
    R18.append(dict(seed=seed, val_gsl=min(x['val'] for x in h), val_a0=min(x['val'] for x in hz),
                    r_FC_gsl=r_fc(m, tB), r_FC_a0=r_fc(mz, tB),
                    ceiling=float(np.corrcoef(tA['FC'][IU], tB['FC'][IU])[0, 1]),
                    a=s['a'], mu=s['mu'], G=s['G'], tau=s['tau_slow_s'], f_a0_Hz=sz['f_k_Hz'], tau_a0=sz['tau_slow_s']))
    d = R18[-1]
    print(f"seed {seed:3d} | val GSL {d['val_gsl']:.5f} a=0 {d['val_a0']:.5f} (GSL lower by {1 - d['val_gsl'] / d['val_a0']:.1%}) "
          f"| FC r {d['r_FC_gsl']:.3f} / {d['r_FC_a0']:.3f} (ceiling {d['ceiling']:.3f}) | a {d['a']:.2f} tau {d['tau']:.1f}s "
          f"| {time.time() - t0:.0f}s")
    pd.DataFrame(R18).to_csv(CSV18, index=False)

D18 = pd.DataFrame(R18)
D18['gain'] = 1 - D18.val_gsl / D18.val_a0
print(f"\n=== GSL vs standard Hopf over {len(D18)} splits (k {K_F} Hz) ===")
print(D18.round(4).to_string(index=False))
print(f"GSL lower validation loss in {(D18.gain > 0).sum()}/{len(D18)} splits | gain mean {D18.gain.mean():.1%}, "
      f"SD {D18.gain.std():.1%}, range {D18.gain.min():.1%} to {D18.gain.max():.1%}")
print(f"a over splits: {D18.a.mean():.2f} (range {D18.a.min():.2f}-{D18.a.max():.2f}) | "
      f"tau {D18.tau.mean():.1f} s (range {D18.tau.min():.1f}-{D18.tau.max():.1f})")
