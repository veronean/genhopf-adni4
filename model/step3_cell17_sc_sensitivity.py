# %% Cell 17 — SC sensitivity: would a group-specific SC (e.g. from ADNI4 DTI) change the group parameters?
# Paste after Cell 16 of the step-3 notebook. Needs cells 1-7 (not 8-16) and the final model saved by Cell 15 in
# OUT_DIR/final_model/ (read from disk). No new data: the HCP SC is perturbed in ways a group SC from clinical DTI
# could plausibly differ from it, and the MCI group is refitted (stage 2: EC frozen, a, mu, G free) with the perturbed
# SC, while CN keeps the HCP SC. Shift of the MCI parameters = how much a different SC for MCI would move the
# CN-MCI differences. Reference scales: observed MCI - CN differences (final model) and the noise floors of check E.
#   'global'     all edges x (1 - f)                      -> must give ZERO change (row normalisation): sanity check
#   'noise'      every edge x exp(s * N(0,1))             -> unstructured differences in streamline counts
#   'longrange'  longest 25 % of edges x (1 - f)          -> loss of long association fibres
#   'dmn_limbic' edges within Default + Limbic x (1 - f)  -> AD-like within-network disconnection
#   'dropout'    a fraction p of edges removed (weak ones more likely) -> sparser tractography of clinical DTI
# Each kind is applied symmetrically (upper triangle mirrored).
SENS_GROUP   = 'MCI'
SENS_PERTURB = [('global', 0.3, 0),
                ('noise', 0.1, 0), ('noise', 0.1, 1), ('noise', 0.3, 0), ('noise', 0.3, 1), ('noise', 0.6, 0), ('noise', 0.6, 1),
                ('longrange', 0.2, 0), ('longrange', 0.4, 0),
                ('dmn_limbic', 0.2, 0), ('dmn_limbic', 0.4, 0),
                ('dropout', 0.2, 0), ('dropout', 0.2, 1), ('dropout', 0.5, 0)]
if QUICK:
    SENS_PERTURB = [('global', 0.3, 0), ('noise', 0.3, 0), ('longrange', 0.4, 0), ('dropout', 0.3, 0)]
ATLAS_CSV = os.path.join(os.path.dirname(SC_PATH), 'atlas_data.csv')   # ROI name + RAS centroid (same folder as the SC)
SENS_DIR  = os.path.join(OUT_DIR, 'final_model')

fp_ = json.load(open(os.path.join(SENS_DIR, 'final_params.json')))
WLL_S = np.load(os.path.join(SENS_DIR, 'wll.npy'))
K_S = fp_['k_Hz']
REF = fp_['groups']
OBS = {p: REF['MCI'][p] - REF['CN'][p] for p in ('a', 'mu', 'G', 'tau_slow_s')}
FLOOR = dict(a=0.06, G=0.1, tau_slow_s=3.2)                              # check E null (synthetic, N = 200, 15 subjects/half)

roi = pd.read_csv(ATLAS_CSV).iloc[IDX].reset_index(drop=True)
XYZ = roi[['R', 'A', 'S']].to_numpy(float)
DIST = np.linalg.norm(XYZ[:, None] - XYZ[None], axis=-1)
NET = roi['ROI Name'].str.split('_').str[2].to_numpy()                   # 7Networks_LH_Default_... -> 'Default'
iu_ = np.triu_indices(N, 1)
E_ = SC[iu_] > 0
if not np.isin(NET, ['Default', 'Limbic']).any():
    SENS_PERTURB = [q for q in SENS_PERTURB if q[0] != 'dmn_limbic']; print('no Default/Limbic nodes in this subset: dmn_limbic skipped')
print(f'SC: {E_.mean():.0%} of node pairs connected | networks: ' + ', '.join(f'{n} {c}' for n, c in zip(*np.unique(NET, return_counts=True))))

def perturb_sc(kind, f, seed):
    rng = np.random.default_rng(1000 + seed)
    u = SC[iu_].copy()
    if kind == 'global':
        u *= (1 - f)
    elif kind == 'noise':
        u *= np.exp(f * rng.standard_normal(u.size))
    elif kind == 'longrange':
        d = DIST[iu_]
        u[E_ & (d >= np.quantile(d[E_], 0.75))] *= (1 - f)
    elif kind == 'dmn_limbic':
        s = np.isin(NET, ['Default', 'Limbic'])
        u[s[iu_[0]] & s[iu_[1]]] *= (1 - f)
    elif kind == 'dropout':
        idx = np.flatnonzero(E_)
        w = 1.0 / u[idx]; w /= w.sum()
        u[rng.choice(idx, size=int(round(f * idx.size)), replace=False, p=w)] = 0.0
    S = np.zeros_like(SC); S[iu_] = u; S = S + S.T
    for i in np.flatnonzero(S.sum(1) == 0):                             # never leave a node without inputs
        j = np.argmax(SC[i]); S[i, j] = S[j, i] = SC[i, j]
    return S

def fit_group_sc(S, g):
    tg = TG[(g, None)]
    m = GSLNet(S, HMAP, mu0=REF[g]['mu'], a0=REF[g]['a'], k0=2 * np.pi * K_S, G0=REF[g]['G'], wll0=WLL_S,
               T_list=tg['T_list'], learn_ec=False, fit_k=False)
    fit(m, tg, n_epochs=N_EP_STAGE2, min_epochs=N_EP_STAGE2, verbose=False)
    s = m.summary()
    with torch.no_grad():
        out = m()
        data = make_loss(m, tg)(out)[1]['data']
        fcm = out['FC'].cpu().numpy()
    W_ = S * np.exp(WLL_S); W_ = W_ / W_.sum(1, keepdims=True)
    W0 = SC * np.exp(WLL_S); W0 = W0 / W0.sum(1, keepdims=True)
    return dict(a=s['a'], mu=s['mu'], G=s['G'], tau_slow_s=s['tau_slow_s'], data=data,
                r_FC=float(np.corrcoef(fcm[IU], tg['FC'][IU])[0, 1]),
                dW=float(np.abs(W_ - W0).sum() / np.abs(W0).sum()))        # relative change of the effective coupling

t0 = time.time()
base = fit_group_sc(SC, SENS_GROUP)
print(f"{SENS_GROUP} with HCP SC: a {base['a']:.3f} mu {base['mu']:+.3f} G {base['G']:.3f} tau {base['tau_slow_s']:.1f}s "
      f"| data loss {base['data']:.5f} | FC r {base['r_FC']:.3f}   (Cell 15: a {REF[SENS_GROUP]['a']:.3f} G {REF[SENS_GROUP]['G']:.3f})")
SENS = []
for kind, f, seed in SENS_PERTURB:
    S = perturb_sc(kind, f, seed)
    r = fit_group_sc(S, SENS_GROUP)
    row = dict(kind=kind, size=f, seed=seed, sc_changed=float(np.abs(S - SC).sum() / SC.sum()), W_changed=r['dW'],
               edges_kept=float((S[iu_] > 0).sum() / E_.sum()),
               d_a=r['a'] - base['a'], d_mu=r['mu'] - base['mu'], d_G=r['G'] - base['G'], d_tau=r['tau_slow_s'] - base['tau_slow_s'],
               loss_ratio=r['data'] / base['data'], r_FC=r['r_FC'])
    SENS.append(row)
    print(f"{kind:10s} {f:4.2f} s{seed} | SC changed {row['sc_changed']:5.0%} W changed {row['W_changed']:5.0%} edges {row['edges_kept']:4.0%} "
          f"| d_a {row['d_a']:+.3f} d_G {row['d_G']:+.3f} d_tau {row['d_tau']:+.2f}s | loss x{row['loss_ratio']:.3f} FC r {row['r_FC']:.3f} "
          f"| {time.time() - t0:.0f}s")
SENS = pd.DataFrame(SENS)
SENS.to_csv(os.path.join(OUT_DIR, 'sc_sensitivity.csv'), index=False)

print(f"\n=== SC sensitivity ({SENS_GROUP} refitted, EC frozen, k {K_S} Hz) ===")
print(f"observed MCI - CN:   d_a {OBS['a']:+.3f}  d_G {OBS['G']:+.3f}  d_tau {OBS['tau_slow_s']:+.2f}s")
print(f"noise floor (chk E): |a| {FLOOR['a']:.3f}  |G| {FLOOR['G']:.3f}  |tau| {FLOOR['tau_slow_s']:.2f}s")
pd.set_option('display.width', 200)
print(SENS.round(3).to_string(index=False))
big = SENS[(SENS.d_a.abs() > abs(OBS['a'])) | (SENS.d_G.abs() > abs(OBS['G'])) | (SENS.d_tau.abs() > abs(OBS['tau_slow_s']))]
print('\nperturbations that move MCI by more than the observed MCI - CN difference in a, G or tau: '
      + (', '.join(f"{r.kind} {r.size}" for r in big.itertuples()) if len(big) else 'none'))
