# %% Cell P2 — redraw the four figures (run after Cell P, in the same kernel: uses D, TC, ancova, ...)
# Changes: mode1 and diag_sev taller; mode1 shows only the ANCOVA p (g is in the text);
# trans_mat colour bars shorter than the matrices.
# Methods: mode1.png — 1. Participant-level Mode 1 FO and dwell time (FINAL3 labels, 76 runs averaged within
# participant), ComBat-harmonised for manufacturer; 2. points = participants, bar = group mean;
# 3. p = ANCOVA (age, sex, mean FD).
fig, axs = plt.subplots(1, 2, figsize=(0.38 * WIDTH * 1.05, 2.7))
for ax, (y, lab) in zip(axs, (('fo_mode1', 'Mode 1 FO'), ('dwell_mode1', 'Mode 1 dwell time (s)'))):
    for i, g in enumerate(('CN', 'MCI')):
        v = D.loc[D.group == g, y].to_numpy()
        ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=7, color=GC[g], alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color='k', lw=1.4)
    ax.set_title(f"p = {ancova(D, y)[2]:.2f}", fontsize=SIZES[2], loc='center')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CN', 'MCI']); ax.set_xlim(-0.5, 1.5); ax.set_ylabel(lab)
save(fig, 'mode1.png')

# Methods: diag_sev.png — 1. Left: ANCOVA (age, sex, mean FD) of each z-scored mode metric, CN - MCI coefficient
# with 95% CI; 2. Right: partial Spearman rho with the impairment composite, adjusted for age, sex, mean FD and
# diagnostic group; 3. filled markers: uncorrected p < 0.05.
diff = []
for m in METRICS:
    Dz = D.copy(); Dz[m] = z(Dz[m]); coef, ci, p, _ = ancova(Dz, m)
    diff.append((-coef, -ci[1], -ci[0], p))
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

# Methods: trans_mat.png — 1. Participant-level transition matrices, ComBat-harmonised; 2. left: MCI - CN difference
# of group means; 3. right: -log10 uncorrected Mann-Whitney p, dots p < 0.05; none survives FDR (64 entries).
fig, axs = plt.subplots(1, 2, figsize=(0.85 * WIDTH, 2.0), gridspec_kw=dict(wspace=0.15))
vm = np.abs(dT).max()
im0 = axs[0].imshow(dT, cmap='RdBu_r', vmin=-vm, vmax=vm)
im1 = axs[1].imshow(-np.log10(pT), cmap='Greys', vmin=0, vmax=max(2, -np.log10(pT.min())))
yi, xi = np.where(pT < 0.05); axs[1].scatter(xi, yi, s=6, color='#D55E00')
for ax, im, lab in ((axs[0], im0, 'MCI $-$ CN'), (axs[1], im1, r'$-\log_{10} p$')):
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(range(1, K + 1)); ax.set_yticklabels(range(1, K + 1))
    ax.set_xlabel('to mode'); ax.set_ylabel('from mode')
    for s_ in ax.spines.values(): s_.set_visible(False)
    cax = ax.inset_axes([1.06, 0.2, 0.05, 0.6])               # colour bar 60 % of the matrix height
    fig.colorbar(im, cax=cax, label=lab)
save(fig, 'trans_mat.png')
print("Transitions, five smallest p: " + '; '.join(
    f"M{o // K + 1}->M{o % K + 1} p {pT.ravel()[o]:.3f} ({'MCI<CN' if dT.ravel()[o] < 0 else 'MCI>CN'})"
    for o in np.argsort(pT.ravel())[:5]))
