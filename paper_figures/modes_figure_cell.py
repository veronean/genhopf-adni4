# %% Mode maps (Fig. 1a) — axial + sagittal slices, journal style
# One row per mode: 5 axial slices (left) and 3 sagittal slices (right), one shared colour scale.
# Row labels: dominant Yeo-7 networks of each mode's positive community (Supplementary Table S7); edit LABELS freely.
import numpy as np, nibabel as nib, matplotlib as mpl, matplotlib.pyplot as plt, warnings
from nilearn import plotting, datasets, image
warnings.filterwarnings("ignore", message="Non-finite values detected.*")

MODES_PATH = '/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA/updated_KM2_final/sweep_K8_modes.nii.gz'
OUT_PNG    = '/home/veronese/Project/colab/paper_figures/modes_LEiDA.png'
WIDTH, SIZES = 5.2, (9, 8, 7)          # 5.2 in = text width of the draft; 7.2 for a 183-mm journal page
Z_CUTS = [-20, 0, 20, 40, 60]          # axial (mm)
X_CUTS = [-40, 0, 40]                  # sagittal (mm)
LABELS = ['global', 'default mode', 'visual,\nlimbic', 'somatomotor,\nattention', 'control',
          'visual', 'default,\nsomatomotor', 'somatomotor,\ndors. attention']   # '\n' = line break
mpl.rcParams.update({'font.size': SIZES[0], 'axes.labelsize': SIZES[0], 'xtick.labelsize': SIZES[2],
                     'ytick.labelsize': SIZES[2], 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})

img = nib.load(MODES_PATH); M = img.get_fdata(); K = M.shape[3]
ref = image.index_img(img, 0)
mask = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), ref, interpolation='nearest').get_fdata() > 0
vlim = float(np.percentile(np.abs(M[mask]), 99.5))
bg = datasets.load_mni152_template(resolution=2)

# panel widths follow the slice shapes (axial 182 x 218 mm, sagittal 218 x 182 mm) so that both views have the same height
wz, wx = len(Z_CUTS) * 182 / 218, len(X_CUTS) * 218 / 182
left, right, top, bottom = 0.19, 0.995, 0.955, 0.075
row_h = (WIDTH * (right - left)) / (wz + wx) * 1.0 + 0.04                # inches per row
fig = plt.figure(figsize=(WIDTH, row_h * K / (top - bottom)))
gs = fig.add_gridspec(K, 2, width_ratios=[wz, wx], left=left, right=right, top=top, bottom=bottom, hspace=0.06, wspace=0.03)
for k in range(K):
    d = M[..., k].copy(); d[~mask] = np.nan
    mk = nib.Nifti1Image(d, img.affine)
    for j, (mode_, cuts) in enumerate((('z', Z_CUTS), ('x', X_CUTS))):
        ax = fig.add_subplot(gs[k, j])
        disp = plotting.plot_stat_map(mk, bg_img=bg, axes=ax, display_mode=mode_, cut_coords=cuts, colorbar=False,
                                      cmap='RdBu_r', symmetric_cbar=True, vmax=vlim, threshold=0, black_bg=False,
                                      annotate=False, draw_cross=False)
        if k == 0:                                                   # slice coordinates once, above the first row
            for c, a_ in disp.axes.items():
                p = a_.ax.get_position()
                fig.text(p.x0 + p.width / 2, p.y1 + 0.004, f'{mode_} = {int(round(c))}', ha='center', va='bottom', fontsize=SIZES[2])
    pos = fig.axes[-2].get_position()
    fig.text(0.005, pos.y0 + pos.height / 2, f'Mode {k + 1}', ha='left', va='bottom', fontsize=SIZES[1], fontweight='bold')
    fig.text(0.005, pos.y0 + pos.height / 2, LABELS[k], ha='left', va='top', fontsize=SIZES[2], color='0.3')
cax = fig.add_axes([0.40, 0.03, 0.30, 0.012])
sm = mpl.cm.ScalarMappable(cmap='RdBu_r', norm=mpl.colors.Normalize(-vlim, vlim))
cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_ticks([-vlim, 0, vlim]); cb.set_ticklabels([f'{-vlim:.2g}', '0', f'{vlim:.2g}'])
cb.set_label('mode weight (a.u.)', fontsize=SIZES[1]); cb.outline.set_linewidth(0.5)
plt.savefig(OUT_PNG); plt.show()
print('saved', OUT_PNG)
