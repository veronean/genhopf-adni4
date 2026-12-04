import os
import numpy as np
import nibabel as nib
from scipy.signal import hilbert, butter, filtfilt, detrend
from glob import glob
import gc
from nilearn.image import smooth_img
from scipy.ndimage import convolve

# ─── Configuration ─────────────────────────────────────────────────────────────
PIPELINE_NAME = "pipeline_cpac-adni-ants-mean-best-for-csf-noSTC"
CPAC_DIRS = {
    'CN':  f"/home/veronese/Project/colab/cpac_outputs_ants_mean_v4/output/{PIPELINE_NAME}/",
    'MCI': f"/home/veronese/Project/colab/MCI_cpac_outputs_ants_mean_v4/output/{PIPELINE_NAME}/",
}
MNI_MASK_PATH = os.environ.get('FSLDIR', '/data/sw/fsl-6.0.6.4') + '/data/standard/MNI152_T1_2mm_brain_mask.nii.gz'
OUTPUT_DIR = "/home/veronese/Project/colab/ADNI4/CUSTOM_LEIDA/"
TR = 1.5
BP_LOW, BP_HIGH = 0.01, 0.10
K_MODES = 8

NEIGHBOR_KERNEL = np.ones((3, 3, 3), dtype=float)
NEIGHBOR_KERNEL[1, 1, 1] = 0.0
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

def bandpass_filter(data, tr, lowcut, highcut):
    """Zero-phase Butterworth bandpass filter."""
    nyq = 0.5 / tr
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(2, [low, high], btype='band')
    return filtfilt(b, a, data, axis=-1)

def spatial_roughness(mode_volume, mask):
    """Local roughness: mean squared voxel-to-neighbor-mean residual, normalized
    by the map's total variance. LOWER = smoother."""
    neighbor_sum = convolve(mode_volume, NEIGHBOR_KERNEL, mode='constant', cval=0.0)
    neighbor_count = convolve(mask.astype(float), NEIGHBOR_KERNEL, mode='constant', cval=0.0)

    valid = mask & (neighbor_count > 0)
    neighbor_mean = np.zeros_like(mode_volume)
    neighbor_mean[valid] = neighbor_sum[valid] / neighbor_count[valid]

    v = mode_volume[valid]
    n = neighbor_mean[valid]
    residual = v - n
    
    # Avoid division by zero if the variance is 0
    var_v = np.var(v)
    if var_v == 0:
        return 0.0
        
    return np.mean(residual**2) / var_v

def get_leading_eigenvectors(phase_data):
    """
    Extracts V1 using the Rank-2 subspace trick to avoid V x V memory limits.
    phase_data shape: (V_voxels, T_timepoints)
    Returns V1 array of shape (V_voxels, T_timepoints - 2)
    """
    V, T = phase_data.shape
    T_valid = T - 2
    V1_all = np.empty((V, T_valid), dtype=np.float32)

    for i, t in enumerate(range(1, T - 1)):
        theta = phase_data[:, t]
        
        u = np.cos(theta)
        v = np.sin(theta)
        
        X = np.column_stack((u, v))
        M = X.T @ X  
        
        evals, evecs = np.linalg.eigh(M)
        w = evecs[:, np.argmax(evals)]
        V1 = X @ w
        
        if np.sum(V1) > 0:
            V1 = -V1
            
        V1_all[:, i] = V1 / np.linalg.norm(V1)
        
    return V1_all

def parse_run_id(fname):
    """Helper to keep terminal logs clean (e.g., XXXSYYYY_init)."""
    base = os.path.basename(fname)
    parts = base.split('_')
    subject = parts[0].replace('sub-', '')
    session = parts[1].replace('ses-', '')
    return f"{subject}_{session}"

# ─── Custom Out-of-Core Spherical K-Means (Matches MATLAB exactly) ───────────

def kmeans_plusplus_cosine(X_memmap, n_clusters, batch_size=2048, rng=None):
    """K-Means++ initialization using Cosine distance to guarantee distinct modes."""
    n_samples, V = X_memmap.shape
    centroids = np.zeros((n_clusters, V), dtype=np.float32)
    if rng is None:
        rng = np.random.default_rng()
    
    print("  -> K-Means++ Initialization (Cosine Distance)...")
    
    # Pick first centroid randomly
    centroids[0] = X_memmap[rng.integers(0, n_samples)]
    centroids[0] /= np.linalg.norm(centroids[0])
    
    min_dist_sq = np.ones(n_samples, dtype=np.float32) * np.inf
    
    for c in range(1, n_clusters):
        newest_centroid = centroids[c-1]
        
        # Calculate distance from all points to the newest centroid
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch = X_memmap[start:end]
            
            # Cosine distance: 1 - cosine_similarity
            dist = 1.0 - (batch @ newest_centroid)
            dist_sq = np.maximum(0, dist)**2
            
            min_dist_sq[start:end] = np.minimum(min_dist_sq[start:end], dist_sq)
            
        probs = min_dist_sq / np.sum(min_dist_sq)
        cumulative_probs = np.cumsum(probs)
        r = rng.random()
        next_idx = np.searchsorted(cumulative_probs, r)
        
        centroids[c] = X_memmap[next_idx]
        centroids[c] /= np.linalg.norm(centroids[c])
        print(f"     Initialized centroid {c+1}/{n_clusters}")
        
    return centroids

def spherical_kmeans_lloyd(X_memmap, n_clusters, max_iters=30, batch_size=2048, rng=None):
    """Full-batch Spherical K-Means (Lloyd's) streamed from disk to save RAM."""
    n_samples, V = X_memmap.shape
    if rng is None:
        rng = np.random.default_rng()
    
    # 1. Initialize using K-Means++
    centroids = kmeans_plusplus_cosine(X_memmap, n_clusters, batch_size, rng=rng)
    
    print("  -> Starting Spherical Lloyd's Algorithm...")
    old_labels = np.zeros(n_samples, dtype=np.int32)
    final_counts = np.zeros(n_clusters, dtype=int)
    
    for epoch in range(max_iters):
        new_centroids = np.zeros((n_clusters, V), dtype=np.float32)
        counts = np.zeros(n_clusters, dtype=int)
        labels_epoch = np.zeros(n_samples, dtype=np.int32)
        dist_to_centroid = np.zeros(n_samples, dtype=np.float32)
        
        # Linear scan over memmap (very fast on SSDs)
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch = X_memmap[start:end]
            
            # Cosine similarity
            sim = batch @ centroids.T
            labels = np.argmax(sim, axis=1)
            labels_epoch[start:end] = labels

            best_sim = sim[np.arange(end - start), labels]
            dist_to_centroid[start:end] = 1.0 - best_sim
            
            # Aggregate
            for k in range(n_clusters):
                mask = (labels == k)
                if np.sum(mask) > 0:
                    new_centroids[k] += np.sum(batch[mask], axis=0)
                    counts[k] += np.sum(mask)
                    
        # Update and re-normalize centroids (Spherical step)
        used_as_reinit = set()
        for k in range(n_clusters):
            if counts[k] > 0:
                centroids[k] = new_centroids[k] / max(np.linalg.norm(new_centroids[k]), 1e-10)
            else:
                # Reinitialize dead centroid
                print(f"     Centroid {k} died. Reassigning farthest point (singleton rule).")
                candidate_order = np.argsort(dist_to_centroid)[::-1]
                for idx in candidate_order:
                    if idx not in used_as_reinit:
                        used_as_reinit.add(idx)
                        break
                centroids[k] = X_memmap[idx] / max(np.linalg.norm(X_memmap[idx]), 1e-10)
                labels_epoch[idx] = k
                
        # Check convergence
        changed = np.sum(labels_epoch != old_labels)
        print(f"     Epoch {epoch+1}/{max_iters} - Changed: {changed}/{n_samples} ({changed/n_samples*100:.2f}%)")
        
        if changed == 0 and epoch > 0:
            print("  -> Converged!")
            final_counts = counts
            break
            
        old_labels = labels_epoch.copy()
        final_counts = counts
        
    return centroids, old_labels, final_counts

def compute_inertia(X_memmap, centroids, labels, batch_size=2048):
    """Total within-cluster cosine distance — lower is better. Streamed to avoid loading
    the full memmap into RAM."""
    n_samples = X_memmap.shape[0]
    total = 0.0
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch = X_memmap[start:end]
        batch_labels = labels[start:end]
        sims = np.einsum('ij,ij->i', batch, centroids[batch_labels])
        total += np.sum(1.0 - sims)
    return total

def spherical_kmeans_replicates(X_memmap, n_clusters, n_replicates=5, max_iters=30,
                                 batch_size=2048, base_seed=42, keep_top=5):
    """Runs spherical k-means n_replicates times, keeps the lowest-inertia solution.
    Mirrors MATLAB's kmeans(...,'Replicates', n_replicates)."""
    results = []

    for rep in range(n_replicates):
        print(f"\n=== Replicate {rep+1}/{n_replicates} ===")
        rng = np.random.default_rng(base_seed + rep)  # distinct seed per replicate
        centroids, labels, counts = spherical_kmeans_lloyd(
            X_memmap, n_clusters, max_iters=max_iters, batch_size=batch_size, rng=rng
        )
        inertia = compute_inertia(X_memmap, centroids, labels, batch_size=batch_size)
        print(f"    Replicate {rep+1} inertia: {inertia:.4f}")

        results.append((inertia, centroids.copy(), labels.copy(), counts.copy()))

    results.sort(key=lambda x: x[0])

    top_results = results[:keep_top]
    print(f"\nTop {keep_top} lowest inertias: {[f'{r[0]:.4f}' for r in top_results]}")
    
    return top_results

# ─────────────────────────────────────────────────────────────────────────────
def main():
    # 1. Load the spatial mask
    mask_img = nib.load(MNI_MASK_PATH)
    mask_data = mask_img.get_fdata() > 0
    V_voxels = mask_data.sum()
    print(f"Mask loaded: {V_voxels} valid voxels.")

    fmri_files_with_group = []
    for group, d in CPAC_DIRS.items():
        search_pattern = os.path.join(d, "sub-*", "ses-*", "func", "*space-MNI152NLin6ASym_desc-preproc_bold.nii.gz")
        found = sorted(glob(search_pattern))
        print(f"  [{group}] Found {len(found)} files in C-PAC output.")
        fmri_files_with_group.extend((f, group) for f in found)
    
    # 2. Pre-calculate total timepoints
    print("\nPre-scanning files to count total timepoints across all subjects...")
    Total_T = 0
    for f, group in fmri_files_with_group:
        Total_T += (nib.load(f).shape[3] - 2)
    
    print(f"Total Timepoints: {Total_T}. Creating Memory-Mapped cache on disk...")
    mmap_path = os.path.join(OUTPUT_DIR, "V1_cache_temp.dat")
    V1_pooled = np.memmap(mmap_path, dtype=np.float32, mode='w+', shape=(Total_T, V_voxels))

    scan_num = np.zeros(Total_T, dtype=np.int32)
    scan_group = []
    scan_run_ids = []

    # 3. Extract Phase and write DIRECTLY to disk
    current_t = 0
    for s, (fmri_path, group) in enumerate(fmri_files_with_group, start=1):
        run_id = parse_run_id(fmri_path)
        print(f"Processing {run_id}...")
        
        img = nib.load(fmri_path)
        img_smoothed = smooth_img(img, fwhm=8)   # try 4, 6, 8mm and compare
        data = img_smoothed.get_fdata()[mask_data]
        #data = img.get_fdata()[mask_data]
        
        # Hilbert transform to get analytic signal
        data_demeaned = data - np.mean(data, axis=-1, keepdims=True)
        data_detrended = detrend(data_demeaned, axis=-1, type='linear')
        analytic_signal = hilbert(data_detrended, axis=-1)
        phase_data = np.angle(analytic_signal)
        
        # Fast LEiDA Eigenvector extraction
        V1 = get_leading_eigenvectors(phase_data) # Shape: (V, T-2)
        
        T_sub = V1.shape[1]
        V1_pooled[current_t : current_t + T_sub, :] = V1.T
        scan_num[current_t:current_t + T_sub] = s
        current_t += T_sub
        scan_group.append(group)
        scan_run_ids.append(run_id)
        
        # Free memory aggressively after each subject
        del img, data, analytic_signal, phase_data, V1 #, data_detrended
        gc.collect()

    V1_pooled.flush()
    print(f"Disk cache complete. Shape: {V1_pooled.shape} (Timepoints, Voxels)")
    permanent_v1_path = os.path.join(OUTPUT_DIR, "V1_cache_8mm.dat")
    os.replace(mmap_path, permanent_v1_path)
    print(f"Eigenvector cache kept at: {permanent_v1_path}")

    np.save(os.path.join(OUTPUT_DIR, "scan_num.npy"), scan_num[:current_t])
    np.save(os.path.join(OUTPUT_DIR, "scan_group.npy"), np.array(scan_group))
    np.save(os.path.join(OUTPUT_DIR, "scan_run_ids.npy"), np.array(scan_run_ids))
    np.save(os.path.join(OUTPUT_DIR, "V1_cache_8mm_shape.npy"), np.array([current_t, V_voxels]))

    # 4. Run Custom Out-of-Core Spherical K-Means
    print(f"\nRunning Exact Spherical K-Means clustering (K={K_MODES})...")
    N_REPLICATES = 1
    TOP_K_CONTENDERS = 5

    top_rep = spherical_kmeans_replicates(
        V1_pooled, 
        n_clusters=K_MODES, 
        n_replicates=N_REPLICATES,
        max_iters=30, 
        batch_size=2048,
        base_seed=42,
        keep_top=TOP_K_CONTENDERS
    )
    
    print(f"\nEvaluating spatial roughness for the top {TOP_K_CONTENDERS} replicates...")
    best_roughness = np.inf
    final_best_result = None

    for rank, (inertia, rep_centroids, rep_labels, rep_occupancy) in enumerate(top_rep):
        mean_roughness = 0.0
        
        # Calculate roughness for all modes in this replicate
        for k in range(K_MODES):
            mode_vol = np.zeros(mask_img.shape, dtype=np.float32)
            mode_vol[mask_data] = rep_centroids[k, :]
            mean_roughness += spatial_roughness(mode_vol, mask_data)
            
        mean_roughness /= K_MODES
        print(f"  Rank {rank+1} (Inertia {inertia:.2f}) -> Mean Roughness: {mean_roughness:.6f}")
        
        if mean_roughness < best_roughness:
            best_roughness = mean_roughness
            final_best_result = (rep_centroids, rep_labels, rep_occupancy)
            print(f"    -> New best roughness selected.")
    
    centroids, labels, occupancy = final_best_result
    print("\nSorting clusters by occupancy...")
    sort_idx = np.argsort(occupancy)[::-1]
    centroids_sorted = centroids[sort_idx]
    inverse_map = np.zeros(K_MODES, dtype=np.int32)
    for new_idx, old_idx in enumerate(sort_idx):
        inverse_map[old_idx] = new_idx
    labels_sorted = inverse_map[labels]
    
    print(f"Cluster occupancies (sorted): {occupancy[sort_idx]}")
    
    # 5. Save Centroids back to 4D NIfTI MNI space
    print("Projecting modes back to MNI volume...")
    out_volume = np.zeros(mask_img.shape + (K_MODES,), dtype=np.float32)
    
    for k in range(K_MODES):
        out_volume[mask_data, k] = centroids_sorted[k, :]
        
    out_img = nib.Nifti1Image(out_volume, mask_img.affine, mask_img.header)
    out_path = os.path.join(OUTPUT_DIR, f"ADNI4_Custom_LEiDA_K{K_MODES}_8mm_N100_2nd.nii.gz")
    nib.save(out_img, out_path)
    np.save(os.path.join(OUTPUT_DIR, f"leida_labels_K{K_MODES}_8mm_N100_2nd.npy"), labels_sorted)
    
    print(f"\n[+] Voxel-wise LEiDA modes saved to: {out_path}")

if __name__ == "__main__":
    main()