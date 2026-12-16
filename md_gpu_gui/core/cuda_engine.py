"""CUDA-accelerated scientific MD compute kernels with FP64 accumulators and CPU parity fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from MDAnalysis.lib.mdamath import triclinic_vectors

try:
    import cupy as cp
    _CUPY_IMPORT_ERROR: Optional[str] = None
except Exception as exc:
    cp = None  # type: ignore
    _CUPY_IMPORT_ERROR = str(exc)


@dataclass(frozen=True)
class CudaDeviceInfo:
    available: bool
    device_name: str
    compute_capability: str
    multiprocessors: int
    total_vram_mb: int
    free_vram_mb: int
    error: Optional[str] = None


def get_cuda_info() -> CudaDeviceInfo:
    """Query CUDA GPU availability and memory stats via CuPy."""
    if cp is None:
        return CudaDeviceInfo(
            available=False,
            device_name="CPU Fallback",
            compute_capability="N/A",
            multiprocessors=0,
            total_vram_mb=0,
            free_vram_mb=0,
            error=_CUPY_IMPORT_ERROR or "CuPy not installed",
        )
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return CudaDeviceInfo(
            available=True,
            device_name=props["name"].decode("utf-8", errors="replace"),
            compute_capability=f"{props['major']}.{props['minor']}",
            multiprocessors=int(props["multiProcessorCount"]),
            total_vram_mb=int(total_b // (1024 * 1024)),
            free_vram_mb=int(free_b // (1024 * 1024)),
        )
    except Exception as exc:
        return CudaDeviceInfo(
            available=False,
            device_name="CPU Fallback",
            compute_capability="N/A",
            multiprocessors=0,
            total_vram_mb=0,
            free_vram_mb=0,
            error=str(exc),
        )


def resolve_use_cuda(backend_mode: str) -> bool:
    """Resolve 'auto', 'cuda', or 'cpu' (including UI labels) into a boolean and bind CUDA device."""
    mode = backend_mode.lower().strip()
    info = get_cuda_info()
    if mode.startswith("cpu"):
        return False
    if "force cuda" in mode or mode == "cuda":
        if not info.available:
            raise RuntimeError(f"CUDA requested but unavailable: {info.error}")
        cp.cuda.Device(0).use()
        return True
    if info.available and cp is not None:
        cp.cuda.Device(0).use()
        return True
    return False


def free_cuda_memory() -> None:
    """Release cached CuPy device and pinned memory blocks back to CUDA."""
    if cp is None:
        return
    try:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def execute_with_cpu_fallback(fn, backend_mode: str, *args, **kwargs):
    """
    Execute a compute function with automatic CUDA -> CPU fallback when backend_mode
    is Auto and CUDA encounters an OutOfMemoryError or runtime failure.
    """
    mode = backend_mode.lower().strip()
    is_auto = mode.startswith("auto")
    try:
        res = fn(*args, backend_mode=backend_mode, **kwargs)
        free_cuda_memory()
        return res
    except Exception as exc:
        free_cuda_memory()
        if not is_auto or mode.startswith("cpu"):
            raise
        res = fn(*args, backend_mode="cpu", **kwargs)
        if isinstance(res, dict) and "backend" in res:
            res["backend"] = f"{res['backend']} [Auto-fallback: {type(exc).__name__}]"
        return res


def _has_enough_vram(required_bytes: int, safety_fraction: float = 0.60) -> bool:
    """Return True if free GPU VRAM comfortably exceeds required_bytes."""
    info = get_cuda_info()
    if not info.available:
        return False
    free_bytes = info.free_vram_mb * 1024 * 1024
    return required_bytes <= int(free_bytes * safety_fraction)


# CUDA RawKernel for exact PBC minimum-image distances in FP64
_PBC_PAIR_DIST_KERNEL_SRC = r"""
extern "C" __global__
void pbc_pair_dist_fp64(
    const float* __restrict__ coords_a,  // (B, Na, 3)
    const float* __restrict__ coords_b,  // (B, Nb, 3)
    const double* __restrict__ box_mat,  // (B, 3, 3) row vectors a, b, c
    const double* __restrict__ inv_box,  // (B, 3, 3) inverse of box_mat
    const int pbc_mode,                  // 0=none, 1=ortho, 2=triclinic
    const int B,
    const int Na,
    const int Nb,
    double* __restrict__ out_dist        // (B, Na, Nb)
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * Na * Nb;
    if (idx >= total) return;

    int j = idx % Nb;
    long long tmp = idx / Nb;
    int i = tmp % Na;
    int b = tmp / Na;

    long long pa = ((long long)b * Na + i) * 3;
    long long pb = ((long long)b * Nb + j) * 3;

    double dx = (double)coords_a[pa + 0] - (double)coords_b[pb + 0];
    double dy = (double)coords_a[pa + 1] - (double)coords_b[pb + 1];
    double dz = (double)coords_a[pa + 2] - (double)coords_b[pb + 2];

    if (pbc_mode == 1) {
        const double* H = box_mat + b * 9;
        double lx = H[0];
        double ly = H[4];
        double lz = H[8];
        if (lx > 0.0) dx -= lx * rint(dx / lx);
        if (ly > 0.0) dy -= ly * rint(dy / ly);
        if (lz > 0.0) dz -= lz * rint(dz / lz);
        out_dist[idx] = sqrt(dx * dx + dy * dy + dz * dz);
        return;
    }

    if (pbc_mode == 2) {
        const double* H = box_mat + b * 9;
        const double* Hinv = inv_box + b * 9;
        // Row-vector fractional coordinates: s = dr * H^-1
        double sx = dx * Hinv[0] + dy * Hinv[3] + dz * Hinv[6];
        double sy = dx * Hinv[1] + dy * Hinv[4] + dz * Hinv[7];
        double sz = dx * Hinv[2] + dy * Hinv[5] + dz * Hinv[8];

        sx -= rint(sx);
        sy -= rint(sy);
        sz -= rint(sz);

        double wx = sx * H[0] + sy * H[3] + sz * H[6];
        double wy = sx * H[1] + sy * H[4] + sz * H[7];
        double wz = sx * H[2] + sy * H[5] + sz * H[8];

        double best_d2 = wx * wx + wy * wy + wz * wz;

        // Exact 27-image lattice check for skewed triclinic / dodecahedron boxes
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = -1; iz <= 1; ++iz) {
                    if (ix == 0 && iy == 0 && iz == 0) continue;
                    double tx = wx + ix * H[0] + iy * H[3] + iz * H[6];
                    double ty = wy + ix * H[1] + iy * H[4] + iz * H[7];
                    double tz = wz + ix * H[2] + iy * H[5] + iz * H[8];
                    double d2 = tx * tx + ty * ty + tz * tz;
                    if (d2 < best_d2) best_d2 = d2;
                }
            }
        }
        out_dist[idx] = sqrt(best_d2);
        return;
    }

    out_dist[idx] = sqrt(dx * dx + dy * dy + dz * dz);
}
"""

_PBC_KERNEL = None


def _get_pbc_kernel():
    global _PBC_KERNEL
    if _PBC_KERNEL is None and cp is not None:
        _PBC_KERNEL = cp.RawKernel(_PBC_PAIR_DIST_KERNEL_SRC, "pbc_pair_dist_fp64")
    return _PBC_KERNEL


def _build_box_matrices(dimensions: Optional[np.ndarray], pbc_type: str) -> Tuple[int, np.ndarray, np.ndarray]:
    """Convert MDAnalysis (B, 6) dimensions into (pbc_mode, H_mat, H_inv)."""
    if dimensions is None or pbc_type == "none":
        return 0, np.zeros((1, 3, 3), dtype=np.float64), np.zeros((1, 3, 3), dtype=np.float64)

    bsz = len(dimensions)
    H = np.zeros((bsz, 3, 3), dtype=np.float64)
    H_inv = np.zeros((bsz, 3, 3), dtype=np.float64)
    if pbc_type == "orthorhombic":
        for k in range(bsz):
            H[k, 0, 0] = dimensions[k, 0]
            H[k, 1, 1] = dimensions[k, 1]
            H[k, 2, 2] = dimensions[k, 2]
        return 1, H, H_inv

    for k in range(bsz):
        mat = np.asarray(triclinic_vectors(dimensions[k]), dtype=np.float64)
        H[k] = mat
        H_inv[k] = np.linalg.inv(mat)
    return 2, H, H_inv


def pairwise_pbc_distances_batch(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    dimensions: Optional[np.ndarray],
    pbc_type: str,
    use_cuda: bool = True,
) -> np.ndarray:
    """
    Compute exact pairwise distances (B, Na, Nb) in FP64 with orthorhombic/triclinic MIC.
    """
    bsz, n_a, _ = coords_a.shape
    n_b = coords_b.shape[1]
    pbc_mode, H, H_inv = _build_box_matrices(dimensions, pbc_type)

    if use_cuda and cp is not None:
        kernel = _get_pbc_kernel()
        d_a = cp.asarray(np.ascontiguousarray(coords_a, dtype=np.float32))
        d_b = cp.asarray(np.ascontiguousarray(coords_b, dtype=np.float32))
        d_H = cp.asarray(np.ascontiguousarray(H, dtype=np.float64))
        d_Hinv = cp.asarray(np.ascontiguousarray(H_inv, dtype=np.float64))
        d_out = cp.empty((bsz, n_a, n_b), dtype=cp.float64)
        total = bsz * n_a * n_b
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel(
            (blocks,),
            (threads,),
            (d_a, d_b, d_H, d_Hinv, np.int32(pbc_mode), np.int32(bsz), np.int32(n_a), np.int32(n_b), d_out),
        )
        return cp.asnumpy(d_out)

    # Pure CPU FP64 exact fallback
    diff = coords_a[:, :, None, :].astype(np.float64) - coords_b[:, None, :, :].astype(np.float64)
    if pbc_mode == 1:
        box = H[:, np.newaxis, np.newaxis, [0, 1, 2], [0, 1, 2]]
        diff -= box * np.rint(diff / box)
        return np.linalg.norm(diff, axis=-1)
    if pbc_mode == 2:
        out = np.empty((bsz, n_a, n_b), dtype=np.float64)
        shifts = np.array([(ix, iy, iz) for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)], dtype=np.float64)
        for k in range(bsz):
            s = diff[k] @ H_inv[k]
            s -= np.rint(s)
            wrapped = s @ H[k]
            shift_vecs = shifts @ H[k]  # (27, 3)
            all_vecs = wrapped[:, :, None, :] + shift_vecs[None, None, :, :]
            d2 = np.sum(all_vecs * all_vecs, axis=-1)
            out[k] = np.sqrt(np.min(d2, axis=-1))
        return out
    return np.linalg.norm(diff, axis=-1)


def _kabsch_align_batch_xp(
    xp,
    fit_coords: "np.ndarray",
    fit_ref: "np.ndarray",
    fit_weights: "np.ndarray",
    target_coords: "np.ndarray",
):
    """
    Batched FP64 Kabsch alignment in NumPy or CuPy.
    Aligns `fit_coords` (B, N_fit, 3) onto `fit_ref` (N_fit, 3) and applies the rigid transform
    to `target_coords` (B, N_target, 3).
    """
    w = fit_weights / xp.sum(fit_weights)
    w_col = w[None, :, None]  # (1, N_fit, 1)

    P = fit_coords.astype(xp.float64)
    Q = fit_ref.astype(xp.float64)
    T = target_coords.astype(xp.float64)

    mu_P = xp.sum(P * w_col, axis=1, keepdims=True)  # (B, 1, 3)
    mu_Q = xp.sum(Q * w[:, None], axis=0, keepdims=True)[None, :, :]  # (1, 1, 3)

    P_c = P - mu_P
    Q_c = Q[None, :, :] - mu_Q  # (1, N_fit, 3)

    # Weighted cross-covariance H_b = P_c^T * W * Q_c -> shape (B, 3, 3)
    Pw = P_c * w_col
    H = xp.einsum("bni,bnj->bij", Pw, Q_c)

    U, _, Vt = xp.linalg.svd(H)
    R = xp.matmul(xp.swapaxes(Vt, -1, -2), xp.swapaxes(U, -1, -2))

    dets = xp.linalg.det(R)
    neg_mask = dets < 0.0
    if bool(xp.any(neg_mask)):
        Vt_corr = Vt.copy()
        Vt_corr[neg_mask, -1, :] *= -1.0
        R = xp.matmul(xp.swapaxes(Vt_corr, -1, -2), xp.swapaxes(U, -1, -2))

    # Apply P' = (T - mu_P) @ R^T + mu_Q
    T_aligned = xp.matmul(T - mu_P, xp.swapaxes(R, -1, -2)) + mu_Q
    return T_aligned


def compute_rmsd_trajectory(
    session,
    fit_indices: Sequence[int],
    calc_indices: Sequence[int],
    ref_frame: int = 0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    mass_weighted: bool = False,
    superpose: bool = True,
    backend_mode: str = "auto",
    chunk_size: int = 500,
) -> Dict[str, object]:
    """
    Compute RMSD time series (supports receptor-fitted ligand RMSD when fit_indices != calc_indices,
    as well as internal/self RMSD when fit_indices == calc_indices, or no-fit RMSD when superpose=False).
    """
    fit_idx = np.asarray(fit_indices, dtype=np.int32)
    calc_idx = np.asarray(calc_indices, dtype=np.int32)
    if len(fit_idx) < 3 and superpose:
        raise ValueError("Superposition requires at least 3 alignment atoms.")
    if len(calc_idx) == 0:
        raise ValueError("RMSD calculation selection has 0 atoms.")
    if ref_frame < 0 or ref_frame >= session.n_frames:
        raise ValueError(f"Reference frame {ref_frame} out of range [0, {session.n_frames - 1}].")

    use_cuda = resolve_use_cuda(backend_mode)
    xp = cp if use_cuda else np

    # Extract reference frame coordinates
    session.universe.trajectory[int(ref_frame)]
    session._unwrap_frame_if_needed(assemble_complex=True)
    ref_pos_all = session.universe.atoms.positions.copy()
    ref_fit_np = ref_pos_all[fit_idx].astype(np.float64)
    ref_calc_np = ref_pos_all[calc_idx].astype(np.float64)

    fit_w_np = session.atom_masses[fit_idx] if mass_weighted else np.ones(len(fit_idx), dtype=np.float64)
    calc_w_np = session.atom_masses[calc_idx] if mass_weighted else np.ones(len(calc_idx), dtype=np.float64)
    calc_w_norm_np = calc_w_np / np.sum(calc_w_np)

    # Combined unique atom indices for single-pass trajectory streaming
    union_idx, inv_map = np.unique(np.concatenate([fit_idx, calc_idx]), return_inverse=True)
    fit_local = inv_map[: len(fit_idx)]
    calc_local = inv_map[len(fit_idx) :]

    ref_fit = xp.asarray(ref_fit_np)
    ref_calc = xp.asarray(ref_calc_np)
    fit_w = xp.asarray(fit_w_np)
    calc_w_norm = xp.asarray(calc_w_norm_np)

    times_list: List[np.ndarray] = []
    rmsd_list: List[np.ndarray] = []

    for _, batch_times, batch_coords, _ in session.iter_coord_chunks(
        atom_indices=union_idx, start=start, stop=stop, stride=stride, chunk_size=chunk_size
    ):
        d_coords = xp.asarray(batch_coords)
        fit_c = d_coords[:, fit_local, :]
        calc_c = d_coords[:, calc_local, :]

        if superpose:
            aligned_calc = _kabsch_align_batch_xp(xp, fit_c, ref_fit, fit_w, calc_c)
        else:
            aligned_calc = calc_c.astype(xp.float64)

        diff = aligned_calc - ref_calc[None, :, :]
        sq_dist = xp.sum(diff * diff, axis=-1)  # (B, N_calc)
        rmsd_batch = xp.sqrt(xp.sum(sq_dist * calc_w_norm[None, :], axis=-1))

        times_list.append(batch_times)
        rmsd_list.append(cp.asnumpy(rmsd_batch) if use_cuda else rmsd_batch)

    times = np.concatenate(times_list) if times_list else np.array([], dtype=np.float64)
    rmsd = np.concatenate(rmsd_list) if rmsd_list else np.array([], dtype=np.float64)

    return {
        "times_ps": times,
        "rmsd_A": rmsd,
        "mean_A": float(np.mean(rmsd)) if len(rmsd) else 0.0,
        "std_A": float(np.std(rmsd, ddof=1)) if len(rmsd) > 1 else 0.0,
        "min_A": float(np.min(rmsd)) if len(rmsd) else 0.0,
        "max_A": float(np.max(rmsd)) if len(rmsd) else 0.0,
        "backend": "CUDA (CuPy FP64)" if use_cuda else "CPU (NumPy FP64)",
    }


def compute_rmsf_per_residue(
    session,
    fit_indices: Sequence[int],
    calc_indices: Sequence[int],
    ref_mode: str = "mean",  # "mean" or "frame0"
    ref_frame: int = 0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    mass_weighted: bool = False,
    backend_mode: str = "auto",
    chunk_size: int = 500,
) -> Dict[str, object]:
    """
    Compute atom-level and per-residue RMSF in FP64 on GPU or CPU.
    When ref_mode == 'mean', runs Pass 1 to obtain the aligned average structure and Pass 2
    against that average structure.
    """
    fit_idx = np.asarray(fit_indices, dtype=np.int32)
    calc_idx = np.asarray(calc_indices, dtype=np.int32)
    if len(fit_idx) < 3:
        raise ValueError("Alignment requires at least 3 atoms.")
    if len(calc_idx) == 0:
        raise ValueError("Calculation selection has 0 atoms.")
    if ref_frame < 0 or ref_frame >= session.n_frames:
        raise ValueError(f"Reference frame {ref_frame} out of range [0, {session.n_frames - 1}].")

    use_cuda = resolve_use_cuda(backend_mode)
    xp = cp if use_cuda else np

    union_idx, inv_map = np.unique(np.concatenate([fit_idx, calc_idx]), return_inverse=True)
    fit_local = inv_map[: len(fit_idx)]
    calc_local = inv_map[len(fit_idx) :]

    session.universe.trajectory[int(ref_frame)]
    session._unwrap_frame_if_needed(assemble_complex=True)
    ref_pos_all = session.universe.atoms.positions.copy()
    ref_fit_np = ref_pos_all[fit_idx].astype(np.float64)
    fit_w_np = session.atom_masses[fit_idx] if mass_weighted else np.ones(len(fit_idx), dtype=np.float64)

    ref_fit = xp.asarray(ref_fit_np)
    fit_w = xp.asarray(fit_w_np)

    def _accumulate_aligned(cur_ref_fit, collect_fit_mean: bool = False) -> Tuple[np.ndarray, np.ndarray, Optional[object], int]:
        origin = xp.mean(cur_ref_fit, axis=0, keepdims=True)  # (1, 3) reduces cancellation
        sum_xyz = xp.zeros((len(calc_idx), 3), dtype=xp.float64)
        sum_sq = xp.zeros((len(calc_idx),), dtype=xp.float64)
        mean_fit_sum = xp.zeros((len(fit_idx), 3), dtype=xp.float64) if collect_fit_mean else None
        n_total = 0
        for _, _, batch_coords, _ in session.iter_coord_chunks(
            atom_indices=union_idx, start=start, stop=stop, stride=stride, chunk_size=chunk_size
        ):
            d_coords = xp.asarray(batch_coords)
            fit_c = d_coords[:, fit_local, :]
            calc_c = d_coords[:, calc_local, :]
            if collect_fit_mean and mean_fit_sum is not None:
                aligned_fit = _kabsch_align_batch_xp(xp, fit_c, cur_ref_fit, fit_w, fit_c)
                mean_fit_sum += xp.sum(aligned_fit, axis=0)
                if np.array_equal(calc_idx, fit_idx):
                    aligned_calc = aligned_fit
                else:
                    aligned_calc = _kabsch_align_batch_xp(xp, fit_c, cur_ref_fit, fit_w, calc_c)
            else:
                aligned_calc = _kabsch_align_batch_xp(xp, fit_c, cur_ref_fit, fit_w, calc_c)
            shifted = aligned_calc - origin[None, :, :]
            sum_xyz += xp.sum(shifted, axis=0)
            sum_sq += xp.sum(shifted * shifted, axis=(0, 2))
            n_total += len(batch_coords)
        mean_fit_out = (mean_fit_sum / float(n_total)) if (collect_fit_mean and mean_fit_sum is not None and n_total > 0) else None
        if use_cuda:
            return cp.asnumpy(sum_xyz), cp.asnumpy(sum_sq), mean_fit_out, n_total
        return sum_xyz, sum_sq, mean_fit_out, n_total

    sum_xyz, sum_sq, mean_fit, n_total = _accumulate_aligned(ref_fit, collect_fit_mean=(ref_mode == "mean"))
    if n_total == 0:
        raise ValueError("No frames found for RMSF calculation.")

    if ref_mode == "mean" and mean_fit is not None:
        sum_xyz, sum_sq, _, n_total = _accumulate_aligned(mean_fit, collect_fit_mean=False)

    mean_xyz = sum_xyz / float(n_total)
    var = np.maximum(0.0, (sum_sq / float(n_total)) - np.sum(mean_xyz * mean_xyz, axis=-1))
    atom_rmsf = np.sqrt(var)

    # Aggregate per unique resindex
    calc_resindices = session.atom_resindex[calc_idx]
    unique_res = np.unique(calc_resindices)
    res_labels: List[str] = []
    res_ids: List[int] = []
    res_rmsf = np.zeros(len(unique_res), dtype=np.float64)

    for k, r_idx in enumerate(unique_res):
        mask = calc_resindices == r_idx
        if mass_weighted:
            m = session.atom_masses[calc_idx[mask]]
            res_rmsf[k] = float(np.sqrt(np.sum(m * (atom_rmsf[mask] ** 2)) / np.sum(m)))
        else:
            res_rmsf[k] = float(np.mean(atom_rmsf[mask]))
        r_info = session.residues_info[int(r_idx)]
        res_labels.append(r_info.label)
        res_ids.append(r_info.resid)

    atom_labels = [
        f"{session.residues_info[int(session.atom_resindex[int(i)])].label}:{session.atoms_info[int(i)].name}"
        for i in calc_idx
    ]
    return {
        "atom_indices": calc_idx,
        "atom_labels": atom_labels,
        "atom_rmsf_A": atom_rmsf,
        "resindices": unique_res,
        "resids": np.asarray(res_ids, dtype=np.int32),
        "res_labels": res_labels,
        "res_rmsf_A": res_rmsf,
        "backend": "CUDA (CuPy FP64)" if use_cuda else "CPU (NumPy FP64)",
    }


def compute_radius_of_gyration(
    session,
    atom_indices: Sequence[int],
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    mass_weighted: bool = True,
    backend_mode: str = "auto",
    chunk_size: int = 500,
) -> Dict[str, object]:
    """Compute mass-weighted or geometric Radius of Gyration in FP64."""
    sel_idx = np.asarray(atom_indices, dtype=np.int32)
    if len(sel_idx) == 0:
        raise ValueError("Radius of gyration selection has 0 atoms.")

    use_cuda = resolve_use_cuda(backend_mode)
    xp = cp if use_cuda else np
    w_np = session.atom_masses[sel_idx] if mass_weighted else np.ones(len(sel_idx), dtype=np.float64)
    w_norm = xp.asarray(w_np / np.sum(w_np))

    times_list: List[np.ndarray] = []
    rg_list: List[np.ndarray] = []

    for _, batch_times, batch_coords, _ in session.iter_coord_chunks(
        atom_indices=sel_idx, start=start, stop=stop, stride=stride, chunk_size=chunk_size
    ):
        pos = xp.asarray(batch_coords, dtype=xp.float64)
        com = xp.sum(pos * w_norm[None, :, None], axis=1, keepdims=True)
        diff = pos - com
        rg_batch = xp.sqrt(xp.sum(w_norm[None, :] * xp.sum(diff * diff, axis=-1), axis=-1))
        times_list.append(batch_times)
        rg_list.append(cp.asnumpy(rg_batch) if use_cuda else rg_batch)

    times = np.concatenate(times_list) if times_list else np.array([], dtype=np.float64)
    rg = np.concatenate(rg_list) if rg_list else np.array([], dtype=np.float64)
    return {
        "times_ps": times,
        "rg_A": rg,
        "mean_A": float(np.mean(rg)) if len(rg) else 0.0,
        "std_A": float(np.std(rg, ddof=1)) if len(rg) > 1 else 0.0,
        "backend": "CUDA (CuPy FP64)" if use_cuda else "CPU (NumPy FP64)",
    }


def compute_ligand_atom_residue_contacts(
    session,
    ligand_atom_indices: Sequence[int],
    receptor_atom_indices: Sequence[int],
    cutoff_A: float = 4.0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    backend_mode: str = "auto",
    chunk_size: int = 250,
) -> Dict[str, object]:
    """
    Compute exact PBC minimum-image distances and contact frequencies between
    individual ligand atoms and individual receptor residues.
    """
    lig_idx = np.asarray(ligand_atom_indices, dtype=np.int32)
    rec_idx = np.asarray(receptor_atom_indices, dtype=np.int32)
    if len(lig_idx) == 0 or len(rec_idx) == 0:
        raise ValueError("Both ligand atom selection and receptor selection must be non-empty.")

    use_cuda = resolve_use_cuda(backend_mode)
    # Map receptor atoms to unique receptor residue slots 0..R-1
    rec_resindices_per_atom = session.atom_resindex[rec_idx]
    unique_rec_res, inv_res = np.unique(rec_resindices_per_atom, return_inverse=True)
    n_lig = len(lig_idx)
    n_res = len(unique_rec_res)

    # Pre-group local indices per residue for fast reduction
    res_local_groups = [np.where(inv_res == r)[0] for r in range(n_res)]

    # Stream union of indices
    union_idx, inv_union = np.unique(np.concatenate([lig_idx, rec_idx]), return_inverse=True)
    lig_local = inv_union[:n_lig]
    rec_local = inv_union[n_lig:]

    contact_counts_atom_res = np.zeros((n_lig, n_res), dtype=np.int64)
    sum_min_dist_atom_res = np.zeros((n_lig, n_res), dtype=np.float64)
    res_min_dist_timeseries: List[np.ndarray] = []
    times_list: List[np.ndarray] = []
    n_frames_done = 0

    # Cap batch size dynamically so (B * n_lig * n_rec * 8 bytes) stays <= 256 MiB
    n_rec = len(rec_idx)
    safe_chunk = max(1, min(int(chunk_size), int((256 * 1024 * 1024) // max(1, n_lig * n_rec * 8))))

    for _, batch_times, batch_coords, batch_dims in session.iter_coord_chunks(
        atom_indices=union_idx, start=start, stop=stop, stride=stride, chunk_size=safe_chunk
    ):
        bsz = len(batch_times)
        c_lig = batch_coords[:, lig_local, :]
        c_rec = batch_coords[:, rec_local, :]

        dist_mat = pairwise_pbc_distances_batch(
            c_lig, c_rec, batch_dims, session.pbc_type, use_cuda=use_cuda
        )  # (B, n_lig, n_rec)

        # Reduce over atoms of each receptor residue -> (B, n_lig, n_res)
        min_atom_res = np.empty((bsz, n_lig, n_res), dtype=np.float64)
        for r_slot, atom_locs in enumerate(res_local_groups):
            min_atom_res[:, :, r_slot] = np.min(dist_mat[:, :, atom_locs], axis=2)

        contact_counts_atom_res += np.sum(min_atom_res <= cutoff_A, axis=0)
        sum_min_dist_atom_res += np.sum(min_atom_res, axis=0)

        # Overall residue min distance across all selected ligand atoms -> (B, n_res)
        res_min_dist_timeseries.append(np.min(min_atom_res, axis=1))
        times_list.append(batch_times)
        n_frames_done += bsz

    if n_frames_done == 0:
        raise ValueError("No frames available for contact calculation.")

    freq_atom_res = contact_counts_atom_res / float(n_frames_done)
    mean_dist_atom_res = sum_min_dist_atom_res / float(n_frames_done)
    res_min_dist = np.vstack(res_min_dist_timeseries)
    times = np.concatenate(times_list)

    # Overall residue contact frequency (any selected ligand atom within cutoff)
    res_contact_freq = np.mean(res_min_dist <= cutoff_A, axis=0)

    lig_labels = [
        f"{session.atoms_info[int(i)].name} (#{int(i)})" for i in lig_idx
    ]
    res_labels = [session.residues_info[int(r)].label for r in unique_rec_res]

    return {
        "times_ps": times,
        "ligand_atom_indices": lig_idx,
        "ligand_atom_labels": lig_labels,
        "resindices": unique_rec_res,
        "res_labels": res_labels,
        "contact_freq_atom_res": freq_atom_res,
        "mean_dist_atom_res_A": mean_dist_atom_res,
        "res_contact_freq": res_contact_freq,
        "res_min_dist_A": res_min_dist,
        "cutoff_A": cutoff_A,
        "backend": "CUDA (CuPy RawKernel FP64)" if use_cuda else "CPU (NumPy FP64)",
    }


def compute_pair_distance_timeseries(
    session,
    group_a_indices: Sequence[int],
    group_b_indices: Sequence[int],
    mode: str = "min",  # "min" | "com" | "cog"
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    backend_mode: str = "auto",
    chunk_size: int = 500,
) -> Dict[str, object]:
    """
    Compute exact PBC distance time series between Group A (e.g. specific ligand atoms)
    and Group B (e.g. specific residue atoms) using minimum heavy-atom distance, COM, or COG.
    """
    idx_a = np.asarray(group_a_indices, dtype=np.int32)
    idx_b = np.asarray(group_b_indices, dtype=np.int32)
    if len(idx_a) == 0 or len(idx_b) == 0:
        raise ValueError("Both selection groups must contain at least 1 atom.")

    use_cuda = resolve_use_cuda(backend_mode)
    union_idx, inv = np.unique(np.concatenate([idx_a, idx_b]), return_inverse=True)
    loc_a = inv[: len(idx_a)]
    loc_b = inv[len(idx_a) :]

    w_a = session.atom_masses[idx_a] if mode == "com" else np.ones(len(idx_a), dtype=np.float64)
    w_b = session.atom_masses[idx_b] if mode == "com" else np.ones(len(idx_b), dtype=np.float64)
    w_a = (w_a / np.sum(w_a))[None, :, None]
    w_b = (w_b / np.sum(w_b))[None, :, None]

    times_list: List[np.ndarray] = []
    dist_list: List[np.ndarray] = []

    for _, batch_times, batch_coords, batch_dims in session.iter_coord_chunks(
        atom_indices=union_idx, start=start, stop=stop, stride=stride, chunk_size=chunk_size
    ):
        ca = batch_coords[:, loc_a, :]
        cb = batch_coords[:, loc_b, :]

        if mode == "min":
            dmat = pairwise_pbc_distances_batch(ca, cb, batch_dims, session.pbc_type, use_cuda=use_cuda)
            d_batch = np.min(dmat, axis=(1, 2))
        else:
            ca64 = ca.astype(np.float64)
            cb64 = cb.astype(np.float64)
            if session.has_pbc and batch_dims is not None and session.pbc_type == "orthorhombic":
                box = batch_dims[:, None, :3]
                da = ca64 - ca64[:, 0:1, :]
                da -= box * np.rint(da / box)
                ca64 = ca64[:, 0:1, :] + da
                db = cb64 - cb64[:, 0:1, :]
                db -= box * np.rint(db / box)
                cb64 = cb64[:, 0:1, :] + db
            cent_a = np.sum(ca64 * w_a, axis=1, keepdims=True).astype(np.float32)
            cent_b = np.sum(cb64 * w_b, axis=1, keepdims=True).astype(np.float32)
            dmat = pairwise_pbc_distances_batch(cent_a, cent_b, batch_dims, session.pbc_type, use_cuda=use_cuda)
            d_batch = dmat[:, 0, 0]

        times_list.append(batch_times)
        dist_list.append(d_batch)

    times = np.concatenate(times_list) if times_list else np.array([], dtype=np.float64)
    dists = np.concatenate(dist_list) if dist_list else np.array([], dtype=np.float64)

    return {
        "times_ps": times,
        "distance_A": dists,
        "mean_A": float(np.mean(dists)) if len(dists) else 0.0,
        "std_A": float(np.std(dists, ddof=1)) if len(dists) > 1 else 0.0,
        "min_A": float(np.min(dists)) if len(dists) else 0.0,
        "max_A": float(np.max(dists)) if len(dists) else 0.0,
        "mode": mode,
        "backend": "CUDA (CuPy RawKernel FP64)" if use_cuda else "CPU (NumPy FP64)",
    }


def compute_dccm(
    session,
    fit_indices: Sequence[int],
    node_indices: Sequence[int],
    ref_frame: int = 0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    backend_mode: str = "auto",
    chunk_size: int = 500,
) -> Dict[str, object]:
    """
    Compute Dynamic Cross-Correlation Matrix (DCCM) in FP64 on GPU or CPU.
    Typically node_indices = C-alpha atoms (and/or ligand representative atom).
    """
    fit_idx = np.asarray(fit_indices, dtype=np.int32)
    node_idx = np.asarray(node_indices, dtype=np.int32)
    if len(fit_idx) < 3 or len(node_idx) < 2:
        raise ValueError("DCCM requires >=3 alignment atoms and >=2 node atoms.")
    if ref_frame < 0 or ref_frame >= session.n_frames:
        raise ValueError(f"Reference frame {ref_frame} out of range [0, {session.n_frames - 1}].")

    use_cuda = resolve_use_cuda(backend_mode)
    xp = cp if use_cuda else np

    union_idx, inv = np.unique(np.concatenate([fit_idx, node_idx]), return_inverse=True)
    fit_loc = inv[: len(fit_idx)]
    node_loc = inv[len(fit_idx) :]

    session.universe.trajectory[int(ref_frame)]
    session._unwrap_frame_if_needed(assemble_complex=True)
    ref_fit = xp.asarray(session.universe.atoms.positions[fit_idx].astype(np.float64))
    ref_origin = xp.mean(ref_fit, axis=0, keepdims=True)
    fit_w = xp.ones(len(fit_idx), dtype=xp.float64)

    n_nodes = len(node_idx)
    sum_pos = xp.zeros((n_nodes, 3), dtype=xp.float64)
    sum_dot = xp.zeros((n_nodes, n_nodes), dtype=xp.float64)
    n_frames_done = 0

    for _, _, batch_coords, _ in session.iter_coord_chunks(
        atom_indices=union_idx, start=start, stop=stop, stride=stride, chunk_size=chunk_size
    ):
        d_c = xp.asarray(batch_coords)
        aligned = _kabsch_align_batch_xp(xp, d_c[:, fit_loc, :], ref_fit, fit_w, d_c[:, node_loc, :])
        shifted = aligned - ref_origin[None, :, :]
        sum_pos += xp.sum(shifted, axis=0)
        # Contract over xyz: sum_t r_i(t) . r_j(t)
        sum_dot += xp.einsum("bik,bjk->ij", shifted, shifted)
        n_frames_done += len(batch_coords)

    if n_frames_done < 2:
        raise ValueError("DCCM requires at least 2 frames.")

    mean_pos = sum_pos / float(n_frames_done)
    mean_dot = mean_pos @ mean_pos.T
    cov_dot = (sum_dot / float(n_frames_done)) - mean_dot
    diag = xp.sqrt(xp.maximum(xp.diag(cov_dot), 1e-18))
    dccm = cov_dot / xp.outer(diag, diag)
    dccm = xp.clip(dccm, -1.0, 1.0)

    dccm_np = cp.asnumpy(dccm) if use_cuda else dccm
    labels = [
        f"{session.residues_info[int(session.atom_resindex[int(i)])].label}:{session.atoms_info[int(i)].name}"
        for i in node_idx
    ]
    return {
        "dccm": dccm_np,
        "node_indices": node_idx,
        "labels": labels,
        "backend": "CUDA (CuPy FP64)" if use_cuda else "CPU (NumPy FP64)",
    }


def compute_pairwise_rmsd_matrix(
    session,
    atom_indices: Sequence[int],
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    backend_mode: str = "auto",
    frame_tile: int = 256,
) -> Dict[str, object]:
    """
    Compute T x T all-to-all aligned RMSD matrix in GPU tiles (VRAM safe).
    """
    sel_idx = np.asarray(atom_indices, dtype=np.int32)
    if len(sel_idx) < 3:
        raise ValueError("Pairwise RMSD matrix requires at least 3 atoms.")

    use_cuda = resolve_use_cuda(backend_mode)
    xp = cp if use_cuda else np

    times_all: List[np.ndarray] = []
    coords_all: List[np.ndarray] = []
    for _, bt, bc, _ in session.iter_coord_chunks(
        atom_indices=sel_idx, start=start, stop=stop, stride=stride, chunk_size=500
    ):
        times_all.append(bt)
        coords_all.append(bc)

    if not coords_all:
        raise ValueError("No frames loaded for pairwise RMSD matrix.")

    X_np = np.concatenate(coords_all, axis=0).astype(np.float64)  # (T, N, 3)
    times = np.concatenate(times_all, axis=0)
    T, N, _ = X_np.shape
    # Estimate VRAM for X (T, N, 3) + tile SVD (frame_tile^2 * 9 * 8)
    est_bytes = T * N * 3 * 8 + frame_tile * frame_tile * 128
    if use_cuda and backend_mode.lower().strip().startswith("auto") and not _has_enough_vram(est_bytes):
        use_cuda = False
        xp = np

    # Pre-center every frame in FP64
    X = xp.asarray(X_np)
    X = X - xp.mean(X, axis=1, keepdims=True)
    norms = xp.sum(X * X, axis=(1, 2))  # (T,)

    mat = np.zeros((T, T), dtype=np.float64)
    for i0 in range(0, T, frame_tile):
        i1 = min(T, i0 + frame_tile)
        Xi = X[i0:i1]  # (ti, N, 3)
        ni = norms[i0:i1]
        for j0 in range(i0, T, frame_tile):
            j1 = min(T, j0 + frame_tile)
            Xj = X[j0:j1]  # (tj, N, 3)
            nj = norms[j0:j1]

            # Cross-covariance for all (ti, tj) pairs: C[a,b,u,v] = sum_n Xi[a,n,u]*Xj[b,n,v]
            C = xp.einsum("anu,bnv->abuv", Xi, Xj)
            U, S, Vt = xp.linalg.svd(C)
            # Optimal RMSD via Kabsch singular values with chirality correction:
            det_uv = xp.linalg.det(xp.matmul(U, Vt))
            sign = xp.where(det_uv < 0.0, -1.0, 1.0)
            sum_s = S[..., 0] + S[..., 1] + sign * S[..., 2]
            msd = xp.maximum(0.0, (ni[:, None] + nj[None, :] - 2.0 * sum_s) / float(N))
            block = cp.asnumpy(xp.sqrt(msd)) if use_cuda else np.sqrt(msd)
            mat[i0:i1, j0:j1] = block
            if i0 != j0:
                mat[j0:j1, i0:i1] = block.T

    np.fill_diagonal(mat, 0.0)
    return {
        "times_ps": times,
        "rmsd_matrix_A": mat,
        "backend": "CUDA (CuPy Batched SVD FP64)" if use_cuda else "CPU (NumPy Batched SVD FP64)",
    }


def compute_pca_and_fel(
    session,
    fit_indices: Sequence[int],
    calc_indices: Sequence[int],
    n_components: int = 3,
    temperature_K: float = 300.0,
    fel_bins: int = 40,
    ref_frame: int = 0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    backend_mode: str = "auto",
) -> Dict[str, object]:
    """
    Perform Cartesian PCA (covariance eigendecomposition in FP64 on CUDA or CPU)
    after Kabsch alignment, and compute 2D Free Energy Landscape (PC1 vs PC2) in kcal/mol.
    """
    fit_idx = np.asarray(fit_indices, dtype=np.int32)
    calc_idx = np.asarray(calc_indices, dtype=np.int32)
    if len(fit_idx) < 3 or len(calc_idx) < 2:
        raise ValueError("PCA requires >=3 alignment atoms and >=2 analysis atoms.")
    if ref_frame < 0 or ref_frame >= session.n_frames:
        raise ValueError(f"Reference frame {ref_frame} out of range [0, {session.n_frames - 1}].")

    use_cuda = resolve_use_cuda(backend_mode)
    xp = cp if use_cuda else np

    union_idx, inv = np.unique(np.concatenate([fit_idx, calc_idx]), return_inverse=True)
    fit_loc = inv[: len(fit_idx)]
    calc_loc = inv[len(fit_idx) :]

    session.universe.trajectory[int(ref_frame)]
    session._unwrap_frame_if_needed(assemble_complex=True)
    ref_fit = xp.asarray(session.universe.atoms.positions[fit_idx].astype(np.float64))
    fit_w = xp.ones(len(fit_idx), dtype=np.float64)

    aligned_chunks = []
    times_chunks = []
    for _, bt, bc, _ in session.iter_coord_chunks(
        atom_indices=union_idx, start=start, stop=stop, stride=stride, chunk_size=500
    ):
        d_c = xp.asarray(bc)
        aligned = _kabsch_align_batch_xp(xp, d_c[:, fit_loc, :], ref_fit, fit_w, d_c[:, calc_loc, :])
        aligned_chunks.append(aligned.reshape(len(bc), -1))
        times_chunks.append(bt)

    if not aligned_chunks:
        raise ValueError("No frames loaded for PCA.")

    X = xp.concatenate(aligned_chunks, axis=0)  # (T, 3*N) FP64
    times = np.concatenate(times_chunks, axis=0)
    n_frames = X.shape[0]
    if n_frames < 3:
        raise ValueError("PCA requires at least 3 frames.")

    n_dim = X.shape[1]
    est_cov_bytes = (min(n_frames, n_dim) ** 2) * 8 * 4
    if use_cuda and backend_mode.lower().strip().startswith("auto") and not _has_enough_vram(est_cov_bytes):
        X = cp.asnumpy(X)
        use_cuda = False
        xp = np

    X_centered = X - xp.mean(X, axis=0, keepdims=True)
    if n_frames >= n_dim:
        cov = (X_centered.T @ X_centered) / float(n_frames - 1)
        evals, evecs = xp.linalg.eigh(cov)
        order = xp.argsort(evals)[::-1]
        evals = xp.maximum(evals[order], 0.0)
        evecs = evecs[:, order]
        k_keep = min(int(n_components), len(evals))
        proj = X_centered @ evecs[:, :k_keep]
    else:
        # Dual Gram matrix trick (T x T) when 3*N > T — much faster and VRAM-safe!
        gram = (X_centered @ X_centered.T) / float(n_frames - 1)
        evals_g, U_g = xp.linalg.eigh(gram)
        order = xp.argsort(evals_g)[::-1]
        evals = xp.maximum(evals_g[order], 0.0)
        U_g = U_g[:, order]
        k_keep = min(int(n_components), len(evals))
        # Projection onto principal axes: P = U * sqrt((T-1)*evals)
        scales = xp.sqrt(xp.maximum(evals[:k_keep] * float(n_frames - 1), 0.0))
        proj = U_g[:, :k_keep] * scales[None, :]

    total_var = float(xp.sum(evals))
    var_ratio = (cp.asnumpy(evals[:k_keep]) if use_cuda else evals[:k_keep]) / max(total_var, 1e-18)
    proj_np = cp.asnumpy(proj) if use_cuda else proj

    # 2D Free Energy Landscape on PC1 vs PC2: dG = -k_B * T * ln(P / P_max) [kcal/mol]
    kB_kcal = 0.00198720425864083  # kcal / (mol * K)
    pc1 = proj_np[:, 0]
    pc2 = proj_np[:, 1] if proj_np.shape[1] >= 2 else np.zeros_like(pc1)
    hist, xedges, yedges = np.histogram2d(pc1, pc2, bins=int(fel_bins))
    p_max = float(np.max(hist))
    with np.errstate(divide="ignore", invalid="ignore"):
        fel = np.where(hist > 0, -kB_kcal * float(temperature_K) * np.log(hist / p_max), np.nan)
    # Fill empty bins with slightly above max finite energy for clean heatmap visualization
    max_fin = float(np.nanmax(fel)) if np.any(np.isfinite(fel)) else 5.0
    fel_plot = np.where(np.isfinite(fel), fel, max_fin + 0.5)

    return {
        "times_ps": times,
        "projections": proj_np,
        "explained_variance_ratio": var_ratio,
        "fel_kcal_mol": fel_plot,
        "fel_x_edges": xedges,
        "fel_y_edges": yedges,
        "backend": "CUDA (CuPy PCA FP64)" if use_cuda else "CPU (NumPy PCA FP64)",
    }


def cluster_pairwise_rmsd_gromos(
    rmsd_matrix_A: np.ndarray,
    times_ps: np.ndarray,
    cutoff_A: float = 1.5,
    max_clusters: int = 10,
) -> Dict[str, object]:
    """
    GROMOS (Daura et al. 1999) conformational clustering on a pairwise RMSD matrix.
    Returns cluster medoid frames, populations (%), and per-frame cluster assignments.
    """
    mat = np.asarray(rmsd_matrix_A, dtype=np.float64)
    n_frames = mat.shape[0]
    if n_frames == 0:
        raise ValueError("Empty RMSD matrix.")

    adj = mat <= float(cutoff_A)
    unassigned = np.ones(n_frames, dtype=bool)
    cluster_id_per_frame = np.full(n_frames, -1, dtype=np.int32)
    clusters: List[Dict[str, object]] = []

    cid = 0
    while np.any(unassigned) and cid < int(max_clusters):
        # Count unassigned neighbors for each unassigned frame
        avail_adj = adj & unassigned[None, :]
        counts = np.where(unassigned, np.sum(avail_adj, axis=1), -1)
        medoid = int(np.argmax(counts))
        members = np.where(unassigned & adj[medoid])[0]
        if len(members) == 0:
            break
        cluster_id_per_frame[members] = cid
        unassigned[members] = False
        clusters.append({
            "cluster_id": cid + 1,
            "medoid_frame": medoid,
            "medoid_time_ps": float(times_ps[medoid]),
            "size_frames": int(len(members)),
            "population_pct": 100.0 * len(members) / float(n_frames),
        })
        cid += 1

    return {
        "clusters": clusters,
        "frame_cluster_ids": cluster_id_per_frame,
        "cutoff_A": cutoff_A,
    }

