"""MDAnalysis-backed scientific analyses (H-bonds with ligand-atom/residue breakdown, RDF)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import warnings

import numpy as np
from MDAnalysis.analysis.contacts import Contacts
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.mdamath import triclinic_vectors


def _index_selection_expr(indices: Sequence[int]) -> str:
    idx = [str(int(i)) for i in indices]
    if not idx:
        return "index -1"
    return "index " + " ".join(idx)


def compute_hbonds_between(
    session,
    group_a_indices: Sequence[int],
    group_b_indices: Sequence[int],
    d_a_cutoff_A: float = 3.5,
    d_h_cutoff_A: float = 1.25,
    angle_cutoff_deg: float = 150.0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute hydrogen bonds strictly between Group A (e.g. selected ligand atoms)
    and Group B (e.g. selected protein residues), returning time series and
    per-pair occupancy breakdown.
    """
    idx_a = np.asarray(group_a_indices, dtype=np.int32)
    idx_b = np.asarray(group_b_indices, dtype=np.int32)
    if len(idx_a) == 0 or len(idx_b) == 0:
        raise ValueError("Both Group A and Group B must be non-empty for H-bond analysis.")

    sel_a = _index_selection_expr(idx_a)
    sel_b = _index_selection_expr(idx_b)
    union_sel = f"({sel_a}) or ({sel_b})"

    # Build element-safe donor/hydrogen/acceptor selections.
    # For topologies with partial charges (.tpr/.psf), we combine MDAnalysis charge guessers
    # with polar heavy-atom fallbacks; for .pdb/.gro without charges, use polar N/O/S/F + H.
    polar_elems = []
    h_indices = []
    for i in np.unique(np.concatenate([idx_a, idx_b])):
        a = session.atoms_info[int(i)]
        el = a.element.upper()
        if el in {"H", "D"}:
            h_indices.append(int(i))
        elif el in {"N", "O", "S", "F"}:
            polar_elems.append(int(i))

    if len(h_indices) == 0:
        raise ValueError("Selected atoms contain no hydrogens; H-bond analysis requires explicit hydrogens.")
    if len(polar_elems) == 0:
        raise ValueError("Selected atoms contain no polar (N/O/S/F) donor/acceptor atoms.")

    h_sel = _index_selection_expr(h_indices)
    polar_sel = _index_selection_expr(polar_elems)

    end = session.n_frames if stop is None else min(int(stop), session.n_frames)
    step = max(1, int(stride))
    beg = max(0, int(start))
    if beg >= end:
        raise ValueError("Selected frame range contains 0 frames.")

    session.universe.trajectory[beg]

    if session._has_charges:
        hba = HydrogenBondAnalysis(
            universe=session.universe,
            between=[[sel_a, sel_b]],
            d_h_cutoff=d_h_cutoff_A,
            d_a_cutoff=d_a_cutoff_A,
            d_h_a_angle_cutoff=angle_cutoff_deg,
            update_selections=False,
        )
        # Combine charge-guessed hydrogens/acceptors with element-based polar/H fallback
        # so ligands with small partial charges are never silently dropped.
        guessed_h = hba.guess_hydrogens(select=union_sel)
        guessed_a = hba.guess_acceptors(select=union_sel)
        hba.hydrogens_sel = f"({guessed_h}) or ({h_sel})" if guessed_h else h_sel
        hba.donors_sel = polar_sel
        hba.acceptors_sel = f"({guessed_a}) or ({polar_sel})" if guessed_a else polar_sel
    else:
        hba = HydrogenBondAnalysis(
            universe=session.universe,
            donors_sel=polar_sel,
            hydrogens_sel=h_sel,
            acceptors_sel=polar_sel,
            between=[[sel_a, sel_b]],
            d_h_cutoff=d_h_cutoff_A,
            d_a_cutoff=d_a_cutoff_A,
            d_h_a_angle_cutoff=angle_cutoff_deg,
            update_selections=False,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hba.run(start=beg, stop=end, step=step)

    frames_run = session.frame_slice_indices(beg, end, step)
    n_run = len(frames_run)
    times_ps = session.get_frame_times_ps(frames_run)

    counts_per_frame = np.asarray(hba.count_by_time(), dtype=np.int32)
    if len(counts_per_frame) != n_run:
        # Build from raw hbonds array if needed
        counts_per_frame = np.zeros(n_run, dtype=np.int32)
        frame_to_pos = {int(f): p for p, f in enumerate(frames_run)}
        for row in hba.results.hbonds:
            p = frame_to_pos.get(int(row[0]))
            if p is not None:
                counts_per_frame[p] += 1

    # Build detailed per-(donor, H, acceptor) occupancy table
    pair_stats: Dict[tuple, Dict[str, object]] = {}
    set_a = set(int(i) for i in idx_a)

    for row in hba.results.hbonds:
        f_idx = int(row[0])
        d_idx = int(row[1])
        h_idx = int(row[2])
        a_idx = int(row[3])
        dist = float(row[4])
        ang = float(row[5])

        key = (d_idx, h_idx, a_idx)
        if key not in pair_stats:
            d_info = session.atoms_info[d_idx]
            h_info = session.atoms_info[h_idx]
            a_info = session.atoms_info[a_idx]
            d_res = session.residues_info[d_info.resindex]
            a_res = session.residues_info[a_info.resindex]
            role = "GroupA(Donor) -> GroupB(Acceptor)" if d_idx in set_a else "GroupB(Donor) -> GroupA(Acceptor)"
            pair_stats[key] = {
                "donor_index": d_idx,
                "hydrogen_index": h_idx,
                "acceptor_index": a_idx,
                "donor_label": f"{d_res.label}:{d_info.name}",
                "hydrogen_label": h_info.name,
                "acceptor_label": f"{a_res.label}:{a_info.name}",
                "direction": role,
                "frames": set(),
                "distances": [],
                "angles": [],
            }
        entry = pair_stats[key]
        entry["frames"].add(f_idx)
        entry["distances"].append(dist)
        entry["angles"].append(ang)

    pairs_table: List[Dict[str, object]] = []
    for entry in pair_stats.values():
        occ = 100.0 * len(entry["frames"]) / max(1, n_run)
        pairs_table.append(
            {
                "donor_label": entry["donor_label"],
                "hydrogen_label": entry["hydrogen_label"],
                "acceptor_label": entry["acceptor_label"],
                "direction": entry["direction"],
                "occupancy_pct": float(occ),
                "n_frames": len(entry["frames"]),
                "mean_dist_A": float(np.mean(entry["distances"])),
                "mean_angle_deg": float(np.mean(entry["angles"])),
            }
        )
    pairs_table.sort(key=lambda r: r["occupancy_pct"], reverse=True)

    return {
        "times_ps": times_ps,
        "counts": counts_per_frame,
        "mean_hbonds": float(np.mean(counts_per_frame)) if n_run else 0.0,
        "pairs": pairs_table,
        "backend": "MDAnalysis (HydrogenBondAnalysis)",
    }


def compute_rdf(
    session,
    group_a_indices: Sequence[int],
    group_b_indices: Sequence[int],
    r_min_A: float = 0.0,
    r_max_A: float = 15.0,
    nbins: int = 100,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """Compute Radial Distribution Function g(r) between Group A and Group B."""
    if not session.has_pbc:
        raise ValueError("RDF normalization requires valid PBC box dimensions.")

    idx_a = np.asarray(group_a_indices, dtype=np.int32)
    idx_b = np.asarray(group_b_indices, dtype=np.int32)
    if len(idx_a) == 0 or len(idx_b) == 0:
        raise ValueError("Both RDF selections must be non-empty.")

    ag_a = session.universe.atoms[idx_a]
    ag_b = session.universe.atoms[idx_b]
    end = session.n_frames if stop is None else min(int(stop), session.n_frames)
    step = max(1, int(stride))
    beg = max(0, int(start))

    excl = (1, 1) if np.array_equal(idx_a, idx_b) else None
    rdf = InterRDF(ag_a, ag_b, nbins=int(nbins), range=(float(r_min_A), float(r_max_A)), exclusion_block=excl)
    rdf.run(start=beg, stop=end, step=step)

    return {
        "bins_A": np.asarray(rdf.results.bins, dtype=np.float64),
        "g_r": np.asarray(rdf.results.rdf, dtype=np.float64),
        "backend": "MDAnalysis (InterRDF)",
    }


def compute_msd_diffusion(
    session,
    atom_indices: Sequence[int],
    msd_type: str = "xyz",  # "xyz" | "xy" | "z"
    fit_start_frac: float = 0.2,
    fit_end_frac: float = 0.8,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute time-unwrapped Mean Squared Displacement (MSD) across PBC boundaries
    and fit the Einstein diffusion coefficient D = slope / (2 * dim) in A^2/ps and cm^2/s.
    """
    idx = np.asarray(atom_indices, dtype=np.int32)
    if len(idx) == 0:
        raise ValueError("Select at least 1 atom for MSD calculation.")

    coords_chunks: List[np.ndarray] = []
    dims_chunks: List[np.ndarray] = []
    times_chunks: List[np.ndarray] = []

    for _, bt, bc, bd in session.iter_coord_chunks(
        atom_indices=idx, start=start, stop=stop, stride=stride, chunk_size=500, assemble_complex=False
    ):
        coords_chunks.append(bc.astype(np.float64))
        times_chunks.append(bt)
        if bd is not None:
            dims_chunks.append(bd)

    if not coords_chunks:
        raise ValueError("No frames available for MSD calculation.")

    pos = np.concatenate(coords_chunks, axis=0)  # (T, N, 3)
    times = np.concatenate(times_chunks, axis=0)
    n_lag = pos.shape[0]
    if n_lag < 2:
        raise ValueError("MSD requires at least 2 frames.")

    # Unwrap consecutive frame displacements across PBC so box crossings do not corrupt MSD
    if session.has_pbc and dims_chunks:
        dims_all = np.concatenate(dims_chunks, axis=0)
        unwrapped = np.empty_like(pos)
        unwrapped[0] = pos[0]
        if session.pbc_type == "orthorhombic":
            for t in range(1, n_lag):
                dr = pos[t] - pos[t - 1]
                box = dims_all[t, :3][None, :]
                dr -= box * np.rint(dr / box)
                unwrapped[t] = unwrapped[t - 1] + dr
        else:
            for t in range(1, n_lag):
                dr = pos[t] - pos[t - 1]
                H = np.asarray(triclinic_vectors(dims_all[t]), dtype=np.float64)
                H_inv = np.linalg.inv(H)
                s = dr @ H_inv
                s -= np.rint(s)
                unwrapped[t] = unwrapped[t - 1] + (s @ H)
        pos = unwrapped

    if msd_type == "xy":
        pos_sel = pos[:, :, :2]
        dim_factor = 4.0
    elif msd_type == "z":
        pos_sel = pos[:, :, 2:3]
        dim_factor = 2.0
    else:
        pos_sel = pos
        dim_factor = 6.0

    # Compute exact time-averaged MSD(tau) via FFT autocorrelation (O(T log T))
    # MSD(m) = (S1(m) - 2 * S2(m)) / (T - m), summed over xyz and averaged over atoms
    T_len = pos_sel.shape[0]
    D_sq = np.sum(pos_sel * pos_sel, axis=2)  # (T, N)
    # Cumulative sums for S1(m) = sum_{t=0}^{T-m-1} (D(t+m) + D(t))
    csum_front = np.cumsum(D_sq, axis=0)
    csum_back = np.cumsum(D_sq[::-1], axis=0)

    # Autocorrelation of positions via FFT along axis 0
    n_fft = 1 << (2 * T_len - 1).bit_length()
    F = np.fft.rfft(pos_sel, n=n_fft, axis=0)
    acf = np.fft.irfft(F * np.conj(F), n=n_fft, axis=0)[:T_len]  # (T, N, dim)
    S2 = np.sum(acf, axis=2)  # (T, N)

    msd_A2 = np.zeros(T_len, dtype=np.float64)
    total_D = csum_front[-1]  # (N,)
    for m in range(1, T_len):
        s1_m = (total_D - csum_front[m - 1]) + (total_D - csum_back[m - 1])
        # Actually sum_{t=0}^{T-1-m} (D[t+m] + D[t]):
        # sum_{t=0}^{T-1-m} D[t] = csum_front[T-1-m]
        # sum_{t=m}^{T-1} D[t] = total_D - csum_front[m-1]
        s1_exact = csum_front[T_len - 1 - m] + (total_D - csum_front[m - 1])
        msd_A2[m] = float(np.mean((s1_exact - 2.0 * S2[m]) / float(T_len - m)))

    lag_times_ps = times - times[0]
    i0 = max(1, int(fit_start_frac * n_lag))
    i1 = max(i0 + 2, int(fit_end_frac * n_lag))
    i1 = min(i1, n_lag)

    if n_lag >= 4 and i1 - i0 >= 2 and (lag_times_ps[i1 - 1] > lag_times_ps[i0]):
        slope, _ = np.polyfit(lag_times_ps[i0:i1], msd_A2[i0:i1], 1)
        d_A2_per_ps = float(max(0.0, slope / dim_factor))
    else:
        d_A2_per_ps = 0.0

    # 1 A^2/ps = 1e-16 cm^2 / 1e-12 s = 1e-4 cm^2/s
    d_cm2_per_s = d_A2_per_ps * 1e-4

    return {
        "lag_times_ps": lag_times_ps,
        "msd_A2": msd_A2,
        "diffusion_A2_ps": d_A2_per_ps,
        "diffusion_cm2_s": d_cm2_per_s,
        "msd_type": msd_type,
        "backend": "PBC-Unwrapped Einstein MSD (FFT FP64)",
    }


def compute_native_contacts_q(
    session,
    group_a_indices: Sequence[int],
    group_b_indices: Sequence[int],
    method: str = "soft_cut",  # "hard_cut" | "soft_cut"
    radius_A: float = 4.5,
    ref_frame: int = 0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute fraction of native contacts Q(t) between Group A and Group B relative to ref_frame.
    """
    idx_a = np.asarray(group_a_indices, dtype=np.int32)
    idx_b = np.asarray(group_b_indices, dtype=np.int32)
    if len(idx_a) == 0 or len(idx_b) == 0:
        raise ValueError("Both Group A and Group B must be non-empty for Q(t) native contacts.")

    if ref_frame < 0 or ref_frame >= session.n_frames:
        raise ValueError(f"Reference frame {ref_frame} out of range [0, {session.n_frames - 1}].")

    sel_a = _index_selection_expr(idx_a)
    sel_b = _index_selection_expr(idx_b)

    session.universe.trajectory[int(ref_frame)]
    session._unwrap_frame_if_needed(assemble_complex=True)
    ref_a = session.universe.select_atoms(sel_a)
    ref_b = session.universe.select_atoms(sel_b)

    # Instantiate reference Universe positions cleanly via refgroup
    end = session.n_frames if stop is None else min(int(stop), session.n_frames)
    step = max(1, int(stride))
    beg = max(0, int(start))

    ca = Contacts(
        session.universe,
        select=(sel_a, sel_b),
        refgroup=(ref_a, ref_b),
        method=method,
        radius=float(radius_A),
        pbc=bool(session.has_pbc),
    )
    if ca.n_initial_contacts == 0:
        raise ValueError(
            f"No native contacts found between Group A and Group B within {radius_A:.1f} Å at reference frame {ref_frame}. "
            "Include sidechain/heavy atoms in Group B or increase cutoff radius."
        )
    ca.run(start=beg, stop=end, step=step)

    ts_arr = np.asarray(ca.results.timeseries, dtype=np.float64)
    frames = session.frame_slice_indices(beg, end, step)
    times_ps = session.get_frame_times_ps(frames)

    q_vals = ts_arr[:, 1] if ts_arr.shape[1] >= 2 else ts_arr[:, 0]
    return {
        "times_ps": times_ps,
        "q_fraction": q_vals,
        "mean_q": float(np.mean(q_vals)) if len(q_vals) else 0.0,
        "method": method,
        "radius_A": radius_A,
        "backend": f"MDAnalysis (Contacts:{method})",
    }

