"""Comprehensive MDTraj-backed scientific analyses (SASA/delta-SASA, DSSP, Dihedrals/Ramachandran,
Baker-Hubbard/Wernet-Nilsson H-Bonds, Residue Contacts, Neighbor Coordination, Shape Tensor,
Symmetry LP-RMSD, NMR J3 Couplings, DRID, Box Density, and Custom Atom Geometry)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from MDAnalysis.analysis.dihedrals import Rama_ref
import mdtraj as md
import numpy as np


def compute_sasa_and_burial(
    session,
    receptor_indices: Sequence[int],
    ligand_indices: Optional[Sequence[int]] = None,
    probe_radius_A: float = 1.4,
    n_sphere_points: int = 960,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute Shrake-Rupley SASA (nm^2 -> A^2) for receptor residues, and if ligand_indices
    are supplied, compute bound complex vs free receptor/ligand buried surface area (delta-SASA).
    """
    rec_idx = np.asarray(receptor_indices, dtype=np.int32)
    if len(rec_idx) == 0:
        raise ValueError("Receptor atom selection must be non-empty for SASA.")

    lig_idx = np.asarray(ligand_indices, dtype=np.int32) if ligand_indices is not None and len(ligand_indices) > 0 else None
    probe_nm = float(probe_radius_A) * 0.1

    if lig_idx is None:
        traj_rec = session.to_mdtraj(atom_indices=rec_idx, start=start, stop=stop, stride=stride)
        sasa_atom_A2 = md.shrake_rupley(
            traj_rec, probe_radius=probe_nm, n_sphere_points=int(n_sphere_points), mode="atom"
        ) * 100.0
        rec_res_per_atom = session.atom_resindex[rec_idx]
        unique_res = np.unique(rec_res_per_atom)
        res_sasa = np.zeros((traj_rec.n_frames, len(unique_res)), dtype=np.float64)
        for k, r_idx in enumerate(unique_res):
            mask = rec_res_per_atom == r_idx
            res_sasa[:, k] = np.sum(sasa_atom_A2[:, mask], axis=1)

        total_sasa = np.sum(res_sasa, axis=1)
        return {
            "times_ps": traj_rec.time.astype(np.float64),
            "total_sasa_A2": total_sasa,
            "resindices": unique_res,
            "res_labels": [session.residues_info[int(r)].label for r in unique_res],
            "res_sasa_mean_A2": np.mean(res_sasa, axis=0),
            "res_delta_sasa_mean_A2": None,
            "buried_interface_A2": None,
            "ligand_atom_labels": None,
            "ligand_atom_delta_sasa_mean_A2": None,
            "backend": "MDTraj (shrake_rupley)",
        }

    if len(np.intersect1d(rec_idx, lig_idx)) > 0:
        raise ValueError("Receptor and Ligand selections must be disjoint for complex delta-SASA.")

    complex_idx = np.concatenate([rec_idx, lig_idx])
    n_rec = len(rec_idx)

    traj_complex = session.to_mdtraj(atom_indices=complex_idx, start=start, stop=stop, stride=stride)
    traj_rec = traj_complex.atom_slice(np.arange(0, n_rec))
    traj_lig = traj_complex.atom_slice(np.arange(n_rec, len(complex_idx)))

    sasa_complex = md.shrake_rupley(
        traj_complex, probe_radius=probe_nm, n_sphere_points=int(n_sphere_points), mode="atom"
    ) * 100.0
    sasa_rec_free = md.shrake_rupley(
        traj_rec, probe_radius=probe_nm, n_sphere_points=int(n_sphere_points), mode="atom"
    ) * 100.0
    sasa_lig_free = md.shrake_rupley(
        traj_lig, probe_radius=probe_nm, n_sphere_points=int(n_sphere_points), mode="atom"
    ) * 100.0

    sasa_rec_bound = sasa_complex[:, :n_rec]
    sasa_lig_bound = sasa_complex[:, n_rec:]

    rec_res_per_atom = session.atom_resindex[rec_idx]
    unique_res = np.unique(rec_res_per_atom)
    res_sasa_bound = np.zeros((traj_complex.n_frames, len(unique_res)), dtype=np.float64)
    res_delta_sasa = np.zeros((traj_complex.n_frames, len(unique_res)), dtype=np.float64)
    for k, r_idx in enumerate(unique_res):
        mask = rec_res_per_atom == r_idx
        bound_sum = np.sum(sasa_rec_bound[:, mask], axis=1)
        free_sum = np.sum(sasa_rec_free[:, mask], axis=1)
        res_sasa_bound[:, k] = bound_sum
        res_delta_sasa[:, k] = free_sum - bound_sum

    lig_delta_atom = sasa_lig_free - sasa_lig_bound
    total_complex = np.sum(sasa_complex, axis=1)
    buried_interface = 0.5 * (np.sum(sasa_rec_free, axis=1) + np.sum(sasa_lig_free, axis=1) - total_complex)

    return {
        "times_ps": traj_complex.time.astype(np.float64),
        "total_sasa_A2": total_complex,
        "buried_interface_A2": buried_interface,
        "resindices": unique_res,
        "res_labels": [session.residues_info[int(r)].label for r in unique_res],
        "res_sasa_mean_A2": np.mean(res_sasa_bound, axis=0),
        "res_delta_sasa_mean_A2": np.mean(res_delta_sasa, axis=0),
        "ligand_atom_labels": [f"{session.atoms_info[int(i)].name} (#{int(i)})" for i in lig_idx],
        "ligand_atom_delta_sasa_mean_A2": np.mean(lig_delta_atom, axis=0),
        "backend": "MDTraj (shrake_rupley)",
    }


def compute_dssp_per_residue(
    session,
    protein_resindices: Sequence[int],
    simplified: bool = True,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """Compute DSSP secondary structure assignment per protein residue over time."""
    res_list = sorted(set(int(r) for r in protein_resindices))
    if not res_list:
        raise ValueError("Select at least 1 protein residue for DSSP.")

    atom_idx = session.get_atoms_for_residues(res_list, heavy_only=False)
    traj = session.to_mdtraj(atom_indices=atom_idx, start=start, stop=stop, stride=stride)
    dssp_codes = md.compute_dssp(traj, simplified=simplified)

    labels = [session.residues_info[r].label for r in res_list]
    if simplified:
        helix_pct = 100.0 * np.mean(dssp_codes == "H", axis=0)
        strand_pct = 100.0 * np.mean(dssp_codes == "E", axis=0)
        coil_pct = 100.0 * np.mean(dssp_codes == "C", axis=0)
    else:
        helix_pct = 100.0 * np.mean(np.isin(dssp_codes, ["H", "G", "I"]), axis=0)
        strand_pct = 100.0 * np.mean(np.isin(dssp_codes, ["E", "B"]), axis=0)
        coil_pct = 100.0 * np.mean(np.isin(dssp_codes, ["C", "T", "S", " "]), axis=0)

    code_map = {"H": 2, "G": 2, "I": 2, "E": 1, "B": 1, "C": 0, "T": 0, "S": 0, " ": 0, "NA": -1}
    dssp_numeric = np.vectorize(lambda s: code_map.get(str(s), -1))(dssp_codes)

    return {
        "times_ps": traj.time.astype(np.float64),
        "resindices": np.asarray(res_list, dtype=np.int32),
        "res_labels": labels,
        "dssp_codes": dssp_codes,
        "dssp_numeric": dssp_numeric,
        "helix_pct": helix_pct,
        "strand_pct": strand_pct,
        "coil_pct": coil_pct,
        "backend": "MDTraj (compute_dssp)",
    }


def compute_residue_dihedrals(
    session,
    resindices: Sequence[int],
    angle_type: str = "chi1",  # "phi" | "psi" | "omega" | "chi1" | "chi2" | "chi3" | "chi4" | "chi5"
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """Compute per-residue dihedral angles (degrees in [-180, 180]) for selected residues."""
    sel_res = sorted(set(int(r) for r in resindices))
    if not sel_res:
        raise ValueError("Select at least 1 residue for dihedral analysis.")

    expanded = set(sel_res)
    if angle_type in {"phi", "psi", "omega"}:
        for r in sel_res:
            if r - 1 >= 0:
                expanded.add(r - 1)
            if r + 1 < session.n_residues:
                expanded.add(r + 1)

    expanded_sorted = sorted(expanded)
    atom_idx = session.get_atoms_for_residues(expanded_sorted, heavy_only=False)
    traj = session.to_mdtraj(atom_indices=atom_idx, start=start, stop=stop, stride=stride)

    periodic = bool(session.has_pbc)
    fn_map = {
        "phi": md.compute_phi,
        "psi": md.compute_psi,
        "omega": md.compute_omega,
        "chi1": md.compute_chi1,
        "chi2": md.compute_chi2,
        "chi3": md.compute_chi3,
        "chi4": md.compute_chi4,
        "chi5": md.compute_chi5,
    }
    if angle_type not in fn_map:
        raise ValueError(f"Unsupported dihedral type: {angle_type}")

    atom_quartets, angles_rad = fn_map[angle_type](traj, periodic=periodic)
    if len(atom_quartets) == 0:
        raise ValueError(f"No {angle_type} dihedrals exist in the selected residues.")

    angles_deg = np.rad2deg(angles_rad)
    target_set = set(sel_res)

    kept_cols: List[int] = []
    kept_labels: List[str] = []
    for col_i, quartet in enumerate(atom_quartets):
        local_atom = int(quartet[1] if angle_type in {"phi", "psi", "omega"} else quartet[0])
        global_atom = int(atom_idx[local_atom])
        r_idx = int(session.atom_resindex[global_atom])
        if r_idx in target_set:
            kept_cols.append(col_i)
            kept_labels.append(f"{session.residues_info[r_idx].label} ({angle_type})")

    if not kept_cols:
        raise ValueError(f"No {angle_type} dihedrals resolved for the chosen target residues.")

    return {
        "times_ps": traj.time.astype(np.float64),
        "angles_deg": angles_deg[:, kept_cols],
        "labels": kept_labels,
        "angle_type": angle_type,
        "backend": f"MDTraj (compute_{angle_type})",
    }


def classify_ramachandran_points(phi_deg: np.ndarray, psi_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classify (phi, psi) angles in degrees against MDAnalysis Richardson/Lovell
    reference grid (Rama_ref, 4-degree bins on [-180, 180)):
      - score >= 17.0  -> 'Favoured'
      - 1.0 <= score < 17.0 -> 'Allowed'
      - score < 1.0    -> 'Outlier'
    Returns (region_labels_array, rama_ref_grid).
    """
    rama_grid = np.load(Rama_ref)
    phi_idx = np.floor((np.asarray(phi_deg, dtype=np.float64) + 180.0) / 4.0).astype(np.int64) % 90
    psi_idx = np.floor((np.asarray(psi_deg, dtype=np.float64) + 180.0) / 4.0).astype(np.int64) % 90
    scores = rama_grid[psi_idx, phi_idx]
    regions = np.where(scores >= 17.0, "Favoured", np.where(scores >= 1.0, "Allowed", "Outlier"))
    return regions, rama_grid


def compute_ramachandran(
    session,
    resindices: Sequence[int],
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute matched (phi, psi) pairs in degrees and classify every point and
    residue into Favoured, Allowed, and Outlier Ramachandran regions.
    """
    sel_res = sorted(set(int(r) for r in resindices))
    if not sel_res:
        raise ValueError("Select at least 1 residue for Ramachandran analysis.")

    expanded = set(sel_res)
    for r in sel_res:
        if r - 1 >= 0:
            expanded.add(r - 1)
        if r + 1 < session.n_residues:
            expanded.add(r + 1)

    atom_idx = session.get_atoms_for_residues(sorted(expanded), heavy_only=False)
    traj = session.to_mdtraj(atom_indices=atom_idx, start=start, stop=stop, stride=stride)
    periodic = bool(session.has_pbc)

    phi_q, phi_rad = md.compute_phi(traj, periodic=periodic)
    psi_q, psi_rad = md.compute_psi(traj, periodic=periodic)

    phi_by_res: Dict[int, np.ndarray] = {}
    for col, q in enumerate(phi_q):
        r_idx = int(session.atom_resindex[int(atom_idx[int(q[1])])])
        phi_by_res[r_idx] = np.rad2deg(phi_rad[:, col])

    psi_by_res: Dict[int, np.ndarray] = {}
    for col, q in enumerate(psi_q):
        r_idx = int(session.atom_resindex[int(atom_idx[int(q[1])])])
        psi_by_res[r_idx] = np.rad2deg(psi_rad[:, col])

    matched_res = [r for r in sel_res if r in phi_by_res and r in psi_by_res]
    if not matched_res:
        raise ValueError("No residues with both phi and psi angles found in selection (terminal residues lack phi or psi).")

    phi_all = np.concatenate([phi_by_res[r] for r in matched_res])
    psi_all = np.concatenate([psi_by_res[r] for r in matched_res])
    res_tags = np.concatenate([[session.residues_info[r].label] * traj.n_frames for r in matched_res])
    times_all = np.tile(traj.time.astype(np.float64), len(matched_res))

    regions_all, rama_grid = classify_ramachandran_points(phi_all, psi_all)
    n_tot = max(1, len(regions_all))
    fav_pct = 100.0 * float(np.sum(regions_all == "Favoured")) / n_tot
    all_pct = 100.0 * float(np.sum(regions_all == "Allowed")) / n_tot
    out_pct = 100.0 * float(np.sum(regions_all == "Outlier")) / n_tot

    per_residue_summary: List[Dict[str, object]] = []
    n_f = traj.n_frames
    for idx_r, r in enumerate(matched_res):
        sl = slice(idx_r * n_f, (idx_r + 1) * n_f)
        reg_r = regions_all[sl]
        r_info = session.residues_info[r]
        rname_u = r_info.resname.upper()
        note = "GLY (symmetric)" if rname_u == "GLY" else ("PRO (cyclic)" if rname_u == "PRO" else "General")
        per_residue_summary.append({
            "residue": r_info.label,
            "res_class": note,
            "favoured_pct": 100.0 * float(np.mean(reg_r == "Favoured")),
            "allowed_pct": 100.0 * float(np.mean(reg_r == "Allowed")),
            "outlier_pct": 100.0 * float(np.mean(reg_r == "Outlier")),
            "mean_phi_deg": float(np.mean(phi_all[sl])),
            "mean_psi_deg": float(np.mean(psi_all[sl])),
        })

    return {
        "phi_deg": phi_all,
        "psi_deg": psi_all,
        "regions": regions_all,
        "rama_grid": rama_grid,
        "favoured_pct": fav_pct,
        "allowed_pct": all_pct,
        "outlier_pct": out_pct,
        "per_residue_summary": per_residue_summary,
        "residue_labels": res_tags,
        "times_ps": times_all,
        "n_residues": len(matched_res),
        "backend": "MDTraj (phi/psi) + MDAnalysis (Rama_ref)",
    }


def compute_mdtraj_hbonds(
    session,
    group_a_indices: Sequence[int],
    group_b_indices: Sequence[int],
    method: str = "baker_hubbard",  # "baker_hubbard" | "wernet_nilsson"
    freq_cutoff: float = 0.05,
    distance_cutoff_A: float = 2.5,  # H-Acceptor distance for Baker-Hubbard
    angle_cutoff_deg: float = 120.0,
    sidechain_only: bool = False,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Detect H-bonds using MDTraj Baker-Hubbard or Wernet-Nilsson criteria strictly
    between Group A and Group B, returning per-triad occupancy and geometry.
    """
    idx_a = np.asarray(group_a_indices, dtype=np.int32)
    idx_b = np.asarray(group_b_indices, dtype=np.int32)
    if len(idx_a) == 0 or len(idx_b) == 0:
        raise ValueError("Both Group A and Group B must be non-empty.")

    union_idx = np.unique(np.concatenate([idx_a, idx_b]))
    local_map = {int(g): l for l, g in enumerate(union_idx)}
    set_a_local = set(local_map[int(g)] for g in idx_a)
    set_b_local = set(local_map[int(g)] for g in idx_b)

    traj = session.to_mdtraj(atom_indices=union_idx, start=start, stop=stop, stride=stride)
    periodic = bool(session.has_pbc)

    if method == "baker_hubbard":
        triads = md.baker_hubbard(
            traj,
            freq=float(freq_cutoff),
            exclude_water=False,
            periodic=periodic,
            sidechain_only=bool(sidechain_only),
            distance_cutoff=float(distance_cutoff_A) * 0.1,
            angle_cutoff=float(angle_cutoff_deg),
        )
        # Keep triads bridging Group A and Group B
        triad_rows = [
            t for t in triads
            if ((int(t[0]) in set_a_local and int(t[2]) in set_b_local) or (int(t[0]) in set_b_local and int(t[2]) in set_a_local))
        ]
        triad_arr = np.asarray(triad_rows, dtype=np.int32) if triad_rows else np.empty((0, 3), dtype=np.int32)
        per_frame_triads = None
    elif method == "wernet_nilsson":
        wn_frames = md.wernet_nilsson(
            traj,
            exclude_water=False,
            periodic=periodic,
            sidechain_only=bool(sidechain_only),
        )
        per_frame_triads = []
        triad_set = set()
        for f_arr in wn_frames:
            kept = []
            for t in f_arr:
                d, h, a = int(t[0]), int(t[1]), int(t[2])
                if (d in set_a_local and a in set_b_local) or (d in set_b_local and a in set_a_local):
                    kept.append((d, h, a))
                    triad_set.add((d, h, a))
            per_frame_triads.append(kept)
        triad_arr = np.asarray(sorted(triad_set), dtype=np.int32) if triad_set else np.empty((0, 3), dtype=np.int32)
    else:
        raise ValueError(f"Unsupported MDTraj H-bond method: {method}")

    if len(triad_arr) == 0:
        return {
            "times_ps": traj.time.astype(np.float64),
            "counts": np.zeros(traj.n_frames, dtype=np.int32),
            "mean_hbonds": 0.0,
            "pairs": [],
            "backend": f"MDTraj ({method})",
        }

    # Compute exact D-A and H-A distances (in A) and D-H-A angles (deg) across frames
    ha_pairs = triad_arr[:, [1, 2]]
    da_pairs = triad_arr[:, [0, 2]]
    ha_dist_A = md.compute_distances(traj, ha_pairs, periodic=periodic) * 10.0
    da_dist_A = md.compute_distances(traj, da_pairs, periodic=periodic) * 10.0
    angles_deg = np.rad2deg(md.compute_angles(traj, triad_arr, periodic=periodic))

    if method == "baker_hubbard":
        present = (ha_dist_A <= float(distance_cutoff_A)) & (angles_deg >= float(angle_cutoff_deg))
    else:
        present = np.zeros((traj.n_frames, len(triad_arr)), dtype=bool)
        triad_to_col = {tuple(map(int, t)): c for c, t in enumerate(triad_arr)}
        for f_i, kept in enumerate(per_frame_triads or []):
            for t in kept:
                present[f_i, triad_to_col[t]] = True

    counts = np.sum(present, axis=1).astype(np.int32)
    pairs_table: List[Dict[str, object]] = []
    for c, t in enumerate(triad_arr):
        d_glob = int(union_idx[int(t[0])])
        h_glob = int(union_idx[int(t[1])])
        a_glob = int(union_idx[int(t[2])])
        mask = present[:, c]
        occ = 100.0 * float(np.mean(mask))
        if occ < float(freq_cutoff) * 100.0:
            continue
        d_info = session.atoms_info[d_glob]
        h_info = session.atoms_info[h_glob]
        a_info = session.atoms_info[a_glob]
        d_res = session.residues_info[d_info.resindex]
        a_res = session.residues_info[a_info.resindex]
        direction = "GroupA(Donor) -> GroupB(Acceptor)" if int(t[0]) in set_a_local else "GroupB(Donor) -> GroupA(Acceptor)"
        pairs_table.append({
            "donor_label": f"{d_res.label}:{d_info.name}",
            "hydrogen_label": h_info.name,
            "acceptor_label": f"{a_res.label}:{a_info.name}",
            "direction": direction,
            "occupancy_pct": occ,
            "mean_HA_dist_A": float(np.mean(ha_dist_A[mask, c])) if np.any(mask) else 0.0,
            "mean_DA_dist_A": float(np.mean(da_dist_A[mask, c])) if np.any(mask) else 0.0,
            "mean_angle_deg": float(np.mean(angles_deg[mask, c])) if np.any(mask) else 0.0,
        })

    pairs_table.sort(key=lambda r: r["occupancy_pct"], reverse=True)
    return {
        "times_ps": traj.time.astype(np.float64),
        "counts": counts,
        "mean_hbonds": float(np.mean(counts)) if len(counts) else 0.0,
        "pairs": pairs_table,
        "backend": f"MDTraj ({method})",
    }


def compute_mdtraj_residue_contacts(
    session,
    resindices: Sequence[int],
    scheme: str = "closest-heavy",  # "closest-heavy" | "closest" | "ca"
    cutoff_A: float = 4.5,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute residue-residue distance & contact-frequency matrix using MDTraj compute_contacts.
    Works across protein + ligand residues (ignore_nonprotein=False).
    """
    res_list = sorted(set(int(r) for r in resindices))
    if len(res_list) < 2:
        raise ValueError("Select at least 2 residues for residue-residue contact mapping.")

    atom_idx = session.get_atoms_for_residues(res_list, heavy_only=False)
    traj = session.to_mdtraj(atom_indices=atom_idx, start=start, stop=stop, stride=stride)
    n_res = traj.n_residues

    pairs = np.array([(i, j) for i in range(n_res) for j in range(i + 1, n_res)], dtype=np.int32)
    dists_nm, res_pairs = md.compute_contacts(
        traj,
        contacts=pairs,
        scheme=scheme,
        ignore_nonprotein=False,
        periodic=bool(session.has_pbc),
    )
    dists_A = dists_nm * 10.0
    mean_d = np.mean(dists_A, axis=0)
    freq_c = np.mean(dists_A <= float(cutoff_A), axis=0)

    mean_mat = np.zeros((n_res, n_res), dtype=np.float64)
    freq_mat = np.eye(n_res, dtype=np.float64)
    for k, (i, j) in enumerate(res_pairs):
        mean_mat[i, j] = mean_mat[j, i] = float(mean_d[k])
        freq_mat[i, j] = freq_mat[j, i] = float(freq_c[k])

    labels = [session.residues_info[r].label for r in res_list]
    return {
        "resindices": np.asarray(res_list, dtype=np.int32),
        "res_labels": labels,
        "mean_dist_matrix_A": mean_mat,
        "contact_freq_matrix": freq_mat,
        "cutoff_A": cutoff_A,
        "scheme": scheme,
        "backend": f"MDTraj (compute_contacts:{scheme})",
    }


def compute_mdtraj_neighbors_count(
    session,
    query_indices: Sequence[int],
    haystack_indices: Sequence[int],
    cutoff_A: float = 4.0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Count haystack atoms (e.g. pocket heavy atoms or water oxygens) within cutoff_A
    of query atoms (e.g. ligand or specific ligand atom) per frame using md.compute_neighbors.
    """
    q_idx = np.asarray(query_indices, dtype=np.int32)
    h_idx = np.asarray(haystack_indices, dtype=np.int32)
    if len(q_idx) == 0 or len(h_idx) == 0:
        raise ValueError("Both query and haystack selections must be non-empty.")

    union_idx = np.unique(np.concatenate([q_idx, h_idx]))
    g_to_l = {int(g): l for l, g in enumerate(union_idx)}
    q_loc = np.asarray([g_to_l[int(g)] for g in q_idx], dtype=np.int32)
    h_loc = np.asarray([g_to_l[int(g)] for g in h_idx], dtype=np.int32)

    traj = session.to_mdtraj(atom_indices=union_idx, start=start, stop=stop, stride=stride)
    nbrs = md.compute_neighbors(
        traj,
        cutoff=float(cutoff_A) * 0.1,
        query_indices=q_loc,
        haystack_indices=h_loc,
        periodic=bool(session.has_pbc),
    )
    counts = np.asarray([len(arr) for arr in nbrs], dtype=np.int32)
    return {
        "times_ps": traj.time.astype(np.float64),
        "neighbor_counts": counts,
        "mean_count": float(np.mean(counts)) if len(counts) else 0.0,
        "std_count": float(np.std(counts, ddof=1)) if len(counts) > 1 else 0.0,
        "cutoff_A": cutoff_A,
        "backend": "MDTraj (compute_neighbors)",
    }


def compute_shape_descriptors(
    session,
    atom_indices: Sequence[int],
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute MDTraj gyration tensor descriptors (Rg in A, Principal Moments, Asphericity,
    Acylindricity in A^2, and Relative Shape Anisotropy kappa^2 in [0, 1]).
    """
    idx = np.asarray(atom_indices, dtype=np.int32)
    if len(idx) < 3:
        raise ValueError("Shape tensor descriptors require at least 3 atoms.")

    traj = session.to_mdtraj(atom_indices=idx, start=start, stop=stop, stride=stride)
    masses = session.atom_masses[idx]
    rg_A = md.compute_rg(traj, masses=masses) * 10.0
    pmom_A2 = md.principal_moments(traj) * 100.0
    asph_A2 = md.asphericity(traj) * 100.0
    acyl_A2 = md.acylindricity(traj) * 100.0
    kappa2 = md.relative_shape_antisotropy(traj)

    return {
        "times_ps": traj.time.astype(np.float64),
        "rg_A": rg_A.astype(np.float64),
        "principal_moments_A2": pmom_A2.astype(np.float64),
        "asphericity_A2": asph_A2.astype(np.float64),
        "acylindricity_A2": acyl_A2.astype(np.float64),
        "anisotropy_kappa2": kappa2.astype(np.float64),
        "backend": "MDTraj (gyration_tensor / shape)",
    }


def compute_lprmsd_symmetry(
    session,
    atom_indices: Sequence[int],
    ref_frame: int = 0,
    superpose: bool = True,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute symmetry-aware Linear-Programming RMSD (md.lprmsd) in Angstroms.
    Groups permutable atoms strictly by identical element so distinct elements
    are never swapped, and falls back to exact md.rmsd if <3 distinguishable
    anchor atoms remain for step-1 alignment.
    """
    idx = np.asarray(atom_indices, dtype=np.int32)
    if len(idx) < 3:
        raise ValueError("LP-RMSD requires at least 3 atoms.")
    if ref_frame < 0 or ref_frame >= session.n_frames:
        raise ValueError(f"Reference frame {ref_frame} out of range [0, {session.n_frames - 1}].")

    traj = session.to_mdtraj(atom_indices=idx, start=start, stop=stop, stride=stride)
    ref_traj = session.to_mdtraj(atom_indices=idx, start=int(ref_frame), stop=int(ref_frame) + 1, stride=1)

    by_elem: Dict[str, List[int]] = {}
    for local_i, g_i in enumerate(idx):
        sym = session.atoms_info[int(g_i)].element.upper()
        by_elem.setdefault(sym, []).append(local_i)

    permute_groups = [np.asarray(g, dtype=np.int32) for g in by_elem.values() if len(g) >= 2]
    n_anchors = sum(1 for g in by_elem.values() if len(g) == 1)

    if permute_groups and n_anchors >= 3:
        vals_nm = md.lprmsd(traj, ref_traj, frame=0, permute_groups=permute_groups, superpose=bool(superpose))
        backend = "MDTraj (lprmsd element-grouped)"
    else:
        vals_nm = md.rmsd(traj, ref_traj, frame=0)
        backend = "MDTraj (rmsd exact)"

    vals_A = np.asarray(vals_nm, dtype=np.float64) * 10.0
    return {
        "times_ps": traj.time.astype(np.float64),
        "lprmsd_A": vals_A,
        "mean_A": float(np.mean(vals_A)) if len(vals_A) else 0.0,
        "std_A": float(np.std(vals_A, ddof=1)) if len(vals_A) > 1 else 0.0,
        "backend": backend,
    }


def compute_nmr_j3_couplings(
    session,
    protein_resindices: Sequence[int],
    coupling_type: str = "HN_HA",  # "HN_HA" | "HN_C" | "HN_CB"
    model: str = "Bax2007",
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """Compute Karplus NMR 3J couplings per residue."""
    sel_res = sorted(set(int(r) for r in protein_resindices))
    if not sel_res:
        raise ValueError("Select protein residues for NMR J3 coupling calculation.")

    expanded = set(sel_res)
    for r in sel_res:
        if r - 1 >= 0:
            expanded.add(r - 1)
        if r + 1 < session.n_residues:
            expanded.add(r + 1)

    atom_idx = session.get_atoms_for_residues(sorted(expanded), heavy_only=False)
    traj = session.to_mdtraj(atom_indices=atom_idx, start=start, stop=stop, stride=stride)

    fn_map = {
        "HN_HA": md.compute_J3_HN_HA,
        "HN_C": md.compute_J3_HN_C,
        "HN_CB": md.compute_J3_HN_CB,
    }
    if coupling_type not in fn_map:
        raise ValueError(f"Unsupported J3 coupling type: {coupling_type}")

    quartets, j_vals = fn_map[coupling_type](traj, model=model)
    if len(quartets) == 0:
        raise ValueError(f"No {coupling_type} Karplus atom quartets found (requires backbone amide H).")

    target_set = set(sel_res)
    kept_cols: List[int] = []
    kept_labels: List[str] = []
    for c, q in enumerate(quartets):
        r_idx = int(session.atom_resindex[int(atom_idx[int(q[1])])])
        if r_idx in target_set:
            kept_cols.append(c)
            kept_labels.append(session.residues_info[r_idx].label)

    if not kept_cols:
        raise ValueError(f"No {coupling_type} couplings resolved for target residues.")

    j_sub = j_vals[:, kept_cols]
    return {
        "times_ps": traj.time.astype(np.float64),
        "res_labels": kept_labels,
        "mean_J_Hz": np.mean(j_sub, axis=0),
        "std_J_Hz": np.std(j_sub, axis=0, ddof=1) if traj.n_frames > 1 else np.zeros(len(kept_cols)),
        "j_matrix_Hz": j_sub,
        "coupling_type": coupling_type,
        "backend": f"MDTraj (compute_J3_{coupling_type})",
    }


def compute_mdtraj_drid(
    session,
    atom_indices: Sequence[int],
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """Compute Distribution of Reciprocal Interatomic Distances (DRID) features (3N-dim per frame)."""
    idx = np.asarray(atom_indices, dtype=np.int32)
    if len(idx) < 4:
        raise ValueError("DRID requires at least 4 atoms.")

    traj = session.to_mdtraj(atom_indices=idx, start=start, stop=stop, stride=stride)
    drid_vecs = md.compute_drid(traj)  # (T, 3*N) in 1/nm
    # Compute L2 DRID distance relative to frame 0 as a 1D conformational drift metric
    drift = np.linalg.norm(drid_vecs - drid_vecs[0:1], axis=1)
    return {
        "times_ps": traj.time.astype(np.float64),
        "drid_vectors": drid_vecs,
        "drid_drift_from_ref": drift,
        "n_features": drid_vecs.shape[1],
        "backend": "MDTraj (compute_drid)",
    }


def compute_system_density(
    session,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """Compute full-box mass density (kg/m^3) in bounded frame chunks via MDTraj."""
    if not session.has_pbc:
        raise ValueError("Box density calculation requires valid PBC unit cell dimensions.")

    frames = session.frame_slice_indices(start, stop, stride)
    if len(frames) == 0:
        raise ValueError("Selected frame range contains 0 frames.")

    times_chunks: List[np.ndarray] = []
    dens_chunks: List[np.ndarray] = []
    chunk_len = 100
    for off in range(0, len(frames), chunk_len):
        f_beg = int(frames[off])
        f_end = int(frames[min(off + chunk_len - 1, len(frames) - 1)]) + 1
        traj_chunk = session.to_mdtraj(atom_indices=None, start=f_beg, stop=f_end, stride=stride)
        times_chunks.append(traj_chunk.time.astype(np.float64))
        dens_chunks.append(md.density(traj_chunk, masses=session.atom_masses).astype(np.float64))

    times = np.concatenate(times_chunks)
    dens = np.concatenate(dens_chunks)
    return {
        "times_ps": times,
        "density_kg_m3": dens,
        "mean_kg_m3": float(np.mean(dens)) if len(dens) else 0.0,
        "std_kg_m3": float(np.std(dens, ddof=1)) if len(dens) > 1 else 0.0,
        "backend": "MDTraj (density)",
    }


def compute_custom_geometry_mdtraj(
    session,
    atom_indices_tuple: Sequence[int],
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict[str, object]:
    """
    Compute exact PBC distance (2 atoms, A), angle (3 atoms, deg), or dihedral (4 atoms, deg)
    for user-picked atom indices (e.g. specific ligand torsion or pocket-ligand pair).
    """
    atoms = [int(a) for a in atom_indices_tuple]
    k = len(atoms)
    if k not in (2, 3, 4):
        raise ValueError("Provide 2 atoms (distance), 3 atoms (angle), or 4 atoms (dihedral).")

    uniq = np.unique(np.asarray(atoms, dtype=np.int32))
    if len(uniq) != k:
        raise ValueError("Selected atom indices must be distinct.")

    g_to_l = {int(g): l for l, g in enumerate(uniq)}
    local_tuple = np.array([[g_to_l[g] for g in atoms]], dtype=np.int32)
    traj = session.to_mdtraj(atom_indices=uniq, start=start, stop=stop, stride=stride)
    periodic = bool(session.has_pbc)

    labels = [f"{session.residues_info[session.atoms_info[g].resindex].resname}:{session.atoms_info[g].name}(#{g})" for g in atoms]
    desc = " - ".join(labels)

    if k == 2:
        vals = md.compute_distances(traj, local_tuple, periodic=periodic)[:, 0] * 10.0
        unit = "Å"
        kind = "Distance"
    elif k == 3:
        vals = np.rad2deg(md.compute_angles(traj, local_tuple, periodic=periodic)[:, 0])
        unit = "°"
        kind = "Angle"
    else:
        vals = np.rad2deg(md.compute_dihedrals(traj, local_tuple, periodic=periodic)[:, 0])
        unit = "°"
        kind = "Dihedral"

    return {
        "times_ps": traj.time.astype(np.float64),
        "values": vals.astype(np.float64),
        "unit": unit,
        "kind": kind,
        "description": desc,
        "mean": float(np.mean(vals)) if len(vals) else 0.0,
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "backend": f"MDTraj (compute_{kind.lower()}s)",
    }
