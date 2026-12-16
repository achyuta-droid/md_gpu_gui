"""Unified trajectory session bridging MDAnalysis and MDTraj with scientific safeguards."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, Iterator, List, Optional, Sequence, Tuple
import warnings

import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
from MDAnalysis.lib.mdamath import triclinic_vectors
from MDAnalysis.topology.guessers import guess_atom_element
import mdtraj as md
import mdtraj.core.element as md_elem
import numpy as np


_ELEMENT_MASSES: Dict[str, float] = {
    "H": 1.008, "D": 2.014, "T": 3.016, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "LI": 6.94, "B": 10.81, "NA": 22.990, "MG": 24.305, "SI": 28.085,
    "P": 30.974, "S": 32.06, "CL": 35.45, "K": 39.098, "CA": 40.078, "MN": 54.938,
    "FE": 55.845, "CO": 58.933, "NI": 58.693, "CU": 63.546, "ZN": 65.38, "SE": 78.971,
    "BR": 79.904, "RB": 85.468, "I": 126.904, "CS": 132.905, "BA": 137.327,
}

_COVALENT_RADII: Dict[str, float] = {
    "H": 0.31, "D": 0.31, "T": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02, "SE": 1.20,
    "BR": 1.20, "I": 1.39, "FE": 1.32, "ZN": 1.22, "MG": 1.41, "CA": 1.76,
}


SOLVENT_RESNAMES = {
    "SOL", "WAT", "HOH", "TIP3", "TIP3P", "TIP4", "TIP4P", "TIP5P",
    "SPC", "SPCE", "OPC", "T3P", "T4P", "TP3", "TP4", "TP5", "SWM4", "H2O", "DOD",
}

ION_RESNAMES = {
    "NA", "CL", "K", "MG", "CA", "ZN", "FE", "CU", "MN", "LI", "RB", "CS",
    "SOD", "CLA", "POT", "CAL", "CES", "RUB", "LIT", "BAR", "MG2", "ZN2",
    "NA+", "CL-", "K+", "CA2+", "BR", "I", "F",
}


@dataclass(frozen=True)
class ResidueInfo:
    """Metadata for a single residue keyed by unique Universe resindex."""

    resindex: int
    resid: int
    resname: str
    chain_id: str
    segid: str
    category: str  # protein | nucleic | ligand | ion | solvent | other
    n_atoms: int
    n_heavy_atoms: int
    total_mass: float
    atom_indices: Tuple[int, ...]
    heavy_atom_indices: Tuple[int, ...]

    @property
    def label(self) -> str:
        chain_tag = self.chain_id or self.segid or "-"
        return f"{chain_tag}:{self.resname} {self.resid} [#{self.resindex}]"


@dataclass(frozen=True)
class AtomInfo:
    """Metadata for a single atom (used in Ligand / Residue Atom Inspector)."""

    index: int       # 0-based Universe atom index
    serial: int      # 1-based PDB/PSF id
    name: str
    element: str
    atom_type: str
    mass: float
    charge: float
    is_heavy: bool
    resindex: int
    resid: int
    resname: str
    chain_id: str


@dataclass(frozen=True)
class TopologyDiagnostics:
    """Reports metadata completeness and PBC/time warnings for scientific transparency."""

    topology_format: str
    trajectory_format: str
    n_atoms: int
    n_residues: int
    n_frames: int
    native_dt_ps: float
    effective_dt_ps: float
    dt_overridden: bool
    has_pbc: bool
    pbc_type: str  # "none" | "orthorhombic" | "triclinic"
    has_bonds: bool
    has_masses: bool
    has_charges: bool
    has_elements: bool
    warnings: List[str] = field(default_factory=list)


def _safe_element_symbol(atom) -> str:
    """Resolve a clean element symbol for an MDAnalysis Atom."""
    elem = ""
    if hasattr(atom, "element"):
        try:
            elem = str(atom.element or "").strip()
        except Exception:
            elem = ""
    if not elem or elem.lower() in {"", "none", "x"}:
        try:
            elem = guess_atom_element(atom.name)
        except Exception:
            elem = ""
    if not elem:
        # Fallback: strip digits from atom name
        chars = [c for c in atom.name.strip() if c.isalpha()]
        elem = chars[0].upper() if chars else "C"
    # Normalize capitalization (e.g. CL -> Cl, NA -> Na, FE -> Fe)
    elem = elem.strip()
    if len(elem) >= 2 and elem[1:].isalpha():
        return elem[0].upper() + elem[1:].lower()
    return elem.upper()


def _is_heavy_element(symbol: str, mass: float) -> bool:
    """Return True if atom is non-hydrogen and non-virtual."""
    sym = symbol.strip().upper()
    if sym in {"H", "D", "T", "VS", "MW", "LP", "EP"}:
        return False
    if mass > 0.0 and mass < 2.5 and sym.startswith("H"):
        return False
    if sym.startswith("H") and len(sym) == 1:
        return False
    return True


def _resolve_mdtraj_element(symbol: str):
    """Map an element symbol cleanly to an mdtraj Element."""
    sym = symbol.strip()
    if sym.upper() in {"VS", "MW", "LP", "EP", ""}:
        return md_elem.virtual
    try:
        return md_elem.get_by_symbol(sym)
    except KeyError:
        if len(sym) > 1:
            try:
                return md_elem.get_by_symbol(sym[0].upper())
            except KeyError:
                pass
        return md_elem.carbon


class TrajectorySession:
    """Holds an active MDAnalysis Universe and builds synchronized MDTraj / NumPy / CUDA views."""

    def __init__(
        self,
        topology_path: str,
        trajectory_path: Optional[str] = None,
        dt_override_ps: Optional[float] = None,
        unwrap_pbc: bool = True,
    ) -> None:
        self.topology_path = str(Path(topology_path).resolve())
        self.trajectory_path = str(Path(trajectory_path).resolve()) if trajectory_path else None
        self.dt_override_ps = dt_override_ps if (dt_override_ps is not None and dt_override_ps > 0) else None
        self.unwrap_pbc = unwrap_pbc

        self._temp_dir: Optional[tempfile.TemporaryDirectory] = None
        self._tpr_fallback_warning: Optional[str] = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.universe = self._open_universe(self.topology_path, self.trajectory_path)

        # Inspect first frame
        self.universe.trajectory[0]
        self.n_atoms = self.universe.atoms.n_atoms
        self.n_residues = self.universe.residues.n_residues
        self.n_frames = len(self.universe.trajectory)

        # Inspect topology capabilities
        self._has_bonds = hasattr(self.universe.atoms, "bonds") and len(self.universe.bonds) > 0
        self._has_masses = hasattr(self.universe.atoms, "masses") and np.any(self.universe.atoms.masses > 0)
        self._has_charges = hasattr(self.universe.atoms, "charges")
        self._has_elements = hasattr(self.universe.atoms, "elements")

        # Inspect PBC on frame 0
        dims = self.universe.trajectory.ts.dimensions
        self.has_pbc = dims is not None and len(dims) >= 6 and np.all(dims[:3] > 1e-3)
        if not self.has_pbc:
            self.pbc_type = "none"
        elif np.allclose(dims[3:6], [90.0, 90.0, 90.0], atol=1e-2):
            self.pbc_type = "orthorhombic"
        else:
            self.pbc_type = "triclinic"

        # Inspect time step & t0 across multiple sampled frames (handles duplicate t0 frames)
        self.t0_ps = float(self.universe.trajectory.ts.time)
        native_dt = float(getattr(self.universe.trajectory, "dt", 0.0) or 0.0)
        sample_times: List[float] = [self.t0_ps]
        if self.n_frames > 1:
            sample_idx = sorted(set([
                0,
                1,
                min(2, self.n_frames - 1),
                self.n_frames // 2,
                self.n_frames - 1,
            ]))
            sample_times = []
            for s_i in sample_idx:
                sample_times.append(float(self.universe.trajectory[s_i].time))
            self.universe.trajectory[0]
            if native_dt <= 0.0:
                diffs = [
                    (sample_times[k + 1] - sample_times[k]) / float(sample_idx[k + 1] - sample_idx[k])
                    for k in range(len(sample_idx) - 1)
                    if sample_times[k + 1] > sample_times[k]
                ]
                if diffs:
                    native_dt = float(np.median(diffs))
        self.native_dt_ps = native_dt
        self.effective_dt_ps = self.dt_override_ps if self.dt_override_ps else (native_dt if native_dt > 0 else 1.0)
        self._native_times_valid = (
            self.n_frames <= 1
            or (max(sample_times) - min(sample_times)) > 1e-9
        )
        self._cached_native_times_ps: Optional[np.ndarray] = None
        self.universe.trajectory[0]

        self.warnings: List[str] = []
        self._collect_warnings()

        # Precompute atom & residue metadata
        self.atoms_info: List[AtomInfo] = []
        self.residues_info: List[ResidueInfo] = []
        self.atom_is_heavy = np.zeros(self.n_atoms, dtype=bool)
        self.atom_masses = np.ones(self.n_atoms, dtype=np.float64)
        self.atom_resindex = np.zeros(self.n_atoms, dtype=np.int32)
        self._build_metadata()

        # Precompute vectorized BFS unwrapping plan & complex assembly fragments
        self._inferred_bond_pairs: List[Tuple[int, int]] = []
        self._unwrap_bonds_u = np.array([], dtype=np.int32)
        self._unwrap_bonds_v = np.array([], dtype=np.int32)
        self._unwrap_levels: List[Tuple[np.ndarray, np.ndarray]] = []
        self._unwrap_fragments: List[np.ndarray] = []
        self._build_unwrap_plan()

        # Cached MDTraj Topology (built lazily on demand)
        self._mdtraj_topology: Optional[md.Topology] = None

    def _open_universe(self, top_path: str, traj_path: Optional[str]) -> mda.Universe:
        """Open MDAnalysis Universe with TPX-version gmx fallback and XTC offset recovery."""
        def _load(t_path: str, x_path: Optional[str], refresh_offsets: bool = False) -> mda.Universe:
            if x_path:
                ext = Path(x_path).suffix.lower()
                kwargs = {"refresh_offsets": True} if (refresh_offsets and ext in {".xtc", ".trr"}) else {}
                return mda.Universe(t_path, x_path, **kwargs)
            return mda.Universe(t_path)

        try:
            return _load(top_path, traj_path, refresh_offsets=False)
        except Exception as exc:
            msg = str(exc).lower()
            if Path(top_path).suffix.lower() == ".tpr" and ("tpx" in msg or "version" in msg):
                converted_gro = self._convert_tpr_via_gmx(top_path)
                self._tpr_fallback_warning = (
                    "GROMACS TPX version is newer than MDAnalysis 2.9.0 parser; converted .tpr via gmx editconf "
                    "to temporary .gro topology (PBC covalent bonds inferred geometrically; partial charges unavailable)."
                )
                try:
                    return _load(converted_gro, traj_path, refresh_offsets=False)
                except Exception:
                    if traj_path:
                        return _load(converted_gro, traj_path, refresh_offsets=True)
                    raise
            if traj_path and Path(traj_path).suffix.lower() in {".xtc", ".trr"}:
                try:
                    return _load(top_path, traj_path, refresh_offsets=True)
                except Exception:
                    raise exc
            raise

    def _convert_tpr_via_gmx(self, tpr_path: str) -> str:
        gmx_bin = None
        for cand in ("gmx", "gmx_mpi", "gmx_d", "/usr/local/gromacs/bin/gmx", "/usr/bin/gmx", "/usr/local/bin/gmx"):
            found = shutil.which(cand) if "/" not in cand else (cand if Path(cand).exists() else None)
            if found:
                gmx_bin = found
                break
        if not gmx_bin:
            raise RuntimeError(
                f"Cannot parse {tpr_path} (unsupported TPX version) and 'gmx' executable was not found for fallback conversion."
            )
        self._temp_dir = tempfile.TemporaryDirectory(prefix="md_gpu_gui_tpr_")
        out_gro = str(Path(self._temp_dir.name) / "converted_top.gro")
        sub_env = os.environ.copy()
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass and "LD_LIBRARY_PATH" in sub_env:
            sub_env["LD_LIBRARY_PATH"] = ":".join(
                p for p in sub_env["LD_LIBRARY_PATH"].split(":") if p and p != meipass
            )
        proc = subprocess.run(
            [gmx_bin, "editconf", "-f", tpr_path, "-o", out_gro],
            capture_output=True,
            text=True,
            check=False,
            env=sub_env,
        )
        if proc.returncode != 0 or not Path(out_gro).exists():
            raise RuntimeError(f"gmx editconf failed on {tpr_path}: {proc.stderr.strip()}")
        return out_gro

    def _infer_solute_bonds_pbc(self) -> List[Tuple[int, int]]:
        """Infer non-solvent covalent bonds using PBC minimum-image distances on frame 0."""
        if self._inferred_bond_pairs:
            return self._inferred_bond_pairs

        self.universe.trajectory[0]
        pos0 = self.universe.atoms.positions
        dims = self.universe.trajectory.ts.dimensions if self.has_pbc else None
        box = dims if (dims is not None and len(dims) >= 6 and np.all(dims[:3] > 1e-3)) else None

        bonds: List[Tuple[int, int]] = []
        seen = set()

        def _add(a: int, b: int) -> None:
            k = (min(a, b), max(a, b))
            if k not in seen:
                seen.add(k)
                bonds.append(k)

        non_solv = [r for r in self.residues_info if r.category != "solvent"]
        for r in non_solv:
            if r.n_atoms < 2:
                continue
            idxs = np.asarray(r.atom_indices, dtype=np.int32)
            dmat = distance_array(pos0[idxs], pos0[idxs], box=box)
            n_r = len(idxs)
            for i in range(n_r):
                gi = int(idxs[i])
                ei = self.atoms_info[gi].element.upper()
                ri = _COVALENT_RADII.get(ei, 0.77)
                for j in range(i + 1, n_r):
                    gj = int(idxs[j])
                    ej = self.atoms_info[gj].element.upper()
                    rj = _COVALENT_RADII.get(ej, 0.77)
                    if ri < 0.4 and rj < 0.4:
                        continue
                    d = float(dmat[i, j])
                    if 0.4 < d <= 1.28 * (ri + rj):
                        _add(gi, gj)

        # Inter-residue backbone peptide (C-N) & nucleic (O3'-P) & disulfide (SG-SG) bonds
        cys_sg: List[int] = []
        for idx_pos in range(len(non_solv)):
            r_cur = non_solv[idx_pos]
            if r_cur.resname.upper() in {"CYS", "CYX", "CSS", "CYM"}:
                for ai in r_cur.atom_indices:
                    if self.atoms_info[ai].name == "SG":
                        cys_sg.append(ai)
            if idx_pos + 1 >= len(non_solv):
                continue
            r_nxt = non_solv[idx_pos + 1]
            if r_cur.category != r_nxt.category:
                continue
            if (r_cur.chain_id or r_cur.segid) != (r_nxt.chain_id or r_nxt.segid):
                continue
            if r_cur.category == "protein":
                c_idx = next((ai for ai in r_cur.atom_indices if self.atoms_info[ai].name == "C"), None)
                n_idx = next((ai for ai in r_nxt.atom_indices if self.atoms_info[ai].name == "N"), None)
                if c_idx is not None and n_idx is not None:
                    d = float(distance_array(pos0[c_idx:c_idx + 1], pos0[n_idx:n_idx + 1], box=box)[0, 0])
                    if 0.8 < d <= 2.1:
                        _add(c_idx, n_idx)
            elif r_cur.category == "nucleic":
                o3_idx = next((ai for ai in r_cur.atom_indices if self.atoms_info[ai].name in {"O3'", "O3*"}), None)
                p_idx = next((ai for ai in r_nxt.atom_indices if self.atoms_info[ai].name == "P"), None)
                if o3_idx is not None and p_idx is not None:
                    d = float(distance_array(pos0[o3_idx:o3_idx + 1], pos0[p_idx:p_idx + 1], box=box)[0, 0])
                    if 0.8 < d <= 2.3:
                        _add(o3_idx, p_idx)

        if len(cys_sg) >= 2:
            sg_arr = np.asarray(cys_sg, dtype=np.int32)
            sg_dmat = distance_array(pos0[sg_arr], pos0[sg_arr], box=box)
            for i in range(len(sg_arr)):
                for j in range(i + 1, len(sg_arr)):
                    if 1.5 < float(sg_dmat[i, j]) <= 2.5:
                        _add(int(sg_arr[i]), int(sg_arr[j]))

        self._inferred_bond_pairs = bonds
        return bonds

    def _build_unwrap_plan(self) -> None:
        """Precompute BFS spanning trees and fragment groups for non-solvent molecules (pure NumPy)."""
        self._unwrap_bonds_u = np.array([], dtype=np.int32)
        self._unwrap_bonds_v = np.array([], dtype=np.int32)
        self._unwrap_levels = []
        self._unwrap_fragments = []

        solvent_atoms = set()
        for r in self.residues_info:
            if r.category == "solvent":
                solvent_atoms.update(r.atom_indices)

        raw_bonds = (
            [(int(b[0]), int(b[1])) for b in self.universe.bonds.to_indices()]
            if self._has_bonds
            else self._infer_solute_bonds_pbc()
        )

        adj: Dict[int, List[int]] = {}
        u_list: List[int] = []
        v_list: List[int] = []
        for a0, a1 in raw_bonds:
            if a0 in solvent_atoms or a1 in solvent_atoms:
                continue
            u_list.append(a0)
            v_list.append(a1)
            adj.setdefault(a0, []).append(a1)
            adj.setdefault(a1, []).append(a0)

        if u_list:
            self._unwrap_bonds_u = np.asarray(u_list, dtype=np.int32)
            self._unwrap_bonds_v = np.asarray(v_list, dtype=np.int32)

        visited = set()
        levels_p: List[List[int]] = []
        levels_c: List[List[int]] = []
        fragments: List[List[int]] = []

        for root in sorted(adj.keys()):
            if root in visited:
                continue
            visited.add(root)
            comp = [root]
            frontier = [root]
            lvl = 0
            while frontier:
                next_frontier: List[int] = []
                for parent in frontier:
                    for child in adj[parent]:
                        if child not in visited:
                            visited.add(child)
                            comp.append(child)
                            next_frontier.append(child)
                            if lvl >= len(levels_p):
                                levels_p.append([])
                                levels_c.append([])
                            levels_p[lvl].append(parent)
                            levels_c[lvl].append(child)
                frontier = next_frontier
                lvl += 1
            fragments.append(sorted(comp))

        # Include unbonded non-solvent residues (e.g. single-atom cofactors/ions) as own fragments
        for r in self.residues_info:
            if r.category in {"protein", "nucleic", "ligand"}:
                rem = [ai for ai in r.atom_indices if ai not in visited]
                if rem:
                    fragments.append(sorted(rem))

        self._unwrap_levels = [
            (np.asarray(ps, dtype=np.int32), np.asarray(cs, dtype=np.int32))
            for ps, cs in zip(levels_p, levels_c)
        ]

        # Order fragments so largest protein/nucleic chain comes first as complex anchor
        def _frag_sort_key(comp_list: List[int]) -> Tuple[int, int]:
            has_bio = any(
                self.residues_info[int(self.atom_resindex[ai])].category in {"protein", "nucleic"}
                for ai in comp_list[:10]
            )
            return (1 if has_bio else 0, len(comp_list))

        fragments.sort(key=_frag_sort_key, reverse=True)
        self._unwrap_fragments = [np.asarray(f, dtype=np.int32) for f in fragments if f]

    def _collect_warnings(self) -> None:
        traj_ext = Path(self.trajectory_path).suffix.lower() if self.trajectory_path else Path(self.topology_path).suffix.lower()
        top_ext = Path(self.topology_path).suffix.lower()

        if self._tpr_fallback_warning:
            self.warnings.append(self._tpr_fallback_warning)
        if traj_ext == ".dcd" and self.dt_override_ps is None:
            if self.native_dt_ps <= 0 or abs(self.native_dt_ps - 0.04888821) < 1e-4 or self.native_dt_ps == 1.0:
                self.warnings.append(
                    f"DCD native dt={self.native_dt_ps:.6g} ps. Verify or override dt (ps/frame) if your engine used AKMA/custom units."
                )
        if not self.has_pbc:
            self.warnings.append("No valid PBC unit cell dimensions found; distances will use non-periodic Cartesian geometry.")
        if not self._has_bonds:
            self.warnings.append(
                f"Topology ({top_ext}) has no explicit bond records; PBC covalent bonds & H-bonds are inferred geometrically from frame 0."
            )
        if not self._has_charges:
            self.warnings.append(
                f"Topology ({top_ext}) lacks partial charges; H-bond analysis uses geometric donor/acceptor element definitions."
            )
        if top_ext in {".gro", ".pdb"}:
            self.warnings.append(
                f"Loaded {top_ext} topology: for full bond/charge/mass fidelity, pair .xtc with .tpr and .dcd with .psf when available."
            )

    def diagnostics(self) -> TopologyDiagnostics:
        top_ext = Path(self.topology_path).suffix.lower()
        traj_ext = Path(self.trajectory_path).suffix.lower() if self.trajectory_path else top_ext
        return TopologyDiagnostics(
            topology_format=top_ext,
            trajectory_format=traj_ext,
            n_atoms=self.n_atoms,
            n_residues=self.n_residues,
            n_frames=self.n_frames,
            native_dt_ps=self.native_dt_ps,
            effective_dt_ps=self.effective_dt_ps,
            dt_overridden=self.dt_override_ps is not None,
            has_pbc=self.has_pbc,
            pbc_type=self.pbc_type,
            has_bonds=self._has_bonds,
            has_masses=self._has_masses,
            has_charges=self._has_charges,
            has_elements=self._has_elements,
            warnings=list(self.warnings),
        )

    def _build_metadata(self) -> None:
        protein_resindices = set(int(r.resindex) for r in self.universe.select_atoms("protein").residues)
        nucleic_resindices = set(int(r.resindex) for r in self.universe.select_atoms("nucleic").residues)

        masses = np.asarray(self.universe.atoms.masses, dtype=np.float64) if self._has_masses else np.zeros(self.n_atoms, dtype=np.float64)
        charges = self.universe.atoms.charges if self._has_charges else np.zeros(self.n_atoms, dtype=np.float64)

        self.atom_masses = np.ones(self.n_atoms, dtype=np.float64)
        self.atom_resindex = np.asarray(self.universe.atoms.resindices, dtype=np.int32)

        temp_atoms: List[Optional[AtomInfo]] = [None] * self.n_atoms

        for res in self.universe.residues:
            r_idx = int(res.resindex)
            r_name = str(res.resname).strip()
            r_name_upper = r_name.upper()
            r_segid = str(getattr(res, "segid", "") or "").strip()

            # Resolve chainID cleanly across .tpr / .psf / .pdb / .gro
            chain_vals = set()
            for a in res.atoms:
                cid = str(getattr(a, "chainID", "") or "").strip()
                if cid:
                    chain_vals.add(cid)
            chain_id = next(iter(chain_vals)) if chain_vals else r_segid

            atom_idxs: List[int] = []
            heavy_idxs: List[int] = []
            tot_mass = 0.0

            for a in res.atoms:
                idx = int(a.index)
                sym = _safe_element_symbol(a)
                m_raw = float(masses[idx]) if idx < len(masses) else 0.0
                if m_raw > 0.0:
                    m = m_raw
                elif sym.upper() in {"VS", "MW", "LP", "EP"}:
                    m = 0.0
                else:
                    m = _ELEMENT_MASSES.get(sym.upper(), 12.011)
                self.atom_masses[idx] = m
                q = float(charges[idx]) if idx < len(charges) else 0.0
                heavy = _is_heavy_element(sym, m)
                self.atom_is_heavy[idx] = heavy
                atom_idxs.append(idx)
                if heavy:
                    heavy_idxs.append(idx)
                tot_mass += m

                atype = str(getattr(a, "type", "") or "").strip()
                temp_atoms[idx] = AtomInfo(
                    index=idx,
                    serial=int(getattr(a, "id", idx + 1)),
                    name=str(a.name).strip(),
                    element=sym,
                    atom_type=atype,
                    mass=m,
                    charge=q,
                    is_heavy=heavy,
                    resindex=r_idx,
                    resid=int(res.resid),
                    resname=r_name,
                    chain_id=chain_id,
                )

            if r_idx in protein_resindices:
                cat = "protein"
            elif r_idx in nucleic_resindices:
                cat = "nucleic"
            elif r_name_upper in SOLVENT_RESNAMES:
                cat = "solvent"
            elif r_name_upper in ION_RESNAMES or (len(atom_idxs) == 1 and r_name_upper not in protein_resindices):
                cat = "ion"
            elif len(atom_idxs) >= 2:
                cat = "ligand"
            else:
                cat = "other"

            self.residues_info.append(
                ResidueInfo(
                    resindex=r_idx,
                    resid=int(res.resid),
                    resname=r_name,
                    chain_id=chain_id,
                    segid=r_segid,
                    category=cat,
                    n_atoms=len(atom_idxs),
                    n_heavy_atoms=len(heavy_idxs),
                    total_mass=tot_mass,
                    atom_indices=tuple(atom_idxs),
                    heavy_atom_indices=tuple(heavy_idxs),
                )
            )

        self.atoms_info = [a for a in temp_atoms if a is not None]

    def get_residues_by_category(self, categories: Sequence[str]) -> List[ResidueInfo]:
        cats = set(categories)
        return [r for r in self.residues_info if r.category in cats]

    def get_atoms_for_residues(self, resindices: Sequence[int], heavy_only: bool = False) -> np.ndarray:
        """Return sorted 0-based atom indices belonging to the given resindices."""
        idx_list: List[int] = []
        rset = set(int(r) for r in resindices)
        for r in self.residues_info:
            if r.resindex in rset:
                idx_list.extend(r.heavy_atom_indices if heavy_only else r.atom_indices)
        return np.asarray(sorted(idx_list), dtype=np.int32)

    def select_indices(self, selection_str: str) -> np.ndarray:
        """Evaluate an MDAnalysis selection string and return 0-based atom indices."""
        ag = self.universe.select_atoms(selection_str)
        return np.asarray(ag.indices, dtype=np.int32)

    def describe_selection(self, atom_indices: Sequence[int]) -> Dict[str, object]:
        """Return atom count, residue count, heavy count, mass, and charge for verification."""
        idxs = np.asarray(atom_indices, dtype=np.int32)
        if len(idxs) == 0:
            return {"n_atoms": 0, "n_heavy": 0, "n_residues": 0, "mass": 0.0, "charge": 0.0}
        res_set = set(int(self.atom_resindex[i]) for i in idxs)
        n_heavy = int(np.sum(self.atom_is_heavy[idxs]))
        mass = float(np.sum(self.atom_masses[idxs]))
        charge = float(sum(self.atoms_info[int(i)].charge for i in idxs))
        return {
            "n_atoms": int(len(idxs)),
            "n_heavy": n_heavy,
            "n_residues": len(res_set),
            "mass": mass,
            "charge": charge,
        }

    def set_dt_override(self, dt_override_ps: Optional[float]) -> None:
        """Update dt override live after loading a session."""
        self.dt_override_ps = dt_override_ps if (dt_override_ps is not None and dt_override_ps > 0) else None
        self.effective_dt_ps = self.dt_override_ps if self.dt_override_ps else (self.native_dt_ps if self.native_dt_ps > 0 else 1.0)

    def resolve_frame_time_ps(self, f_idx: int, ts_time: float) -> float:
        """Return authoritative timestamp (ps) for frame f_idx, honoring dt override and t0."""
        if self.dt_override_ps is not None:
            return float(f_idx) * self.dt_override_ps
        if self._native_times_valid:
            return float(ts_time)
        return float(f_idx) * self.effective_dt_ps

    def get_frame_times_ps(self, frame_indices: Sequence[int]) -> np.ndarray:
        """Return authoritative timestamps (ps) for arbitrary frame indices."""
        frames = np.asarray(frame_indices, dtype=np.int64)
        if len(frames) == 0:
            return np.array([], dtype=np.float64)
        if self.dt_override_ps is not None:
            return frames.astype(np.float64) * self.dt_override_ps
        if not self._native_times_valid:
            return frames.astype(np.float64) * self.effective_dt_ps
        if self._cached_native_times_ps is not None:
            return self._cached_native_times_ps[frames]
        out = np.empty(len(frames), dtype=np.float64)
        for k, f_idx in enumerate(frames):
            ts = self.universe.trajectory[int(f_idx)]
            out[k] = float(ts.time)
        if len(frames) == self.n_frames and np.array_equal(frames, np.arange(self.n_frames, dtype=np.int64)):
            self._cached_native_times_ps = out.copy()
        return out

    def frame_slice_indices(self, start: int = 0, stop: Optional[int] = None, stride: int = 1) -> np.ndarray:
        end = self.n_frames if stop is None else min(int(stop), self.n_frames)
        step = max(1, int(stride))
        beg = max(0, int(start))
        return np.arange(beg, end, step, dtype=np.int64)

    def frame_range_for_time_window(self, t_start_ps: float, t_end_ps: float) -> Tuple[int, int]:
        """Resolve inclusive time window [t_start_ps, t_end_ps] into (start_frame, stop_frame_exclusive)."""
        if t_end_ps < t_start_ps:
            raise ValueError("End time must be >= start time.")
        all_times = self.get_frame_times_ps(np.arange(self.n_frames, dtype=np.int64))
        mask = (all_times >= float(t_start_ps) - 1e-6) & (all_times <= float(t_end_ps) + 1e-6)
        hits = np.where(mask)[0]
        if len(hits) == 0:
            raise ValueError(
                f"No frames fall within [{t_start_ps:.3g}, {t_end_ps:.3g}] ps "
                f"(trajectory spans [{all_times[0]:.3g}, {all_times[-1]:.3g}] ps)."
            )
        return int(hits[0]), int(hits[-1]) + 1

    def _build_pdb_atom_metadata(self, export_indices: np.ndarray) -> Tuple[List[str], List[str], List[str]]:
        """Assign clean PDB record_types, chainIDs, and elements for exported atoms."""
        chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        # Map each atom to its connected fragment index so multi-chain .gro/.tpr proteins get distinct chains
        atom_to_frag: Dict[int, int] = {}
        for f_i, frag in enumerate(self._unwrap_fragments):
            for ai in frag:
                atom_to_frag[int(ai)] = f_i

        poly_chain_map: Dict[Tuple[str, str, int], str] = {}
        next_letter_idx = 0

        res_chains: Dict[int, str] = {}
        for r in self.residues_info:
            raw_cid = (r.chain_id or "").strip()
            if len(raw_cid) == 1 and raw_cid.isalnum() and raw_cid != "X":
                res_chains[r.resindex] = raw_cid
                if raw_cid in chain_letters:
                    next_letter_idx = max(next_letter_idx, chain_letters.index(raw_cid) + 1)
            elif r.category in {"protein", "nucleic"}:
                frag_id = atom_to_frag.get(r.atom_indices[0], -1) if r.atom_indices else -1
                key = (r.chain_id, r.segid, frag_id)
                if key not in poly_chain_map:
                    ch = chain_letters[next_letter_idx % len(chain_letters)]
                    next_letter_idx += 1
                    poly_chain_map[key] = ch
                res_chains[r.resindex] = poly_chain_map[key]
            elif r.category == "ligand":
                res_chains[r.resindex] = "L"
            elif r.category == "ion":
                res_chains[r.resindex] = "I"
            elif r.category == "solvent":
                res_chains[r.resindex] = "W"
            else:
                res_chains[r.resindex] = "Z"

        rec_types: List[str] = []
        chain_ids: List[str] = []
        elements: List[str] = []
        for g_idx in export_indices:
            ai = self.atoms_info[int(g_idx)]
            r_info = self.residues_info[ai.resindex]
            rec_types.append("ATOM  " if r_info.category in {"protein", "nucleic"} else "HETATM")
            chain_ids.append(res_chains.get(ai.resindex, "A"))
            el = ai.element.strip()
            if len(el) >= 2:
                el = el[0].upper() + el[1].lower()
            else:
                el = el.upper() or "C"
            elements.append(el[:2])
        return rec_types, chain_ids, elements

    @staticmethod
    def _format_pdb_atom_name(name: str, elem: str) -> str:
        nm = name.strip()[:4]
        if len(nm) == 4:
            return nm
        if len(elem.strip()) == 2 and nm.upper().startswith(elem.strip().upper()):
            return f"{nm:<4}"
        return f" {nm:<3}"

    def _write_clean_pdb(
        self,
        target: Path,
        export_indices: np.ndarray,
        frames: np.ndarray,
        center_solute: bool = True,
    ) -> int:
        """Write chemically accurate, PBC-whole & centered PDB with elements, chainIDs, HETATM, TER, and CONECT."""
        rec_types, chain_ids, elements = self._build_pdb_atom_metadata(export_indices)
        multiframe = len(frames) > 1

        # Build local bond lookup for CONECT on non-polymer ligands/heteroatoms (<= 250 atoms)
        g_to_serial = {int(g): idx + 1 for idx, g in enumerate(export_indices)}
        raw_bonds = (
            [(int(b[0]), int(b[1])) for b in self.universe.bonds.to_indices()]
            if self._has_bonds
            else self._infer_solute_bonds_pbc()
        )
        lig_set = {
            int(g)
            for g in export_indices
            if self.residues_info[self.atoms_info[int(g)].resindex].category == "ligand"
        }
        conect_map: Dict[int, List[int]] = {}
        if 0 < len(lig_set) <= 250:
            for u, v in raw_bonds:
                if u in lig_set and v in lig_set and u in g_to_serial and v in g_to_serial:
                    su, sv = g_to_serial[u], g_to_serial[v]
                    conect_map.setdefault(su, []).append(sv)
                    conect_map.setdefault(sv, []).append(su)

        solute_mask = np.asarray(
            [self.residues_info[self.atoms_info[int(g)].resindex].category != "solvent" for g in export_indices],
            dtype=bool,
        )
        all_solute = np.concatenate(self._unwrap_fragments) if self._unwrap_fragments else np.array([], dtype=np.int32)

        with open(target, "w", encoding="utf-8") as fh:
            fh.write("REMARK   Generated by MD-GPU Workbench (PBC-whole, complex-assembled)\n")
            for model_num, f_idx in enumerate(frames, start=1):
                ts = self.universe.trajectory[int(f_idx)]
                self._unwrap_frame_if_needed(assemble_complex=True)
                dims = ts.dimensions
                has_box = dims is not None and len(dims) >= 6 and np.all(dims[:3] > 1e-3)
                pos_all = self.universe.atoms.positions.copy()

                if center_solute and self.unwrap_pbc and has_box:
                    if self.pbc_type == "orthorhombic":
                        box = dims[:3].astype(np.float64)
                        box_center = 0.5 * box
                    else:
                        H = np.asarray(triclinic_vectors(dims), dtype=np.float64)
                        box_center = 0.5 * (H[0] + H[1] + H[2])

                    if len(all_solute) > 0:
                        sol_cog = np.mean(pos_all[all_solute].astype(np.float64), axis=0)
                    elif np.any(solute_mask):
                        sol_cog = np.mean(pos_all[export_indices[solute_mask]].astype(np.float64), axis=0)
                    else:
                        sol_cog = np.mean(pos_all[export_indices].astype(np.float64), axis=0)

                    shift = box_center - sol_cog
                    pos_all = (pos_all.astype(np.float64) + shift[None, :]).astype(np.float32)

                    # Wrap solvent molecules into the primary cell around centered solute
                    solvent_idx = [
                        ai
                        for r in self.residues_info
                        if r.category == "solvent"
                        for ai in r.atom_indices
                    ]
                    if solvent_idx:
                        solv_arr = np.asarray(solvent_idx, dtype=np.int32)
                        if self.pbc_type == "orthorhombic":
                            box32 = dims[:3].astype(np.float32)
                            pos_all[solv_arr] = np.mod(pos_all[solv_arr], box32)
                        else:
                            H = np.asarray(triclinic_vectors(dims), dtype=np.float64)
                            H_inv = np.linalg.inv(H)
                            s = pos_all[solv_arr].astype(np.float64) @ H_inv
                            s -= np.floor(s)
                            pos_all[solv_arr] = (s @ H).astype(np.float32)

                if has_box and (model_num == 1):
                    fh.write(
                        f"CRYST1{float(dims[0]):9.3f}{float(dims[1]):9.3f}{float(dims[2]):9.3f}"
                        f"{float(dims[3]):7.2f}{float(dims[4]):7.2f}{float(dims[5]):7.2f} P 1           1\n"
                    )
                if multiframe:
                    fh.write(f"MODEL     {model_num:4d}\n")

                coords = pos_all[export_indices]
                prev_chain = None
                prev_rectype = None
                prev_res_info = None
                for k, g_idx in enumerate(export_indices):
                    ai = self.atoms_info[int(g_idx)]
                    rt = rec_types[k]
                    cid = chain_ids[k]
                    el = elements[k]
                    if prev_chain is not None and (
                        (prev_rectype == "ATOM  " and rt != "ATOM  ")
                        or (prev_rectype == "ATOM  " and cid != prev_chain)
                    ):
                        ter_ser = (k + 1) % 100000
                        ter_res = prev_res_info
                        ter_resid = int(ter_res.resid) % 10000
                        fh.write(f"TER   {ter_ser:5d}      {ter_res.resname[:3]:>3} {prev_chain:1s}{ter_resid:4d}\n")

                    serial = (k + 1) % 100000
                    aname = self._format_pdb_atom_name(ai.name, el)
                    raw_rn = ai.resname.strip()
                    res4 = f"{raw_rn[:4]:<4s}" if len(raw_rn) >= 4 else f"{raw_rn:>3s} "
                    resid = int(ai.resid) % 10000
                    x, y, z = float(coords[k, 0]), float(coords[k, 1]), float(coords[k, 2])
                    fh.write(
                        f"{rt}{serial:5d} {aname:4s} {res4:4s}{cid:1s}{resid:4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}  \n"
                    )
                    prev_chain = cid
                    prev_rectype = rt
                    prev_res_info = self.residues_info[ai.resindex]

                if prev_rectype == "ATOM  " and prev_res_info is not None:
                    ter_ser = (len(export_indices) + 1) % 100000
                    ter_resid = int(prev_res_info.resid) % 10000
                    fh.write(f"TER   {ter_ser:5d}      {prev_res_info.resname[:3]:>3} {prev_chain:1s}{ter_resid:4d}\n")

                if multiframe:
                    fh.write("ENDMDL\n")

            if conect_map and not multiframe:
                for su in sorted(conect_map.keys()):
                    nbrs = sorted(set(conect_map[su]))
                    for off in range(0, len(nbrs), 4):
                        chunk = nbrs[off : off + 4]
                        fh.write("CONECT" + f"{su:5d}" + "".join(f"{nb:5d}" for nb in chunk) + "\n")
            fh.write("END\n")
        return int(len(frames))

    def export_frames(
        self,
        out_path: str,
        atom_indices: Optional[Sequence[int]] = None,
        start: int = 0,
        stop: Optional[int] = None,
        stride: int = 1,
    ) -> int:
        """
        Export a single frame or frame duration (.pdb, .gro, .xtc, .dcd) with PBC
        unwrapping and complex assembly applied when enabled. Returns the number of frames written.
        """
        frames = self.frame_slice_indices(start, stop, stride)
        if len(frames) == 0:
            raise ValueError("Selected frame / duration contains 0 frames.")

        target = Path(out_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        export_idx = (
            np.arange(self.n_atoms, dtype=np.int32)
            if atom_indices is None or len(atom_indices) == 0
            else np.asarray(atom_indices, dtype=np.int32)
        )
        ag = self.universe.atoms[export_idx]

        ext = target.suffix.lower()
        if ext == ".pdb":
            return self._write_clean_pdb(target, export_idx, frames, center_solute=True)

        if len(frames) == 1 and ext == ".gro":
            self.universe.trajectory[int(frames[0])]
            self._unwrap_frame_if_needed(assemble_complex=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ag.write(str(target))
            return 1

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with mda.Writer(str(target), n_atoms=ag.n_atoms) as writer:
                for f_idx in frames:
                    self.universe.trajectory[int(f_idx)]
                    self._unwrap_frame_if_needed(assemble_complex=True)
                    writer.write(ag)
        return int(len(frames))

    def _unwrap_frame_if_needed(self, assemble_complex: bool = True) -> None:
        """Fast, crash-proof NumPy BFS fragment unwrapping and complex assembly across PBC."""
        if not (self.unwrap_pbc and self.has_pbc):
            return
        dims = self.universe.trajectory.ts.dimensions
        if dims is None or len(dims) < 6 or np.any(dims[:3] <= 1e-3):
            return

        pos = self.universe.trajectory.ts.positions
        is_ortho = bool(np.allclose(dims[3:6], [90.0, 90.0, 90.0], atol=1e-2))

        # Step 1: Intra-molecular BFS unwrapping (any stretched bond >= 4.5 A triggers unwrap)
        if len(self._unwrap_levels) > 0 and len(self._unwrap_bonds_u) > 0:
            bond_diffs = pos[self._unwrap_bonds_v] - pos[self._unwrap_bonds_u]
            if float(np.max(np.abs(bond_diffs))) >= 4.5:
                if is_ortho:
                    box = dims[:3].astype(np.float32)
                    for parents, children in self._unwrap_levels:
                        dr = pos[children] - pos[parents]
                        dr -= box * np.rint(dr / box)
                        pos[children] = pos[parents] + dr
                else:
                    H = np.asarray(triclinic_vectors(dims), dtype=np.float64)
                    H_inv = np.linalg.inv(H)
                    shifts = np.array(
                        [(ix, iy, iz) for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
                        dtype=np.float64,
                    )
                    shift_vecs = shifts @ H
                    for parents, children in self._unwrap_levels:
                        dr = (pos[children] - pos[parents]).astype(np.float64)
                        s = dr @ H_inv
                        s -= np.rint(s)
                        dr_w = s @ H
                        # 27-image MIC safeguard for skewed triclinic / dodecahedron boxes
                        bad = np.sum(dr_w * dr_w, axis=1) > (4.5 * 4.5)
                        if np.any(bad):
                            cand = dr_w[bad][:, None, :] + shift_vecs[None, :, :]
                            best_k = np.argmin(np.sum(cand * cand, axis=-1), axis=1)
                            dr_w[bad] = cand[np.arange(len(best_k)), best_k]
                        pos[children] = pos[parents] + dr_w.astype(np.float32)

        # Step 2: Inter-fragment complex assembly (multi-chain proteins, protein + ligand)
        if not assemble_complex or len(self._unwrap_fragments) <= 1:
            return

        anchor = self._unwrap_fragments[0]
        anchor_pos = pos[anchor].astype(np.float64)
        anchor_com = np.mean(anchor_pos, axis=0)
        min_box = float(np.min(dims[:3]))

        if is_ortho:
            box64 = dims[:3].astype(np.float64)
            H = np.diag(box64)
            H_inv = np.diag(1.0 / box64)
        else:
            H = np.asarray(triclinic_vectors(dims), dtype=np.float64)
            H_inv = np.linalg.inv(H)

        shifts = None
        shift_vecs = None
        cluster_sub = anchor_pos[:: max(1, len(anchor_pos) // 256)]

        for frag in self._unwrap_fragments[1:]:
            frag_pos = pos[frag].astype(np.float64)
            frag_com = np.mean(frag_pos, axis=0)
            diff_com = frag_com - anchor_com
            s_com = diff_com @ H_inv
            n_shift = -np.rint(s_com)
            shift_vec = n_shift @ H
            com_mic = diff_com + shift_vec

            # If fragment is large or near box half-width from anchor COM, refine via 27-image min distance to growing cluster
            if (len(frag_pos) > 1 or len(anchor_pos) > 10) and float(np.linalg.norm(com_mic)) > 0.25 * min_box:
                if shifts is None:
                    shifts = np.array(
                        [(ix, iy, iz) for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
                        dtype=np.float64,
                    )
                    shift_vecs = shifts @ H
                frag_sub = frag_pos[:: max(1, len(frag_pos) // 32)]
                base_frag = frag_sub + shift_vec[None, :]
                best_d2 = float("inf")
                best_extra = np.zeros(3, dtype=np.float64)
                for sv in shift_vecs:  # type: ignore[union-attr]
                    cand = base_frag + sv[None, :]
                    d2 = np.sum((cand[:, None, :] - cluster_sub[None, :, :]) ** 2, axis=-1)
                    md2 = float(np.min(d2))
                    if md2 < best_d2:
                        best_d2 = md2
                        best_extra = sv
                if best_d2 <= 144.0:  # within 12 A contact interface
                    shift_vec = shift_vec + best_extra

            if float(np.max(np.abs(shift_vec))) > 1e-4:
                placed = frag_pos + shift_vec[None, :]
                pos[frag] = placed.astype(np.float32)
            else:
                placed = frag_pos

            # Grow cluster subsample with contacting protein/nucleic chains so downstream ligands align to their bound chain
            if len(frag) > 10:
                cluster_sub = np.vstack([cluster_sub, placed[:: max(1, len(placed) // 64)]])

    def iter_coord_chunks(
        self,
        atom_indices: Optional[Sequence[int]] = None,
        start: int = 0,
        stop: Optional[int] = None,
        stride: int = 1,
        chunk_size: int = 500,
        assemble_complex: bool = True,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
        """
        Stream trajectory frames in bounded chunks.

        Yields:
            frame_indices: (B,) int64
            times_ps: (B,) float64
            coords_angstrom: (B, N_sel, 3) float32
            dimensions: (B, 6) float64 or None if no PBC
        """
        frames = self.frame_slice_indices(start, stop, stride)
        if len(frames) == 0:
            return

        sel_idx = None if atom_indices is None else np.asarray(atom_indices, dtype=np.int64)
        n_sel = self.n_atoms if sel_idx is None else len(sel_idx)

        for offset in range(0, len(frames), max(1, int(chunk_size))):
            batch_frames = frames[offset : offset + chunk_size]
            bsz = len(batch_frames)
            coords = np.empty((bsz, n_sel, 3), dtype=np.float32)
            times = np.empty(bsz, dtype=np.float64)
            dims = np.empty((bsz, 6), dtype=np.float64) if self.has_pbc else None

            for k, f_idx in enumerate(batch_frames):
                ts = self.universe.trajectory[int(f_idx)]
                self._unwrap_frame_if_needed(assemble_complex=assemble_complex)
                pos = self.universe.atoms.positions
                coords[k] = pos if sel_idx is None else pos[sel_idx]
                times[k] = self.resolve_frame_time_ps(int(f_idx), float(ts.time))
                if dims is not None and ts.dimensions is not None:
                    dims[k] = np.asarray(ts.dimensions[:6], dtype=np.float64)

            yield batch_frames, times, coords, dims

    def get_mdtraj_topology(self) -> md.Topology:
        """Build an exact 1-to-1 mdtraj.Topology matching Universe atom and residue indices."""
        if self._mdtraj_topology is not None:
            return self._mdtraj_topology

        top = md.Topology()
        chain_cache: Dict[str, md.core.topology.Chain] = {}
        md_atoms: List[md.core.topology.Atom] = [None] * self.n_atoms  # type: ignore

        for r_info in self.residues_info:
            chain_key = r_info.chain_id or r_info.segid or "A"
            if chain_key not in chain_cache:
                chain_cache[chain_key] = top.add_chain(chain_id=chain_key)
            chain = chain_cache[chain_key]
            md_res = top.add_residue(
                r_info.resname,
                chain,
                resSeq=int(r_info.resid),
                segment_id=r_info.segid,
            )
            for a_idx in r_info.atom_indices:
                a_info = self.atoms_info[a_idx]
                elem = _resolve_mdtraj_element(a_info.element)
                md_a = top.add_atom(a_info.name, elem, md_res, serial=a_info.serial)
                md_atoms[a_idx] = md_a

        if self._has_bonds:
            for b in self.universe.bonds.to_indices():
                i0, i1 = int(b[0]), int(b[1])
                if 0 <= i0 < self.n_atoms and 0 <= i1 < self.n_atoms:
                    top.add_bond(md_atoms[i0], md_atoms[i1])
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                top.create_standard_bonds()

            existing_bonds = set()
            for b in top.bonds:
                i0, i1 = b[0].index, b[1].index
                existing_bonds.add((min(i0, i1), max(i0, i1)))

            for i0, i1 in self._infer_solute_bonds_pbc():
                key = (min(i0, i1), max(i0, i1))
                if key not in existing_bonds and 0 <= i0 < self.n_atoms and 0 <= i1 < self.n_atoms:
                    top.add_bond(md_atoms[i0], md_atoms[i1])
                    existing_bonds.add(key)

        self._mdtraj_topology = top
        return top

    def to_mdtraj(
        self,
        atom_indices: Optional[Sequence[int]] = None,
        start: int = 0,
        stop: Optional[int] = None,
        stride: int = 1,
    ) -> md.Trajectory:
        """
        Convert selected trajectory slice into an mdtraj.Trajectory (units converted A -> nm).
        Preserves exact topology, timestamps, and PBC cell vectors across .tpr/.psf/.dcd/.xtc.
        """
        full_top = self.get_mdtraj_topology()
        frames = self.frame_slice_indices(start, stop, stride)
        if len(frames) == 0:
            raise ValueError("Selected frame range contains 0 frames.")

        sel_idx = None if atom_indices is None else np.asarray(atom_indices, dtype=np.int32)
        if sel_idx is not None:
            sub_top = full_top.subset(sel_idx)
        else:
            sub_top = full_top

        n_sel = sub_top.n_atoms
        n_out = len(frames)
        xyz_nm = np.empty((n_out, n_sel, 3), dtype=np.float32)
        times_ps = np.empty(n_out, dtype=np.float64)
        cell_lengths = np.empty((n_out, 3), dtype=np.float32) if self.has_pbc else None
        cell_angles = np.empty((n_out, 3), dtype=np.float32) if self.has_pbc else None

        pos_cursor = 0
        for _, batch_times, batch_coords_a, batch_dims in self.iter_coord_chunks(
            atom_indices=sel_idx, start=start, stop=stop, stride=stride, chunk_size=500
        ):
            bsz = len(batch_times)
            xyz_nm[pos_cursor : pos_cursor + bsz] = batch_coords_a * np.float32(0.1)
            times_ps[pos_cursor : pos_cursor + bsz] = batch_times
            if cell_lengths is not None and cell_angles is not None and batch_dims is not None:
                cell_lengths[pos_cursor : pos_cursor + bsz] = (batch_dims[:, :3] * 0.1).astype(np.float32)
                cell_angles[pos_cursor : pos_cursor + bsz] = batch_dims[:, 3:6].astype(np.float32)
            pos_cursor += bsz

        return md.Trajectory(
            xyz=xyz_nm,
            topology=sub_top,
            time=times_ps,
            unitcell_lengths=cell_lengths,
            unitcell_angles=cell_angles,
        )
