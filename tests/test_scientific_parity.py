"""Scientific parity and accuracy tests across CUDA GPU, MDAnalysis CPU, and MDTraj (.xtc & .dcd)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import MDAnalysis as mda
from MDAnalysis.analysis import rms
from MDAnalysis.lib.distances import distance_array
import mdtraj as md
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_gpu_gui.core import cuda_engine, mda_analyses, mdtraj_analyses, script_exporter
from md_gpu_gui.core.session import TrajectorySession


def _build_synthetic_complex(tmp_path: Path, traj_ext: str, box_dims: np.ndarray):
    """
    Create a deterministic tripeptide (ALA-SER-GLY) + ligand (LIG, 4 atoms)
    trajectory with rigid receptor motion + ligand drift + H-bond + NMR J3/phi/psi geometry.
    """
    # Res 0 ALA: N, CA, C, O, CB (5)
    # Res 1 SER: N, H, CA, HA, C, O, CB, OG, HG1 (9)
    # Res 2 GLY: N, H, CA, C, O (5)
    # Res 3 LIG: O1, H1, C1, C2 (4)
    n_atoms = 23
    n_frames = 12
    atom_resindex = [0]*5 + [1]*9 + [2]*5 + [3]*4
    u = mda.Universe.empty(
        n_atoms,
        n_residues=4,
        n_segments=2,
        atom_resindex=atom_resindex,
        residue_segindex=[0, 0, 0, 1],
        trajectory=True,
    )
    names = [
        "N", "CA", "C", "O", "CB",
        "N", "H", "CA", "HA", "C", "O", "CB", "OG", "HG1",
        "N", "H", "CA", "C", "O",
        "O1", "H1", "C1", "C2",
    ]
    elems = [
        "N", "C", "C", "O", "C",
        "N", "H", "C", "H", "C", "O", "C", "O", "H",
        "N", "H", "C", "C", "O",
        "O", "H", "C", "C",
    ]
    masses = [1.0 if e == "H" else (14.0 if e == "N" else (16.0 if e == "O" else 12.0)) for e in elems]
    u.add_TopologyAttr("name", names)
    u.add_TopologyAttr("type", elems)
    u.add_TopologyAttr("element", elems)
    u.add_TopologyAttr("resname", ["ALA", "SER", "GLY", "LIG"])
    u.add_TopologyAttr("resid", [1, 2, 3, 101])
    u.add_TopologyAttr("chainID", ["A"] * 19 + ["L"] * 4)
    u.add_TopologyAttr("segid", ["PROA", "LIG"])
    u.add_TopologyAttr("masses", masses)

    base = np.array([
        [0.0, 0.0, 0.0],    # ALA N
        [1.4, 0.0, 0.0],    # ALA CA
        [2.4, 1.1, 0.0],    # ALA C
        [2.2, 2.3, 0.0],    # ALA O
        [1.9, -1.2, 0.8],   # ALA CB
        [3.6, 0.6, 0.0],    # SER N
        [3.6, -0.4, 0.0],   # SER H
        [4.8, 1.5, 0.0],    # SER CA
        [4.8, 1.5, -1.1],   # SER HA
        [6.0, 0.7, 0.0],    # SER C
        [6.2, -0.5, 0.0],   # SER O
        [4.8, 2.4, 0.2],    # SER CB
        [4.8, 3.3, 0.7],    # SER OG
        [4.8, 4.1, 1.2],    # SER HG1
        [7.1, 1.4, 0.0],    # GLY N
        [7.1, 2.4, 0.0],    # GLY H
        [8.4, 0.8, 0.0],    # GLY CA
        [9.6, 1.6, 0.0],    # GLY C
        [9.6, 2.8, 0.0],    # GLY O
        [4.8, 5.6, 2.1],    # LIG O1 (~2.6 A from SER OG)
        [5.3, 6.2, 2.7],    # LIG H1
        [3.6, 5.9, 2.4],    # LIG C1
        [2.8, 6.8, 3.1],    # LIG C2
    ], dtype=np.float32) + np.array([15.0, 15.0, 15.0], dtype=np.float32)

    top_pdb = tmp_path / "complex.pdb"
    u.atoms.positions = base
    u.trajectory.ts.dimensions = box_dims
    u.atoms.write(str(top_pdb))

    traj_path = tmp_path / f"traj{traj_ext}"
    rng = np.random.default_rng(42)
    with mda.Writer(str(traj_path), n_atoms=n_atoms) as writer:
        for f in range(n_frames):
            theta = 0.25 * f
            rot = np.array([
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta),  np.cos(theta), 0.0],
                [0.0,            0.0,           1.0],
            ], dtype=np.float32)
            shift = np.array([0.5 * f, -0.3 * f, 0.2 * f], dtype=np.float32)
            coords = (base @ rot.T) + shift
            coords[:19] += rng.normal(0.0, 0.08, size=(19, 3)).astype(np.float32)
            coords[19:] += np.array([0.12 * f, 0.05 * f, 0.0], dtype=np.float32)
            u.atoms.positions = coords
            u.trajectory.ts.dimensions = box_dims
            u.trajectory.ts.time = f * 10.0
            writer.write(u.atoms)

    return top_pdb, traj_path


def test_cuda_available():
    info = cuda_engine.get_cuda_info()
    assert info.available, f"Expected CUDA GPU to be available, got: {info.error}"


@pytest.mark.parametrize("pbc_type,box_dims", [
    ("orthorhombic", np.array([40.0, 42.0, 45.0, 90.0, 90.0, 90.0], dtype=np.float32)),
    ("triclinic", np.array([40.0, 40.0, 40.0, 60.0, 60.0, 90.0], dtype=np.float32)),
])
def test_pbc_pairwise_distance_cuda_vs_mda_cpu(pbc_type, box_dims):
    rng = np.random.default_rng(123)
    B, Na, Nb = 6, 15, 30
    coords_a = rng.uniform(-10.0, 55.0, size=(B, Na, 3)).astype(np.float32)
    coords_b = rng.uniform(-10.0, 55.0, size=(B, Nb, 3)).astype(np.float32)
    dims = np.tile(box_dims, (B, 1)).astype(np.float64)

    d_cuda = cuda_engine.pairwise_pbc_distances_batch(coords_a, coords_b, dims, pbc_type, use_cuda=True)
    d_cpu = cuda_engine.pairwise_pbc_distances_batch(coords_a, coords_b, dims, pbc_type, use_cuda=False)
    np.testing.assert_allclose(d_cuda, d_cpu, atol=1e-6)

    for b in range(B):
        d_mda = distance_array(coords_a[b], coords_b[b], box=box_dims)
        np.testing.assert_allclose(d_cuda[b], d_mda, atol=1e-4)


@pytest.mark.parametrize("traj_ext", [".xtc", ".dcd"])
def test_end_to_end_xtc_and_dcd_parity(tmp_path: Path, traj_ext: str):
    box = np.array([50.0, 50.0, 50.0, 90.0, 90.0, 90.0], dtype=np.float32)
    top_pdb, traj_path = _build_synthetic_complex(tmp_path, traj_ext, box)

    dt_ovr = 10.0 if traj_ext == ".dcd" else None
    sess = TrajectorySession(str(top_pdb), str(traj_path), dt_override_ps=dt_ovr, unwrap_pbc=False)

    ligs = sess.get_residues_by_category(["ligand"])
    prot = sess.get_residues_by_category(["protein"])
    assert len(ligs) == 1 and ligs[0].resname == "LIG"
    assert len(prot) == 3

    rec_fit_idx = sess.select_indices("protein and name N CA C")
    lig_heavy_idx = ligs[0].heavy_atom_indices
    rec_heavy_idx = sess.get_atoms_for_residues([r.resindex for r in prot], heavy_only=True)

    # 1. Receptor-fitted ligand RMSD: CUDA vs CPU vs MDAnalysis reference
    res_cuda = cuda_engine.compute_rmsd_trajectory(sess, rec_fit_idx, lig_heavy_idx, backend_mode="cuda")
    res_cpu = cuda_engine.compute_rmsd_trajectory(sess, rec_fit_idx, lig_heavy_idx, backend_mode="cpu")
    np.testing.assert_allclose(res_cuda["rmsd_A"], res_cpu["rmsd_A"], atol=1e-5)

    u_ref = mda.Universe(str(top_pdb), str(traj_path))
    R = rms.RMSD(u_ref, u_ref, select="protein and name N CA C", groupselections=["resname LIG and not name H*"]).run()
    np.testing.assert_allclose(res_cuda["rmsd_A"], R.results.rmsd[:, 3], atol=1e-4)

    # 2. Per-residue RMSF parity (CUDA vs CPU)
    rmsf_cuda = cuda_engine.compute_rmsf_per_residue(sess, rec_fit_idx, rec_fit_idx, ref_mode="mean", backend_mode="cuda")
    rmsf_cpu = cuda_engine.compute_rmsf_per_residue(sess, rec_fit_idx, rec_fit_idx, ref_mode="mean", backend_mode="cpu")
    np.testing.assert_allclose(rmsf_cuda["res_rmsf_A"], rmsf_cpu["res_rmsf_A"], atol=1e-5)

    # 2b. Radius of Gyration parity (CUDA vs CPU vs MDAnalysis)
    rg_cuda = cuda_engine.compute_radius_of_gyration(sess, rec_heavy_idx, mass_weighted=True, backend_mode="cuda")
    rg_cpu = cuda_engine.compute_radius_of_gyration(sess, rec_heavy_idx, mass_weighted=True, backend_mode="cpu")
    np.testing.assert_allclose(rg_cuda["rg_A"], rg_cpu["rg_A"], atol=1e-5)
    mda_rg = []
    rec_ag_ref = u_ref.atoms[rec_heavy_idx]
    for ts in u_ref.trajectory:
        mda_rg.append(rec_ag_ref.radius_of_gyration())
    np.testing.assert_allclose(rg_cpu["rg_A"], mda_rg, atol=1e-4)

    # 3. Ligand-atom <-> residue contacts (CUDA vs CPU)
    c_cuda = cuda_engine.compute_ligand_atom_residue_contacts(sess, lig_heavy_idx, rec_heavy_idx, cutoff_A=4.0, backend_mode="cuda")
    c_cpu = cuda_engine.compute_ligand_atom_residue_contacts(sess, lig_heavy_idx, rec_heavy_idx, cutoff_A=4.0, backend_mode="cpu")
    np.testing.assert_allclose(c_cuda["contact_freq_atom_res"], c_cpu["contact_freq_atom_res"], atol=1e-7)
    np.testing.assert_allclose(c_cuda["res_min_dist_A"], c_cpu["res_min_dist_A"], atol=1e-5)
    assert c_cuda["res_contact_freq"][1] > 0.5  # SER contacts LIG

    # 4. Pairwise min distance (CUDA vs CPU)
    o1_idx = [ligs[0].atom_indices[0]]
    d_cuda = cuda_engine.compute_pair_distance_timeseries(sess, o1_idx, prot[1].heavy_atom_indices, mode="min", backend_mode="cuda")
    d_cpu = cuda_engine.compute_pair_distance_timeseries(sess, o1_idx, prot[1].heavy_atom_indices, mode="min", backend_mode="cpu")
    np.testing.assert_allclose(d_cuda["distance_A"], d_cpu["distance_A"], atol=1e-5)

    # 5. MDAnalysis H-bonds & MDTraj Baker-Hubbard / Wernet-Nilsson H-bonds
    hb_mda = mda_analyses.compute_hbonds_between(sess, ligs[0].atom_indices, prot[1].atom_indices, d_a_cutoff_A=3.5, angle_cutoff_deg=130.0)
    assert hb_mda["counts"][0] >= 1

    hb_bh = mdtraj_analyses.compute_mdtraj_hbonds(sess, ligs[0].atom_indices, prot[1].atom_indices, method="baker_hubbard", freq_cutoff=0.05, distance_cutoff_A=2.5, angle_cutoff_deg=120.0)
    assert hb_bh["counts"][0] >= 1

    hb_wn = mdtraj_analyses.compute_mdtraj_hbonds(sess, ligs[0].atom_indices, prot[1].atom_indices, method="wernet_nilsson", freq_cutoff=0.0)
    assert len(hb_wn["counts"]) == 12

    # 6. MDTraj SASA & delta-SASA parity
    sasa_res = mdtraj_analyses.compute_sasa_and_burial(sess, rec_heavy_idx, ligand_indices=lig_heavy_idx)
    assert np.all(sasa_res["buried_interface_A2"] > 0.0)
    traj_md = sess.to_mdtraj(atom_indices=np.concatenate([rec_heavy_idx, lig_heavy_idx]))
    direct_sasa_A2 = np.sum(md.shrake_rupley(traj_md, mode="atom") * 100.0, axis=1)
    np.testing.assert_allclose(sasa_res["total_sasa_A2"], direct_sasa_A2, atol=1e-3)

    # 7. DCCM, Pairwise RMSD + GROMOS clustering, and PCA/FEL parity (CUDA vs CPU vs Independent Reference)
    dccm_cuda = cuda_engine.compute_dccm(sess, rec_fit_idx, rec_fit_idx, backend_mode="cuda")
    dccm_cpu = cuda_engine.compute_dccm(sess, rec_fit_idx, rec_fit_idx, backend_mode="cpu")
    np.testing.assert_allclose(dccm_cuda["dccm"], dccm_cpu["dccm"], atol=1e-5)
    np.testing.assert_allclose(dccm_cpu["dccm"], dccm_cpu["dccm"].T, atol=1e-7)
    np.testing.assert_allclose(np.diag(dccm_cuda["dccm"]), 1.0, atol=1e-6)

    pw_cuda = cuda_engine.compute_pairwise_rmsd_matrix(sess, lig_heavy_idx, backend_mode="cuda")
    pw_cpu = cuda_engine.compute_pairwise_rmsd_matrix(sess, lig_heavy_idx, backend_mode="cpu")
    np.testing.assert_allclose(pw_cuda["rmsd_matrix_A"], pw_cpu["rmsd_matrix_A"], atol=1e-5)
    np.testing.assert_allclose(np.diag(pw_cuda["rmsd_matrix_A"]), 0.0, atol=1e-7)
    # Verify exact Kabsch all-to-all parity against MDAnalysis rms.rmsd
    lig_idx_arr = np.asarray(lig_heavy_idx, dtype=np.int32)
    lig_coords_ref = np.array([u_ref.atoms[lig_idx_arr].positions.copy() for _ in u_ref.trajectory], dtype=np.float64)
    for ii in range(0, len(lig_coords_ref), 3):
        for jj in range(ii, len(lig_coords_ref), 3):
            ref_d = rms.rmsd(lig_coords_ref[ii], lig_coords_ref[jj], center=True, superposition=True)
            assert abs(pw_cpu["rmsd_matrix_A"][ii, jj] - ref_d) < 1e-4

    clusters = cuda_engine.cluster_pairwise_rmsd_gromos(pw_cuda["rmsd_matrix_A"], pw_cuda["times_ps"], cutoff_A=1.0)
    assert sum(c["size_frames"] for c in clusters["clusters"]) == 12

    pca_cuda = cuda_engine.compute_pca_and_fel(sess, rec_fit_idx, rec_fit_idx, backend_mode="cuda")
    pca_cpu = cuda_engine.compute_pca_and_fel(sess, rec_fit_idx, rec_fit_idx, backend_mode="cpu")
    np.testing.assert_allclose(pca_cuda["explained_variance_ratio"], pca_cpu["explained_variance_ratio"], atol=1e-5)
    np.testing.assert_allclose(np.abs(pca_cuda["projections"]), np.abs(pca_cpu["projections"]), atol=1e-4)
    # Cross-check PCA variance ratio against scikit-learn PCA on aligned frames
    from sklearn.decomposition import PCA as SklearnPCA
    fit_idx_arr = np.asarray(rec_fit_idx, dtype=np.int32)
    aligned_ref = []
    ref0_fit = u_ref.trajectory[0] and u_ref.atoms[fit_idx_arr].positions.copy().astype(np.float64)
    for ts in u_ref.trajectory:
        cur = u_ref.atoms[fit_idx_arr].positions.copy().astype(np.float64)
        aligned_ref.append(
            cuda_engine._kabsch_align_batch_xp(np, cur[None, :, :], ref0_fit, np.ones(len(fit_idx_arr)), cur[None, :, :])[0].ravel()
        )
    sk_pca = SklearnPCA(n_components=3).fit(np.vstack(aligned_ref))
    np.testing.assert_allclose(pca_cpu["explained_variance_ratio"], sk_pca.explained_variance_ratio_, atol=1e-4)

    # 8. Complete MDTraj suite: DSSP, Dihedrals, Ramachandran, NMR J3, Residue Contacts, Neighbors, Shape, LP-RMSD, DRID, Density, Custom Geometry
    dssp_res = mdtraj_analyses.compute_dssp_per_residue(sess, [r.resindex for r in prot])
    assert dssp_res["dssp_codes"].shape == (12, 3)

    dihed_res = mdtraj_analyses.compute_residue_dihedrals(sess, [prot[1].resindex], angle_type="chi1")
    assert dihed_res["angles_deg"].shape == (12, 1)

    rama = mdtraj_analyses.compute_ramachandran(sess, [prot[1].resindex])
    assert len(rama["phi_deg"]) == 12 and len(rama["psi_deg"]) == 12
    assert abs((rama["favoured_pct"] + rama["allowed_pct"] + rama["outlier_pct"]) - 100.0) < 1e-6
    assert len(rama["per_residue_summary"]) == 1

    # Verify reference region classifier: alpha-helix (-60, -45) -> Favoured; (0, 0) -> Outlier
    reg_test, _ = mdtraj_analyses.classify_ramachandran_points(np.array([-60.0, 0.0]), np.array([-45.0, 0.0]))
    assert reg_test[0] == "Favoured" and reg_test[1] == "Outlier"

    j3 = mdtraj_analyses.compute_nmr_j3_couplings(sess, [prot[1].resindex], coupling_type="HN_HA")
    assert j3["j_matrix_Hz"].shape == (12, 1)

    rc = mdtraj_analyses.compute_mdtraj_residue_contacts(sess, [r.resindex for r in prot] + [ligs[0].resindex], scheme="closest-heavy", cutoff_A=4.5)
    assert rc["contact_freq_matrix"].shape == (4, 4)

    nbrs = mdtraj_analyses.compute_mdtraj_neighbors_count(sess, lig_heavy_idx, rec_heavy_idx, cutoff_A=4.5)
    assert len(nbrs["neighbor_counts"]) == 12 and nbrs["mean_count"] >= 1.0

    shape = mdtraj_analyses.compute_shape_descriptors(sess, rec_heavy_idx)
    assert len(shape["rg_A"]) == 12 and np.all(shape["anisotropy_kappa2"] >= 0.0)

    lp = mdtraj_analyses.compute_lprmsd_symmetry(sess, lig_heavy_idx)
    assert len(lp["lprmsd_A"]) == 12 and np.all(lp["lprmsd_A"] < 5e-3)  # rigid ligand RMSD to frame 0 ~ 0

    drid = mdtraj_analyses.compute_mdtraj_drid(sess, rec_heavy_idx)
    assert drid["drid_vectors"].shape[0] == 12

    dens = mdtraj_analyses.compute_system_density(sess)
    assert len(dens["density_kg_m3"]) == 12 and dens["mean_kg_m3"] > 0.0

    geom_d = mdtraj_analyses.compute_custom_geometry_mdtraj(sess, [ligs[0].atom_indices[0], prot[1].atom_indices[7]])
    assert len(geom_d["values"]) == 12 and geom_d["unit"] == "Å"

    # 9. MDAnalysis RDF, Einstein MSD, and Native Contacts Q(t)
    rdf_res = mda_analyses.compute_rdf(sess, lig_heavy_idx, rec_heavy_idx, r_max_A=12.0, nbins=30)
    assert len(rdf_res["bins_A"]) == 30 and np.all(np.isfinite(rdf_res["g_r"]))

    msd_res = mda_analyses.compute_msd_diffusion(sess, lig_heavy_idx, msd_type="xyz")
    assert len(msd_res["msd_A2"]) == 12 and msd_res["msd_A2"][0] < 1e-6

    q_res = mda_analyses.compute_native_contacts_q(sess, lig_heavy_idx, rec_heavy_idx, method="soft_cut", radius_A=4.5)
    assert len(q_res["q_fraction"]) == 12 and 0.0 <= q_res["mean_q"] <= 1.0


def test_export_and_publication_plot(tmp_path: Path):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    import pandas as pd
    from md_gpu_gui.gui.plot_widget import ScientificPlotWidget

    _ = QApplication.instance() or QApplication([])
    pw = ScientificPlotWidget()
    x = np.linspace(0, 10, 20)
    pw.plot_lines("Test RMSD", "Time (ps)", "RMSD (Å)", [("Ligand", x, np.sin(x) + 1.5)])
    png_300 = tmp_path / "test_plot_300.png"
    pw.export_publication_figure(str(png_300), dpi=300, font_family="Times New Roman", font_size=11)
    assert png_300.exists() and png_300.stat().st_size > 1000

    png_1200 = tmp_path / "test_plot_1200.png"
    pw.export_publication_figure(str(png_1200), dpi=1200, font_family="Times New Roman", font_size=12)
    assert png_1200.exists() and png_1200.stat().st_size > png_300.stat().st_size

    import matplotlib.image as mpimg
    img_300 = mpimg.imread(str(png_300))
    img_1200 = mpimg.imread(str(png_1200))
    assert img_300.shape[0] == img_300.shape[1]  # exact square 1:1 format
    assert img_1200.shape[0] == img_1200.shape[1]  # exact square 1:1 format
    assert img_1200.shape[0] == img_300.shape[0] * 4
    assert img_1200.shape[1] == img_300.shape[1] * 4

    pw.plot_scatter("Ramachandran", "φ (deg)", "ψ (deg)", np.linspace(-180, 180, 20), np.linspace(-180, 180, 20))
    rama_png = tmp_path / "rama_plot.png"
    pw.export_publication_figure(str(rama_png))
    assert rama_png.exists() and rama_png.stat().st_size > 1000

    from md_gpu_gui.core import mdtraj_analyses
    reg_s, grid_s = mdtraj_analyses.classify_ramachandran_points(np.array([-60.0, -120.0, 0.0]), np.array([-45.0, 130.0, 0.0]))
    pw.plot_ramachandran("Rama Regions", np.array([-60.0, -120.0, 0.0]), np.array([-45.0, 130.0, 0.0]), reg_s, grid_s, 66.7, 0.0, 33.3)
    rama_reg_png = tmp_path / "rama_regions.png"
    pw.export_publication_figure(str(rama_reg_png), dpi=300, font_family="Times New Roman")
    assert rama_reg_png.exists() and rama_reg_png.stat().st_size > 1000

    csv_path = tmp_path / "out.csv"
    exported = script_exporter.export_table_and_metadata(
        str(csv_path),
        pd.DataFrame({"time_ps": x, "rmsd_A": np.sin(x) + 1.5}),
        {"topology_path": "complex.pdb", "trajectory_path": "traj.xtc", "task_name": "RMSD", "backend": "CUDA"},
    )
    assert Path(exported["csv"]).exists()
    assert Path(exported["json"]).exists()
    assert Path(exported["python"]).exists()

    # Verify Xmgrace .xvg and .dat exports (numeric time series & categorical residue table)
    xvg_path = tmp_path / "rmsd.xvg"
    df_ts = pd.DataFrame({"time_ps": x, "rmsd_A": np.sin(x) + 1.5})
    exp_xvg = script_exporter.export_table_and_metadata(
        str(xvg_path),
        df_ts,
        {"topology_path": "complex.pdb", "trajectory_path": "traj.xtc", "task_name": "RMSD", "backend": "CUDA"},
        title="Ligand RMSD",
        x_label="Time (ps)",
        y_label="RMSD (A)",
    )
    xvg_txt = Path(exp_xvg["data"]).read_text(encoding="utf-8")
    assert "@TYPE xy" in xvg_txt and '@ s0 legend "rmsd_A"' in xvg_txt
    loaded_xvg = np.loadtxt(exp_xvg["data"], comments=["@", "#"])
    assert loaded_xvg.shape == (20, 2)
    np.testing.assert_allclose(loaded_xvg[:, 0], x, atol=1e-5)

    # Categorical per-residue table -> .xvg & .dat
    df_res = pd.DataFrame({"residue": ["A:ALA 1 [#0]", "A:SER 2 [#1]"], "rmsf_A": [0.45, 1.12]})
    xvg_res_path = tmp_path / "rmsf.xvg"
    script_exporter.export_xvg(str(xvg_res_path), df_res, {"task_name": "RMSF"})
    loaded_res_xvg = np.loadtxt(str(xvg_res_path), comments=["@", "#"])
    assert loaded_res_xvg.shape == (2, 2)
    np.testing.assert_allclose(loaded_res_xvg[:, 1], [0.45, 1.12], atol=1e-5)

    dat_path = tmp_path / "rmsf.dat"
    exp_dat = script_exporter.export_table_and_metadata(str(dat_path), df_res, {"task_name": "RMSF"})
    dat_txt = Path(exp_dat["data"]).read_text(encoding="utf-8")
    assert "# Columns:" in dat_txt and '"A:ALA 1 [#0]"' in dat_txt


def test_qt_gui_headless_smoke(tmp_path: Path):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from md_gpu_gui.gui.main_window import MainWindow

    _ = QApplication.instance() or QApplication([])
    box = np.array([50.0, 50.0, 50.0, 90.0, 90.0, 90.0], dtype=np.float32)
    top_pdb, traj_xtc = _build_synthetic_complex(tmp_path, ".xtc", box)

    win = MainWindow()
    win.top_edit.setText(str(top_pdb))
    win.traj_edit.setText(str(traj_xtc))
    win._load_session()
    assert win.session is not None
    assert win.selection_panel.res_table.rowCount() >= 4
    assert len(win.selection_panel.group_a_indices) > 0
    assert len(win.selection_panel.group_b_indices) > 0
    win.stride_spin.setValue(3)
    assert "stride=3" in win.frame_summary_lbl.text()
    win.hb_engine_combo.setCurrentIndex(1)
    assert abs(win.hb_dist_spin.value() - 2.5) < 1e-6
    win.hb_engine_combo.setCurrentIndex(0)
    assert abs(win.hb_dist_spin.value() - 3.5) < 1e-6
    win.close()


def test_msd_pbc_unwrapping_and_fft_parity(tmp_path: Path):
    """Verify time-unwrapped PBC MSD matches exact brute-force unwrapped MSD."""
    n_atoms = 2
    n_frames = 20
    box = np.array([10.0, 10.0, 10.0, 90.0, 90.0, 90.0], dtype=np.float32)
    u = mda.Universe.empty(n_atoms, n_residues=2, atom_resindex=[0, 1], trajectory=True)
    u.add_TopologyAttr("name", ["AR", "AR"])
    u.add_TopologyAttr("element", ["Ar", "Ar"])
    u.add_TopologyAttr("resname", ["AR", "AR"])
    u.add_TopologyAttr("resid", [1, 2])
    u.add_TopologyAttr("masses", [39.95, 39.95])

    # True unwrapped ballistic + diffusive trajectory that crosses box boundaries repeatedly
    true_pos = np.zeros((n_frames, n_atoms, 3), dtype=np.float64)
    for t in range(n_frames):
        true_pos[t, 0] = [1.0 + 1.2 * t, 2.0 + 0.3 * t, 5.0]
        true_pos[t, 1] = [8.0 - 0.9 * t, 3.0, 4.0 + 0.5 * t]

    top_pdb = tmp_path / "ar.pdb"
    u.atoms.positions = true_pos[0].astype(np.float32)
    u.trajectory.ts.dimensions = box
    u.atoms.write(str(top_pdb))

    traj_xtc = tmp_path / "ar.xtc"
    with mda.Writer(str(traj_xtc), n_atoms=n_atoms) as writer:
        for t in range(n_frames):
            # Wrap into [0, 10) box
            u.atoms.positions = np.mod(true_pos[t], 10.0).astype(np.float32)
            u.trajectory.ts.dimensions = box
            u.trajectory.ts.time = float(t) * 2.0
            writer.write(u.atoms)

    sess = TrajectorySession(str(top_pdb), str(traj_xtc), unwrap_pbc=False)
    res = mda_analyses.compute_msd_diffusion(sess, [0, 1], msd_type="xyz")

    # Compute exact brute-force MSD on true unwrapped trajectory
    expected_msd = np.zeros(n_frames, dtype=np.float64)
    for m in range(1, n_frames):
        disp = true_pos[m:] - true_pos[:-m]
        expected_msd[m] = float(np.mean(np.sum(disp * disp, axis=-1)))

    np.testing.assert_allclose(res["msd_A2"], expected_msd, atol=1e-4)
    np.testing.assert_allclose(res["lag_times_ps"], np.arange(n_frames) * 2.0, atol=1e-5)


def test_stride_and_auto_cpu_fallback(tmp_path: Path):
    box = np.array([50.0, 50.0, 50.0, 90.0, 90.0, 90.0], dtype=np.float32)
    top_pdb, traj_xtc = _build_synthetic_complex(tmp_path, ".xtc", box)
    sess = TrajectorySession(str(top_pdb), str(traj_xtc), unwrap_pbc=False)
    lig_heavy = sess.get_residues_by_category(["ligand"])[0].heavy_atom_indices
    fit_idx = sess.select_indices("protein and name N CA C")

    # 1. Verify exact stride slicing (start=1, stop=11, stride=3 -> frames [1, 4, 7, 10])
    rmsd_strided = cuda_engine.compute_rmsd_trajectory(
        sess, fit_idx, lig_heavy, start=1, stop=11, stride=3, backend_mode="Auto (CUDA + CPU Fallback)"
    )
    np.testing.assert_allclose(rmsd_strided["times_ps"], [10.0, 40.0, 70.0, 100.0], atol=1e-4)

    sasa_strided = mdtraj_analyses.compute_sasa_and_burial(
        sess, fit_idx, ligand_indices=lig_heavy, start=1, stop=11, stride=3
    )
    np.testing.assert_allclose(sasa_strided["times_ps"], [10.0, 40.0, 70.0, 100.0], atol=1e-4)

    hb_strided = mda_analyses.compute_hbonds_between(
        sess, sess.get_residues_by_category(["ligand"])[0].atom_indices,
        sess.get_residues_by_category(["protein"])[1].atom_indices,
        start=1, stop=11, stride=3,
    )
    assert len(hb_strided["times_ps"]) == 4

    # 2. Verify CPU-only mode works cleanly
    rmsd_cpu = cuda_engine.compute_rmsd_trajectory(
        sess, fit_idx, lig_heavy, start=1, stop=11, stride=3, backend_mode="CPU Only"
    )
    assert "CPU" in rmsd_cpu["backend"]
    np.testing.assert_allclose(rmsd_strided["rmsd_A"], rmsd_cpu["rmsd_A"], atol=1e-5)

    # 3. Verify execute_with_cpu_fallback recovers to CPU on simulated CUDA error
    def _mock_compute(session, *, backend_mode):
        if not backend_mode.lower().startswith("cpu"):
            raise RuntimeError("Simulated CUDA OOM")
        return {"ok": True, "backend": "CPU (NumPy FP64)"}

    fb = cuda_engine.execute_with_cpu_fallback(_mock_compute, "Auto (CUDA + CPU Fallback)", sess)
    assert fb["ok"] is True and "Auto-fallback" in fb["backend"]

    with pytest.raises(RuntimeError):
        cuda_engine.execute_with_cpu_fallback(_mock_compute, "Force CUDA (GPU)", sess)


@pytest.mark.parametrize("traj_ext", [".dcd", ".xtc"])
def test_dcd_and_xtc_native_time_and_stride_equivalence(tmp_path: Path, traj_ext: str):
    """
    Verify native DCD (AKMA header dt + istart offset) and XTC timestamps are read
    accurately, and that strided runs (start=1, stop=11, stride=3) match frame-by-frame
    subsets [1, 4, 7, 10] of the full stride=1 run across CUDA, MDTraj, and MDAnalysis.
    """
    box = np.array([50.0, 50.0, 50.0, 90.0, 90.0, 90.0], dtype=np.float32)
    top_pdb, _ = _build_synthetic_complex(tmp_path, traj_ext, box)
    u_base = mda.Universe(str(top_pdb))
    n_atoms = u_base.atoms.n_atoms
    base_pos = u_base.atoms.positions.copy()

    traj_file = tmp_path / f"timed{traj_ext}"
    # Target times: t0 = 5.0 ps, dt = 2.5 ps -> [5.0, 7.5, 10.0, ..., 32.5]
    if traj_ext == ".dcd":
        writer_kwargs = {"dt": 2.5, "istart": 2, "step": 10}  # istart=2 frames -> 2*2.5 = 5.0 ps
    else:
        writer_kwargs = {}

    with mda.Writer(str(traj_file), n_atoms=n_atoms, **writer_kwargs) as writer:
        for f in range(12):
            coords = base_pos.copy()
            coords[19:] += np.array([0.15 * f, 0.0, 0.0], dtype=np.float32)
            u_base.atoms.positions = coords
            u_base.trajectory.ts.dimensions = box
            u_base.trajectory.ts.time = 5.0 + 2.5 * f
            writer.write(u_base.atoms)

    sess = TrajectorySession(str(top_pdb), str(traj_file), dt_override_ps=None, unwrap_pbc=False)
    expected_full_times = 5.0 + 2.5 * np.arange(12, dtype=np.float64)
    expected_strided_times = expected_full_times[1:11:3]  # [7.5, 15.0, 22.5, 30.0]

    fit_idx = sess.select_indices("protein and name N CA C")
    lig_heavy = sess.get_residues_by_category(["ligand"])[0].heavy_atom_indices
    lig_all = sess.get_residues_by_category(["ligand"])[0].atom_indices
    ser_all = sess.get_residues_by_category(["protein"])[1].atom_indices

    # 1. CUDA RMSD stride equivalence
    rmsd_full = cuda_engine.compute_rmsd_trajectory(sess, fit_idx, lig_heavy, stride=1, backend_mode="cuda")
    rmsd_str = cuda_engine.compute_rmsd_trajectory(sess, fit_idx, lig_heavy, start=1, stop=11, stride=3, backend_mode="cuda")
    np.testing.assert_allclose(rmsd_full["times_ps"], expected_full_times, atol=1e-4)
    np.testing.assert_allclose(rmsd_str["times_ps"], expected_strided_times, atol=1e-4)
    np.testing.assert_allclose(rmsd_str["rmsd_A"], rmsd_full["rmsd_A"][1:11:3], atol=1e-5)

    # 2. MDTraj SASA stride equivalence
    sasa_full = mdtraj_analyses.compute_sasa_and_burial(sess, fit_idx, ligand_indices=lig_heavy, stride=1)
    sasa_str = mdtraj_analyses.compute_sasa_and_burial(sess, fit_idx, ligand_indices=lig_heavy, start=1, stop=11, stride=3)
    np.testing.assert_allclose(sasa_str["times_ps"], expected_strided_times, atol=1e-4)
    np.testing.assert_allclose(sasa_str["total_sasa_A2"], sasa_full["total_sasa_A2"][1:11:3], atol=1e-3)

    # 3. MDAnalysis H-Bonds stride equivalence
    hb_full = mda_analyses.compute_hbonds_between(sess, lig_all, ser_all, d_a_cutoff_A=3.5, angle_cutoff_deg=130.0, stride=1)
    hb_str = mda_analyses.compute_hbonds_between(sess, lig_all, ser_all, d_a_cutoff_A=3.5, angle_cutoff_deg=130.0, start=1, stop=11, stride=3)
    np.testing.assert_allclose(hb_str["times_ps"], expected_strided_times, atol=1e-4)
    np.testing.assert_array_equal(hb_str["counts"], hb_full["counts"][1:11:3])

    # 4. MDAnalysis Native Contacts Q(t) stride equivalence (with t0 != 0)
    q_full = mda_analyses.compute_native_contacts_q(sess, lig_all, ser_all, radius_A=4.5, stride=1)
    q_str = mda_analyses.compute_native_contacts_q(sess, lig_all, ser_all, radius_A=4.5, start=1, stop=11, stride=3)
    np.testing.assert_allclose(q_full["times_ps"], expected_full_times, atol=1e-4)
    np.testing.assert_allclose(q_str["times_ps"], expected_strided_times, atol=1e-4)
    np.testing.assert_allclose(q_str["q_fraction"], q_full["q_fraction"][1:11:3], atol=1e-6)

    # 5. Live dt override check
    sess.set_dt_override(10.0)
    rmsd_ovr = cuda_engine.compute_rmsd_trajectory(sess, fit_idx, lig_heavy, start=1, stop=11, stride=3, backend_mode="cpu")
    np.testing.assert_allclose(rmsd_ovr["times_ps"], [10.0, 40.0, 70.0, 100.0], atol=1e-5)


def test_numpy_bfs_pbc_unwrap_broken_molecule(tmp_path: Path):
    """Verify fast NumPy BFS unwrapper restores broken molecules split across PBC."""
    n_atoms = 4
    box = np.array([30.0, 30.0, 30.0, 90.0, 90.0, 90.0], dtype=np.float32)
    u = mda.Universe.empty(n_atoms, n_residues=1, atom_resindex=[0, 0, 0, 0], trajectory=True)
    u.add_TopologyAttr("name", ["C1", "C2", "C3", "C4"])
    u.add_TopologyAttr("element", ["C", "C", "C", "C"])
    u.add_TopologyAttr("resname", ["LIG"])
    u.add_TopologyAttr("resid", [1])
    u.add_TopologyAttr("masses", [12.0] * 4)
    u.add_TopologyAttr("bonds", [(0, 1), (1, 2), (2, 3)])

    # True intact chain across x=29..33.5
    true_xyz = np.array([[28.5, 15.0, 15.0], [29.9, 15.0, 15.0], [31.3, 15.0, 15.0], [32.7, 15.0, 15.0]], dtype=np.float32)
    top_psf = tmp_path / "chain.pdb"
    u.atoms.positions = true_xyz
    u.trajectory.ts.dimensions = box
    u.atoms.write(str(top_psf))

    dcd = tmp_path / "broken.dcd"
    with mda.Writer(str(dcd), n_atoms=n_atoms) as w:
        # Frame 0: intact
        u.atoms.positions = true_xyz
        u.trajectory.ts.dimensions = box
        w.write(u.atoms)
        # Frame 1: broken across PBC (atoms 2, 3 wrapped by -30 A in x)
        broken = true_xyz.copy()
        broken[2:, 0] -= 30.0
        u.atoms.positions = broken
        u.trajectory.ts.dimensions = box
        w.write(u.atoms)

    # Inject bonds onto session universe (simulating .psf/.tpr) and rebuild unwrap plan
    sess = TrajectorySession(str(top_psf), str(dcd), unwrap_pbc=True)
    sess.universe.add_TopologyAttr("bonds", [(0, 1), (1, 2), (2, 3)])
    sess._has_bonds = True
    sess._build_unwrap_plan()

    res = cuda_engine.compute_rmsd_trajectory(sess, [0, 1, 2, 3], [0, 1, 2, 3], backend_mode="cuda")
    np.testing.assert_allclose(res["rmsd_A"], [0.0, 0.0], atol=1e-4)


def test_single_pdb_and_frame_duration_export(tmp_path: Path):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    import matplotlib.image as mpimg
    from md_gpu_gui.gui.main_window import MainWindow
    from md_gpu_gui.gui.plot_widget import ScientificPlotWidget

    box = np.array([40.0, 40.0, 40.0, 90.0, 90.0, 90.0], dtype=np.float32)
    top_pdb, traj_xtc = _build_synthetic_complex(tmp_path, ".xtc", box)

    # 1. Single-frame PDB session (no trajectory file) via GUI load + direct API
    _ = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.top_edit.setText(str(top_pdb))
    win.traj_edit.setText("")
    win._load_session()
    assert win.session is not None and win.session.n_frames == 1
    assert win._frame_args() == {"start": 0, "stop": None, "stride": 1}

    sess_pdb = win.session
    assert len(sess_pdb.get_frame_times_ps([0])) == 1

    prot = sess_pdb.get_residues_by_category(["protein"])
    ligs = sess_pdb.get_residues_by_category(["ligand"])
    rec_heavy_idx = sess_pdb.get_atoms_for_residues([r.resindex for r in prot], heavy_only=True)
    lig_heavy_idx = ligs[0].heavy_atom_indices

    sasa = mdtraj_analyses.compute_sasa_and_burial(sess_pdb, rec_heavy_idx, ligand_indices=lig_heavy_idx)
    assert len(sasa["total_sasa_A2"]) == 1 and sasa["buried_interface_A2"][0] > 0.0

    dssp = mdtraj_analyses.compute_dssp_per_residue(sess_pdb, [r.resindex for r in prot])
    assert dssp["dssp_codes"].shape == (1, 3)

    rama = mdtraj_analyses.compute_ramachandran(sess_pdb, [prot[1].resindex])
    assert len(rama["phi_deg"]) == 1 and len(rama["psi_deg"]) == 1

    contacts = cuda_engine.compute_ligand_atom_residue_contacts(
        sess_pdb, lig_heavy_idx, rec_heavy_idx, cutoff_A=4.0, backend_mode="cuda"
    )
    assert contacts["res_contact_freq"][1] == pytest.approx(1.0)

    hb = mda_analyses.compute_hbonds_between(
        sess_pdb, ligs[0].atom_indices, prot[1].atom_indices, d_a_cutoff_A=3.5, angle_cutoff_deg=130.0
    )
    assert len(hb["counts"]) == 1 and hb["counts"][0] >= 1

    dist1 = cuda_engine.compute_pair_distance_timeseries(
        sess_pdb, [ligs[0].atom_indices[0]], prot[1].heavy_atom_indices, mode="min", backend_mode="cuda"
    )
    assert len(dist1["distance_A"]) == 1 and np.isfinite(dist1["distance_A"][0])

    # Single-point plot export renders visible square PNG
    pw = ScientificPlotWidget()
    pw.plot_lines("Single Frame Distance", "Time (ps)", "Distance (Å)", [("SER 2", dist1["times_ps"], dist1["distance_A"])])
    one_pt_png = tmp_path / "single_pdb_plot.png"
    pw.export_publication_figure(str(one_pt_png), dpi=300, font_family="Times New Roman")
    assert one_pt_png.exists() and one_pt_png.stat().st_size > 1000
    img1 = mpimg.imread(str(one_pt_png))
    assert img1.shape[0] == img1.shape[1]

    # 2. MainWindow Single Frame and Time Window (ps) controls
    win.traj_edit.setText(str(traj_xtc))
    win._load_session()
    sess_traj = win.session
    assert sess_traj is not None and sess_traj.n_frames == 12

    # Single Frame mode (frame 4 -> time 40.0 ps)
    win.window_mode_combo.setCurrentIndex(1)
    win.single_frame_spin.setValue(4)
    args_single = win._frame_args()
    assert args_single == {"start": 4, "stop": 5, "stride": 1}
    d_single = cuda_engine.compute_pair_distance_timeseries(
        sess_traj, [ligs[0].atom_indices[0]], prot[1].heavy_atom_indices, mode="min", backend_mode="cpu", **args_single
    )
    assert len(d_single["times_ps"]) == 1
    np.testing.assert_allclose(d_single["times_ps"], sess_traj.get_frame_times_ps([4]), atol=1e-5)

    # Time Window (ps) mode (20.0 .. 50.0 ps -> frames 2..5 inclusive -> start=2, stop=6)
    assert sess_traj.frame_range_for_time_window(20.0, 50.0) == (2, 6)
    win.window_mode_combo.setCurrentIndex(2)
    win.t_start_spin.setValue(20.0)
    win.t_end_spin.setValue(50.0)
    win.stride_spin.setValue(1)
    args_win = win._frame_args()
    assert args_win == {"start": 2, "stop": 6, "stride": 1}
    d_win = cuda_engine.compute_pair_distance_timeseries(
        sess_traj, [ligs[0].atom_indices[0]], prot[1].heavy_atom_indices, mode="min", backend_mode="cpu", **args_win
    )
    np.testing.assert_allclose(d_win["times_ps"], [20.0, 30.0, 40.0, 50.0], atol=1e-4)

    # 3. Export single frame (.pdb full & subset) and multi-frame duration (.xtc & .dcd)
    out_pdb_full = tmp_path / "frame4_full.pdb"
    n_written = sess_traj.export_frames(str(out_pdb_full), start=4, stop=5, stride=1)
    assert n_written == 1
    u_full = mda.Universe(str(out_pdb_full))
    assert len(u_full.trajectory) == 1 and len(u_full.atoms) == 23

    out_pdb_lig = tmp_path / "frame4_lig.pdb"
    n_lig = sess_traj.export_frames(str(out_pdb_lig), atom_indices=ligs[0].atom_indices, start=4, stop=5, stride=1)
    assert n_lig == 1
    u_lig = mda.Universe(str(out_pdb_lig))
    assert len(u_lig.trajectory) == 1 and len(u_lig.atoms) == len(ligs[0].atom_indices)

    out_xtc = tmp_path / "window_2_6.xtc"
    n_xtc = sess_traj.export_frames(str(out_xtc), start=2, stop=6, stride=1)
    assert n_xtc == 4
    u_xtc = mda.Universe(str(top_pdb), str(out_xtc))
    assert len(u_xtc.trajectory) == 4

    out_dcd = tmp_path / "window_2_8_s2.dcd"
    n_dcd = sess_traj.export_frames(str(out_dcd), start=2, stop=8, stride=2)
    assert n_dcd == 3
    u_dcd = mda.Universe(str(top_pdb), str(out_dcd))
    assert len(u_dcd.trajectory) == 3

    win.close()


@pytest.mark.parametrize("box", [
    np.array([45.0, 45.0, 45.0, 90.0, 90.0, 90.0], dtype=np.float32),
    np.array([45.0, 45.0, 45.0, 60.0, 60.0, 90.0], dtype=np.float32),
])
def test_gro_xtc_pbc_complex_assembly_pdb_export_and_protein_rg(tmp_path: Path, box: np.ndarray):
    """
    Verify .gro + .xtc (no explicit bonds in topology) with a PBC-broken protein
    and a ligand jumped by a full lattice vector restores the intact complex for
    RMSD, RMSF, Protein Rg, SASA burial, and clean PDB extraction (elements, chains, HETATM, CONECT).
    """
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from MDAnalysis.lib.mdamath import triclinic_vectors
    from md_gpu_gui.gui.main_window import MainWindow

    top_pdb, _ = _build_synthetic_complex(tmp_path, ".xtc", box)
    u_ref = mda.Universe(str(top_pdb))
    base_pos = u_ref.atoms.positions.copy()

    # Write a .gro topology (no explicit bonds, no chainIDs, no elements)
    top_gro = tmp_path / "complex.gro"
    u_ref.atoms.write(str(top_gro))

    H = triclinic_vectors(box).astype(np.float32)
    # Build an .xtc where protein residues 1-2 are broken across -a1 lattice vector
    # and ligand (atoms 19..22) is shifted by (+a2 - a3) lattice vectors across PBC!
    n_frames = 10
    xtc_broken = tmp_path / "broken_complex.xtc"
    xtc_true = tmp_path / "true_complex.xtc"
    rng = np.random.default_rng(99)
    with mda.Writer(str(xtc_true), n_atoms=u_ref.atoms.n_atoms) as w_true, \
         mda.Writer(str(xtc_broken), n_atoms=u_ref.atoms.n_atoms) as w_brk:
        for f in range(n_frames):
            coords_true = base_pos.copy()
            coords_true[:19] += rng.normal(0.0, 0.05, size=(19, 3)).astype(np.float32)
            coords_true[19:] += np.array([0.05 * f, 0.0, 0.0], dtype=np.float32)
            u_ref.atoms.positions = coords_true
            u_ref.trajectory.ts.dimensions = box
            u_ref.trajectory.ts.time = f * 100.0  # 0 .. 900 ps
            w_true.write(u_ref.atoms)

            coords_brk = coords_true.copy()
            # Break peptide bond between ALA (0..4) and SER+GLY (5..18) across box lattice vector a1
            coords_brk[5:19] -= H[0]
            # Jump ligand across box lattice vectors a2 - a3
            coords_brk[19:] += (H[1] - H[2])
            u_ref.atoms.positions = coords_brk
            u_ref.trajectory.ts.dimensions = box
            u_ref.trajectory.ts.time = f * 100.0
            w_brk.write(u_ref.atoms)

    sess_true = TrajectorySession(str(top_pdb), str(xtc_true), unwrap_pbc=True)
    sess_brk = TrajectorySession(str(top_gro), str(xtc_broken), unwrap_pbc=True)

    prot_true = sess_true.get_atoms_for_residues([r.resindex for r in sess_true.get_residues_by_category(["protein"])], heavy_only=False)
    prot_brk = sess_brk.get_atoms_for_residues([r.resindex for r in sess_brk.get_residues_by_category(["protein"])], heavy_only=False)
    lig_true = sess_true.get_residues_by_category(["ligand"])[0].heavy_atom_indices
    lig_brk = sess_brk.get_residues_by_category(["ligand"])[0].heavy_atom_indices
    ca_true = sess_true.select_indices("protein and name CA")
    ca_brk = sess_brk.select_indices("protein and name CA")

    # 1. Protein Rg parity (must match true unbroken protein, NOT blow up to box half-width!)
    rg_true = cuda_engine.compute_radius_of_gyration(sess_true, prot_true, mass_weighted=True, backend_mode="cpu")
    rg_brk = cuda_engine.compute_radius_of_gyration(sess_brk, prot_brk, mass_weighted=True, backend_mode="cpu")
    np.testing.assert_allclose(rg_brk["rg_A"], rg_true["rg_A"], atol=1e-3)

    # 2. Receptor-fitted ligand RMSD parity (ligand must be assembled into pocket!)
    rmsd_true = cuda_engine.compute_rmsd_trajectory(sess_true, ca_true, lig_true, backend_mode="cpu")
    rmsd_brk = cuda_engine.compute_rmsd_trajectory(sess_brk, ca_brk, lig_brk, backend_mode="cpu")
    np.testing.assert_allclose(rmsd_brk["rmsd_A"], rmsd_true["rmsd_A"], atol=1e-3)

    # 3. Per-residue RMSF parity (mean & frame0)
    rmsf_true = cuda_engine.compute_rmsf_per_residue(sess_true, ca_true, prot_true, ref_mode="mean", backend_mode="cpu")
    rmsf_brk = cuda_engine.compute_rmsf_per_residue(sess_brk, ca_brk, prot_brk, ref_mode="mean", backend_mode="cpu")
    np.testing.assert_allclose(rmsf_brk["res_rmsf_A"], rmsf_true["res_rmsf_A"], atol=1e-3)

    # 4. SASA buried interface parity (must be > 0, matching true complex!)
    sasa_true = mdtraj_analyses.compute_sasa_and_burial(sess_true, prot_true, ligand_indices=lig_true)
    sasa_brk = mdtraj_analyses.compute_sasa_and_burial(sess_brk, prot_brk, ligand_indices=lig_brk)
    np.testing.assert_allclose(sasa_brk["buried_interface_A2"], sasa_true["buried_interface_A2"], atol=1.0)
    assert np.all(sasa_brk["buried_interface_A2"] > 10.0)

    # 5. Clean PDB frame extraction check
    out_pdb = tmp_path / "extracted_clean.pdb"
    assert sess_brk.export_frames(str(out_pdb), start=3, stop=4, stride=1) == 1
    pdb_txt = out_pdb.read_text(encoding="utf-8")
    assert "CRYST1" in pdb_txt
    assert "HETATM" in pdb_txt
    assert "TER   " in pdb_txt
    assert "CONECT" in pdb_txt
    # Elements column & non-X chains populated cleanly
    u_ext = mda.Universe(str(out_pdb))
    assert len(u_ext.atoms) == 23
    assert set(u_ext.atoms.chainIDs) != {"X"}
    assert all(e.strip() != "" for e in u_ext.atoms.elements)
    # Ligand O1 must remain close to SER OG (no 45 A PBC jump!)
    ser_og = u_ext.select_atoms("resname SER and name OG").positions[0]
    lig_o1 = u_ext.select_atoms("resname LIG and name O1").positions[0]
    assert np.linalg.norm(ser_og - lig_o1) < 4.5

    # 6. GUI Rg Protein Target selection check
    _ = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.top_edit.setText(str(top_gro))
    win.traj_edit.setText(str(xtc_broken))
    win._load_session()
    assert win.rg_target.currentText() == "Protein (All Atoms)"
    idx_prot = win._resolve_target_indices("Protein (All Atoms)")
    idx_prot_heavy = win._resolve_target_indices("Protein (Heavy Atoms)")
    idx_prot_ca = win._resolve_target_indices("Protein (Cα)")
    idx_lig = win._resolve_target_indices("Group A (Ligand/Target)")
    assert len(idx_prot) == 19 and len(idx_prot_heavy) == 15 and len(idx_prot_ca) == 3
    assert len(idx_lig) == 3  # auto-populated heavy atoms of ligand
    win.close()


def test_xtc_long_timescale_duplicate_t0_and_plot_autorange(tmp_path: Path):
    """
    Verify:
    1) An XTC with duplicate t=0 at frames 0..1 and dt=100 ps up to 5000 ps (5 ns)
       preserves real timestamps instead of falling back to 1 ps/frame.
    2) ScientificPlotWidget resets axis ranges after fixed-range plots (Ramachandran / 500 ps zoom)
       so long-timescale plots always scale to full duration.
    """
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from md_gpu_gui.gui.plot_widget import ScientificPlotWidget

    box = np.array([40.0, 40.0, 40.0, 90.0, 90.0, 90.0], dtype=np.float32)
    top_pdb, _ = _build_synthetic_complex(tmp_path, ".xtc", box)
    u = mda.Universe(str(top_pdb))
    base = u.atoms.positions.copy()

    n_frames = 51
    xtc_long = tmp_path / "long_5ns.xtc"
    # Simulate duplicate t=0 on frames 0 and 1, then 100, 200, ..., 4900 ps
    expected_times = np.array([0.0, 0.0] + [100.0 * k for k in range(1, n_frames - 1)], dtype=np.float64)
    with mda.Writer(str(xtc_long), n_atoms=u.atoms.n_atoms) as w:
        for f in range(n_frames):
            u.atoms.positions = base + np.float32(0.01 * f)
            u.trajectory.ts.dimensions = box
            u.trajectory.ts.time = float(expected_times[f])
            w.write(u.atoms)

    sess = TrajectorySession(str(top_pdb), str(xtc_long), unwrap_pbc=False)
    assert sess._native_times_valid is True
    times_got = sess.get_frame_times_ps(np.arange(n_frames))
    np.testing.assert_allclose(times_got, expected_times, atol=1e-3)

    # Strided RMSD must span full 0..4900 ps
    ca = sess.select_indices("protein and name CA")
    rmsd_str = cuda_engine.compute_rmsd_trajectory(sess, ca, ca, stride=5, backend_mode="cpu")
    np.testing.assert_allclose(rmsd_str["times_ps"], expected_times[::5], atol=1e-3)
    assert rmsd_str["times_ps"][-1] > 4000.0

    # Plot widget range must NOT stay stuck at [-180, 180] or [0, 500]
    _ = QApplication.instance() or QApplication([])
    pw = ScientificPlotWidget()
    pw.plot_ramachandran("Rama", np.array([-60.0]), np.array([-45.0]), np.array(["Favoured"]), np.zeros((90, 90)), 100.0, 0.0, 0.0)
    pw.plot_widget.setXRange(0.0, 500.0)
    x_long = np.linspace(0.0, 50000.0, 200)
    pw.plot_lines("50 ns RMSD", "Time (ps)", "RMSD (Å)", [("RMSD", x_long, np.ones_like(x_long))])
    xr = pw.plot_widget.viewRange()[0]
    assert xr[1] >= 49000.0, f"Plot XRange stuck at {xr}"
