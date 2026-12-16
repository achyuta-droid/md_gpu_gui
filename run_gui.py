"""Launcher for the MD-GPU Workbench (MDAnalysis + MDTraj + CUDA)."""

import faulthandler
import os
import sys
from pathlib import Path

faulthandler.enable()
os.environ.setdefault("MPLBACKEND", "Agg")

_FROZEN = bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))

# Filter foreign site-packages (e.g., ambertools26 python3.12 in PYTHONPATH)
_py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
sys.path = [
    p for p in sys.path
    if ("site-packages" not in p) or (_py_ver in p) or ("md_gpu_gui" in p)
]
if _FROZEN:
    _meipass = str(Path(sys._MEIPASS).resolve())
    if _meipass not in sys.path:
        sys.path.insert(0, _meipass)
    # Clean foreign LD_LIBRARY_PATH / QT_PLUGIN_PATH in-process without re-execing the onefile bootloader
    _ld = os.environ.get("LD_LIBRARY_PATH", "")
    _parts = [p for p in _ld.split(":") if p and "ambertools" not in p.lower() and p != _meipass]
    os.environ["LD_LIBRARY_PATH"] = ":".join([_meipass] + _parts)
    for _qt_cand in (
        Path(_meipass) / "PySide6" / "Qt" / "plugins",
        Path(_meipass) / "PySide6" / "plugins",
        Path(_meipass) / "qt6" / "plugins",
    ):
        if _qt_cand.exists():
            os.environ["QT_PLUGIN_PATH"] = str(_qt_cand)
            break
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # Ensure the active conda env's lib directory precedes foreign LD_LIBRARY_PATH entries
    # (like ambertools26/lib or gromacs/lib) before Qt6 / CUDA shared libraries load.
    _env_root = Path(sys.executable).resolve().parent.parent
    _env_lib_path = _env_root / "lib"
    _env_lib = str(_env_lib_path)
    _ld = os.environ.get("LD_LIBRARY_PATH", "")
    _qt_plugins = _env_lib_path / "qt6" / "plugins"
    if not os.environ.get("_MD_GPU_GUI_CLEAN_ENV") and _env_lib_path.exists():
        _parts = [p for p in _ld.split(":") if p and "ambertools" not in p.lower()]
        _new_ld = ":".join([_env_lib] + [p for p in _parts if p != _env_lib])
        os.environ["LD_LIBRARY_PATH"] = _new_ld
        if _qt_plugins.exists():
            os.environ["QT_PLUGIN_PATH"] = str(_qt_plugins)
        os.environ["_MD_GPU_GUI_CLEAN_ENV"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)


def _preload_scientific_backends() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from md_gpu_gui.core import cuda_engine, mda_analyses, mdtraj_analyses, script_exporter, session  # noqa: F401


def _run_self_check() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import tempfile
    import numpy as np
    import pandas as pd
    import MDAnalysis as mda
    from MDAnalysis.analysis import rms
    _preload_scientific_backends()
    from md_gpu_gui.core import cuda_engine, mda_analyses, mdtraj_analyses, script_exporter
    from md_gpu_gui.core.session import TrajectorySession
    from PySide6.QtWidgets import QApplication

    _ = QApplication.instance() or QApplication([])
    from md_gpu_gui.gui.main_window import MainWindow
    cuda_info = cuda_engine.get_cuda_info()
    backend_mode = "cuda" if cuda_info.available else "cpu"
    print(f"FROZEN={_FROZEN} CUDA={cuda_info.available} DEVICE={cuda_info.device_name}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        n_atoms, n_frames = 23, 8
        atom_resindex = [0] * 5 + [1] * 9 + [2] * 5 + [3] * 4
        u = mda.Universe.empty(
            n_atoms, n_residues=4, n_segments=2, atom_resindex=atom_resindex, residue_segindex=[0, 0, 0, 1], trajectory=True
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
            [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.4, 1.1, 0.0], [2.2, 2.3, 0.0], [1.9, -1.2, 0.8],
            [3.6, 0.6, 0.0], [3.6, -0.4, 0.0], [4.8, 1.5, 0.0], [4.8, 1.5, -1.1], [6.0, 0.7, 0.0],
            [6.2, -0.5, 0.0], [4.8, 2.4, 0.2], [4.8, 3.3, 0.7], [4.8, 4.1, 1.2],
            [7.1, 1.4, 0.0], [7.1, 2.4, 0.0], [8.4, 0.8, 0.0], [9.6, 1.6, 0.0], [9.6, 2.8, 0.0],
            [4.8, 5.6, 2.1], [5.3, 6.2, 2.7], [3.6, 5.9, 2.4], [2.8, 6.8, 3.1],
        ], dtype=np.float32) + np.array([15.0, 15.0, 15.0], dtype=np.float32)
        box = np.array([50.0, 50.0, 50.0, 90.0, 90.0, 90.0], dtype=np.float32)

        top_pdb = tmp_dir / "complex.pdb"
        u.atoms.positions = base
        u.trajectory.ts.dimensions = box
        u.atoms.write(str(top_pdb))

        xtc_path = tmp_dir / "traj.xtc"
        dcd_path = tmp_dir / "traj.dcd"
        rng = np.random.default_rng(7)
        with mda.Writer(str(xtc_path), n_atoms=n_atoms) as wx, mda.Writer(str(dcd_path), n_atoms=n_atoms) as wd:
            for f in range(n_frames):
                th = 0.2 * f
                rot = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
                coords = (base @ rot.T) + np.array([0.4 * f, -0.2 * f, 0.1 * f], dtype=np.float32)
                coords[:19] += rng.normal(0.0, 0.06, size=(19, 3)).astype(np.float32)
                coords[19:] += np.array([0.1 * f, 0.04 * f, 0.0], dtype=np.float32)
                u.atoms.positions = coords
                u.trajectory.ts.dimensions = box
                u.trajectory.ts.time = f * 10.0
                wx.write(u.atoms)
                wd.write(u.atoms)

        # Single-PDB validation via GUI
        win = MainWindow()
        win.top_edit.setText(str(top_pdb))
        win.traj_edit.setText("")
        win._load_session()
        assert win.session is not None and win.session.n_frames == 1

        # Multi-frame .xtc + .dcd parity validation
        sess = TrajectorySession(str(top_pdb), str(xtc_path), unwrap_pbc=False)
        sess_dcd = TrajectorySession(str(top_pdb), str(dcd_path), dt_override_ps=10.0, unwrap_pbc=False)
        assert sess.n_frames == n_frames and sess_dcd.n_frames == n_frames

        prot = sess.get_residues_by_category(["protein"])
        ligs = sess.get_residues_by_category(["ligand"])
        rec_fit = np.asarray(sess.select_indices("protein and name N CA C"), dtype=np.int32)
        rec_heavy = np.asarray(sess.get_atoms_for_residues([r.resindex for r in prot], heavy_only=True), dtype=np.int32)
        lig_heavy = np.asarray(ligs[0].heavy_atom_indices, dtype=np.int32)

        rmsd_res = cuda_engine.compute_rmsd_trajectory(sess, rec_fit, lig_heavy, backend_mode=backend_mode)
        u_ref = mda.Universe(str(top_pdb), str(xtc_path))
        R_ref = rms.RMSD(u_ref, u_ref, select="protein and name N CA C", groupselections=["resname LIG and not name H*"]).run()
        np.testing.assert_allclose(rmsd_res["rmsd_A"], R_ref.results.rmsd[:, 3], atol=1e-4)

        rg_res = cuda_engine.compute_radius_of_gyration(sess, rec_heavy, mass_weighted=True, backend_mode=backend_mode)
        mda_rg = [u_ref.atoms[rec_heavy].radius_of_gyration() for _ in u_ref.trajectory]
        np.testing.assert_allclose(rg_res["rg_A"], mda_rg, atol=1e-4)

        rmsf_res = cuda_engine.compute_rmsf_per_residue(sess, rec_fit, rec_fit, ref_mode="mean", backend_mode=backend_mode)
        contacts_res = cuda_engine.compute_ligand_atom_residue_contacts(sess, lig_heavy, rec_heavy, cutoff_A=4.5, backend_mode=backend_mode)
        dist_res = cuda_engine.compute_pair_distance_timeseries(sess, [ligs[0].atom_indices[0]], prot[1].heavy_atom_indices, mode="min", backend_mode=backend_mode)
        dccm_res = cuda_engine.compute_dccm(sess, rec_fit, rec_fit, backend_mode=backend_mode)
        pw_res = cuda_engine.compute_pairwise_rmsd_matrix(sess, lig_heavy, backend_mode=backend_mode)
        ref0_lig = u_ref.trajectory[0] and u_ref.atoms[lig_heavy].positions.copy().astype(np.float64)
        ref4_lig = u_ref.trajectory[4] and u_ref.atoms[lig_heavy].positions.copy().astype(np.float64)
        assert abs(pw_res["rmsd_matrix_A"][0, 4] - rms.rmsd(ref0_lig, ref4_lig, center=True, superposition=True)) < 1e-4
        clusters = cuda_engine.cluster_pairwise_rmsd_gromos(pw_res["rmsd_matrix_A"], pw_res["times_ps"], cutoff_A=1.0)
        assert sum(c["size_frames"] for c in clusters["clusters"]) == n_frames

        pca_res = cuda_engine.compute_pca_and_fel(sess, rec_fit, rec_fit, backend_mode=backend_mode)
        ref0_fit = u_ref.trajectory[0] and u_ref.atoms[rec_fit].positions.copy().astype(np.float64)
        aligned_ref = np.vstack([
            cuda_engine._kabsch_align_batch_xp(np, u_ref.atoms[rec_fit].positions.copy().astype(np.float64)[None, :, :], ref0_fit, np.ones(len(rec_fit)), u_ref.atoms[rec_fit].positions.copy().astype(np.float64)[None, :, :])[0].ravel()
            for _ in u_ref.trajectory
        ])
        aligned_c = aligned_ref - np.mean(aligned_ref, axis=0, keepdims=True)
        _, sv_pca, _ = np.linalg.svd(aligned_c, full_matrices=False)
        ev_pca = (sv_pca ** 2) / np.sum(sv_pca ** 2)
        np.testing.assert_allclose(pca_res["explained_variance_ratio"], ev_pca[:3], atol=1e-4)

        hb_mda = mda_analyses.compute_hbonds_between(sess, ligs[0].atom_indices, prot[1].atom_indices, d_a_cutoff_A=3.5, angle_cutoff_deg=130.0)
        rdf_res = mda_analyses.compute_rdf(sess, lig_heavy, rec_heavy, r_max_A=12.0, nbins=25)
        msd_res = mda_analyses.compute_msd_diffusion(sess, lig_heavy, msd_type="xyz")
        q_res = mda_analyses.compute_native_contacts_q(sess, lig_heavy, rec_heavy, radius_A=4.5)
        assert hb_mda["counts"][0] >= 1 and len(rdf_res["g_r"]) == 25 and msd_res["msd_A2"][0] < 1e-6 and 0.0 <= q_res["mean_q"] <= 1.0

        sasa = mdtraj_analyses.compute_sasa_and_burial(sess, rec_heavy, ligand_indices=lig_heavy)
        dssp = mdtraj_analyses.compute_dssp_per_residue(sess, [r.resindex for r in prot])
        rama = mdtraj_analyses.compute_ramachandran(sess, [prot[1].resindex])
        hb_bh = mdtraj_analyses.compute_mdtraj_hbonds(sess, ligs[0].atom_indices, prot[1].atom_indices, method="baker_hubbard", distance_cutoff_A=2.5, angle_cutoff_deg=120.0)
        shape = mdtraj_analyses.compute_shape_descriptors(sess, rec_heavy)
        drid = mdtraj_analyses.compute_mdtraj_drid(sess, rec_heavy)
        dens = mdtraj_analyses.compute_system_density(sess)
        assert len(sasa["buried_interface_A2"]) == n_frames and dssp["dssp_codes"].shape == (n_frames, 3)
        assert abs((rama["favoured_pct"] + rama["allowed_pct"] + rama["outlier_pct"]) - 100.0) < 1e-6
        assert hb_bh["counts"][0] >= 1 and len(shape["rg_A"]) == n_frames and drid["drid_vectors"].shape[0] == n_frames and dens["mean_kg_m3"] > 0

        # Window controls, frame extraction & .xvg/.dat/PNG export
        win.traj_edit.setText(str(xtc_path))
        win._load_session()
        win.window_mode_combo.setCurrentIndex(2)
        win.t_start_spin.setValue(20.0)
        win.t_end_spin.setValue(50.0)
        assert win._frame_args() == {"start": 2, "stop": 6, "stride": 1}
        assert sess.export_frames(str(tmp_dir / "slice.pdb"), start=4, stop=5, stride=1) == 1
        assert sess.export_frames(str(tmp_dir / "slice.xtc"), start=2, stop=6, stride=1) == 4
        assert sess_dcd.export_frames(str(tmp_dir / "slice.dcd"), start=2, stop=6, stride=1) == 4

        xvg_out = script_exporter.export_table_and_metadata(
            str(tmp_dir / "rmsd.xvg"), pd.DataFrame({"time_ps": rmsd_res["times_ps"], "rmsd_A": rmsd_res["rmsd_A"]}), {"topology_path": str(top_pdb), "trajectory_path": str(xtc_path)}
        )
        assert Path(xvg_out["data"]).exists() and Path(xvg_out["json"]).exists() and Path(xvg_out["python"]).exists()

        win.plot_widget.plot_lines("Validated RMSD", "Time (ps)", "RMSD (A)", [("Ligand", rmsd_res["times_ps"], rmsd_res["rmsd_A"])])
        out_png = str(tmp_dir / "smoke.png")
        win.plot_widget.export_publication_figure(out_png, dpi=300, font_family="Times New Roman")
        assert Path(out_png).exists() and Path(out_png).stat().st_size > 1000
        dcd_times_ps = sess_dcd.get_frame_times_ps(list(range(n_frames))).tolist()
        win.close()
        del sess, sess_dcd
        print(
            f"SELF_CHECK_OK rmsd_mean={rmsd_res['mean_A']:.4f} rg_mean={rg_res['mean_A']:.4f} "
            f"rmsf_max={np.max(rmsf_res['res_rmsf_A']):.4f} contacts_ser={contacts_res['res_contact_freq'][1]:.2f} "
            f"dist0={dist_res['distance_A'][0]:.3f} dccm00={dccm_res['dccm'][0,0]:.3f} "
            f"sasa0={sasa['total_sasa_A2'][0]:.2f} rama_fav={rama['favoured_pct']:.1f}"
        )
        if "--dump-json" in sys.argv:
            import json
            import matplotlib.image as mpimg
            dump_path = Path(sys.argv[sys.argv.index("--dump-json") + 1])
            png_arr = mpimg.imread(out_png)
            payload = {
                "frozen": _FROZEN,
                "cuda": cuda_info.available,
                "times_ps": rmsd_res["times_ps"].tolist(),
                "dcd_times_ps": dcd_times_ps,
                "rmsd_A": rmsd_res["rmsd_A"].tolist(),
                "rg_A": rg_res["rg_A"].tolist(),
                "res_rmsf_A": rmsf_res["res_rmsf_A"].tolist(),
                "res_contact_freq": contacts_res["res_contact_freq"].tolist(),
                "res_min_dist_A": contacts_res["res_min_dist_A"].tolist(),
                "distance_A": dist_res["distance_A"].tolist(),
                "dccm": dccm_res["dccm"].tolist(),
                "pairwise_rmsd_A": pw_res["rmsd_matrix_A"].tolist(),
                "pca_var": pca_res["explained_variance_ratio"].tolist(),
                "pca_proj_abs": np.abs(pca_res["projections"]).tolist(),
                "hb_mda_counts": hb_mda["counts"].tolist(),
                "hb_bh_counts": hb_bh["counts"].tolist(),
                "rdf_g_r": rdf_res["g_r"].tolist(),
                "msd_A2": msd_res["msd_A2"].tolist(),
                "q_fraction": q_res["q_fraction"].tolist(),
                "total_sasa_A2": sasa["total_sasa_A2"].tolist(),
                "buried_interface_A2": sasa["buried_interface_A2"].tolist(),
                "dssp_numeric": dssp["dssp_numeric"].tolist(),
                "rama_phi": rama["phi_deg"].tolist(),
                "rama_psi": rama["psi_deg"].tolist(),
                "rama_fav_pct": float(rama["favoured_pct"]),
                "shape_rg_A": shape["rg_A"].tolist(),
                "drid_drift": drid["drid_drift_from_ref"].tolist(),
                "density_kg_m3": dens["density_kg_m3"].tolist(),
                "png_shape": list(png_arr.shape),
            }
            dump_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


def _run_parity_case() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import json
    import numpy as np
    _preload_scientific_backends()
    from md_gpu_gui.core import cuda_engine, mdtraj_analyses
    from PySide6.QtWidgets import QApplication

    idx = sys.argv.index("--parity-case")
    out_json = Path(sys.argv[idx + 1])
    stride = int(sys.argv[idx + 2])
    top_path = sys.argv[idx + 3]
    traj_path = sys.argv[idx + 4] if len(sys.argv) > idx + 4 else ""

    _ = QApplication.instance() or QApplication([])
    from md_gpu_gui.gui.main_window import MainWindow
    cuda_info = cuda_engine.get_cuda_info()
    backend_mode = "cuda" if cuda_info.available else "cpu"

    win = MainWindow()
    win.top_edit.setText(top_path)
    win.traj_edit.setText(traj_path)
    win._load_session()
    sess = win.session
    assert sess is not None

    prot = sess.get_residues_by_category(["protein"])
    ligs = sess.get_residues_by_category(["ligand"])
    ca_idx = sess.select_indices("protein and name CA")
    fit_idx = ca_idx if len(ca_idx) >= 3 else np.asarray(prot[0].atom_indices, dtype=np.int32)
    calc_idx = np.asarray(ligs[0].heavy_atom_indices, dtype=np.int32) if ligs else fit_idx
    prot_heavy = np.asarray(sess.get_atoms_for_residues([r.resindex for r in prot[:20]], heavy_only=True), dtype=np.int32)

    rmsd = cuda_engine.compute_rmsd_trajectory(sess, fit_idx, calc_idx, stride=stride, backend_mode=backend_mode)
    rg = cuda_engine.compute_radius_of_gyration(sess, fit_idx, stride=stride, backend_mode=backend_mode)
    rama = mdtraj_analyses.compute_ramachandran(sess, [r.resindex for r in prot[:15]], stride=max(1, stride))
    sasa = mdtraj_analyses.compute_sasa_and_burial(
        sess, prot_heavy, ligand_indices=(calc_idx if ligs else None), stride=max(1, stride)
    )
    dssp = mdtraj_analyses.compute_dssp_per_residue(sess, [r.resindex for r in prot[:15]], stride=max(1, stride))

    payload = {
        "frozen": _FROZEN,
        "cuda": cuda_info.available,
        "n_frames": sess.n_frames,
        "n_atoms": sess.n_atoms,
        "times_ps": rmsd["times_ps"].tolist(),
        "rmsd_A": rmsd["rmsd_A"].tolist(),
        "rg_A": rg["rg_A"].tolist(),
        "rama_fav_pct": float(rama["favoured_pct"]),
        "rama_all_pct": float(rama["allowed_pct"]),
        "rama_out_pct": float(rama["outlier_pct"]),
        "total_sasa_A2": sasa["total_sasa_A2"].tolist(),
        "dssp_numeric": dssp["dssp_numeric"].tolist(),
    }
    if sess.n_frames >= 3:
        rmsf = cuda_engine.compute_rmsf_per_residue(sess, fit_idx, fit_idx[:20], stride=stride, backend_mode=backend_mode)
        pca = cuda_engine.compute_pca_and_fel(sess, fit_idx[:30], fit_idx[:30], stride=stride, backend_mode=backend_mode)
        payload["res_rmsf_A"] = rmsf["res_rmsf_A"].tolist()
        payload["pca_var"] = pca["explained_variance_ratio"].tolist()
    win.close()
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    print(f"PARITY_CASE_OK frozen={_FROZEN} cuda={cuda_info.available} frames={len(rmsd['rmsd_A'])} rmsd_mean={rmsd['mean_A']:.4f}")
    return 0


def main() -> int:
    if "--self-check" in sys.argv:
        return _run_self_check()
    if "--parity-case" in sys.argv:
        return _run_parity_case()
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("Error: Neither DISPLAY nor WAYLAND_DISPLAY is set. Run from a desktop terminal or X11 session.", file=sys.stderr)
        return 1

    _preload_scientific_backends()
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    # Construct QApplication BEFORE importing MainWindow/pyqtgraph
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Times New Roman", 10))

    from md_gpu_gui.gui.main_window import MainWindow

    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
