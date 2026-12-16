"""Main PySide6 window for the GPU-accelerated MDAnalysis + MDTraj GUI."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from md_gpu_gui.core import cuda_engine, mda_analyses, mdtraj_analyses, script_exporter
from md_gpu_gui.core.session import TrajectorySession
from md_gpu_gui.gui.plot_widget import ScientificPlotWidget
from md_gpu_gui.gui.selection_panel import SelectionPanel


class AnalysisWorker(QThread):
    """Runs heavy CUDA/MDAnalysis/MDTraj computation off the Qt GUI thread."""

    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Dict[str, Any]]) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    """Unified MDAnalysis + MDTraj GPU-accelerated desktop workbench."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MD-GPU Workbench (MDAnalysis + MDTraj + CUDA)")
        self.resize(1520, 940)

        self.session: Optional[TrajectorySession] = None
        self._worker: Optional[AnalysisWorker] = None
        self._last_df: Optional[pd.DataFrame] = None
        self._last_params: Dict[str, Any] = {}

        self._build_ui()
        self._refresh_gpu_badge()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        super().closeEvent(event)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(8, 8, 8, 8)
        main_lay.setSpacing(8)

        # --- Top Loader & Execution Control Bar ---
        top_box = QGroupBox("Trajectory Loader & Scientific Run Settings (.tpr/.psf/.gro/.pdb + .xtc/.dcd)")
        top_lay = QVBoxLayout(top_box)

        file_row = QHBoxLayout()
        self.top_edit = QLineEdit()
        self.top_edit.setPlaceholderText("Structure/Topology (.pdb, .gro, .tpr, .psf, .prmtop)")
        btn_top = QPushButton("Browse Top/PDB")
        btn_top.clicked.connect(self._browse_top)

        self.traj_edit = QLineEdit()
        self.traj_edit.setPlaceholderText("Trajectory (.xtc, .dcd, .trr) [leave blank for single PDB]")
        btn_traj = QPushButton("Browse Traj")
        btn_traj.clicked.connect(self._browse_traj)
        btn_clear_traj = QPushButton("Clear")
        btn_clear_traj.setToolTip("Clear trajectory path to analyze a single PDB/GRO structure")
        btn_clear_traj.clicked.connect(lambda: self.traj_edit.clear())

        self.btn_load = QPushButton("Load Session")
        self.btn_load.setStyleSheet("background-color: #2563eb; color: white; font-weight: bold; padding: 6px 14px;")
        self.btn_load.clicked.connect(self._load_session)

        self.gpu_badge = QLabel("GPU: checking...")
        self.gpu_badge.setStyleSheet("padding: 4px 10px; border-radius: 4px; font-weight: bold;")

        file_row.addWidget(self.top_edit, 2)
        file_row.addWidget(btn_top)
        file_row.addWidget(self.traj_edit, 2)
        file_row.addWidget(btn_traj)
        file_row.addWidget(btn_clear_traj)
        file_row.addWidget(self.btn_load)
        file_row.addWidget(self.gpu_badge)
        top_lay.addLayout(file_row)

        ctrl_row = QHBoxLayout()
        self.window_mode_combo = QComboBox()
        self.window_mode_combo.addItems(["All / Slice", "Single Frame", "Time Window (ps)"])
        self.window_mode_combo.currentIndexChanged.connect(self._on_window_mode_changed)

        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 10_000_000)
        self.stop_spin = QSpinBox()
        self.stop_spin.setRange(0, 10_000_000)
        self.stop_spin.setSpecialValueText("All")
        self.stride_spin = QSpinBox()
        self.stride_spin.setRange(1, 100_000)
        self.stride_spin.setValue(1)

        self.single_frame_spin = QSpinBox()
        self.single_frame_spin.setRange(0, 10_000_000)
        self.single_frame_spin.setVisible(False)

        self.t_start_spin = QDoubleSpinBox()
        self.t_start_spin.setRange(-1e9, 1e9)
        self.t_start_spin.setDecimals(2)
        self.t_start_spin.setSuffix(" ps")
        self.t_start_spin.setVisible(False)
        self.t_end_spin = QDoubleSpinBox()
        self.t_end_spin.setRange(-1e9, 1e9)
        self.t_end_spin.setDecimals(2)
        self.t_end_spin.setSuffix(" ps")
        self.t_end_spin.setVisible(False)

        self.dt_spin = QDoubleSpinBox()
        self.dt_spin.setRange(0.0, 100_000.0)
        self.dt_spin.setDecimals(4)
        self.dt_spin.setSpecialValueText("Native")

        self.unwrap_chk = QCheckBox("Unwrap PBC Fragments")
        self.unwrap_chk.setChecked(True)

        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["Auto (CUDA + CPU Fallback)", "Force CUDA (GPU)", "CPU Only"])

        self.btn_auto_stride = QPushButton("Auto-Stride (~1k)")
        self.btn_auto_stride.setToolTip("Set stride to sample ~1,000 frames across the selected range")
        self.btn_auto_stride.clicked.connect(self._apply_auto_stride)

        self.frame_summary_lbl = QLabel("Frames: -")
        self.frame_summary_lbl.setStyleSheet("color: #0284c7; font-weight: 600;")

        self.start_spin.valueChanged.connect(self._update_frame_summary)
        self.stop_spin.valueChanged.connect(self._update_frame_summary)
        self.stride_spin.valueChanged.connect(self._update_frame_summary)
        self.single_frame_spin.valueChanged.connect(self._update_frame_summary)
        self.t_start_spin.valueChanged.connect(self._update_frame_summary)
        self.t_end_spin.valueChanged.connect(self._update_frame_summary)
        self.dt_spin.valueChanged.connect(self._on_dt_changed)

        self.lbl_start = QLabel("Start:")
        self.lbl_stop = QLabel("Stop (0=All):")
        self.lbl_frame = QLabel("Frame #:")
        self.lbl_frame.setVisible(False)
        self.lbl_t0 = QLabel("From:")
        self.lbl_t0.setVisible(False)
        self.lbl_t1 = QLabel("To:")
        self.lbl_t1.setVisible(False)

        ctrl_row.addWidget(QLabel("Window:"))
        ctrl_row.addWidget(self.window_mode_combo)
        ctrl_row.addWidget(self.lbl_start)
        ctrl_row.addWidget(self.start_spin)
        ctrl_row.addWidget(self.lbl_stop)
        ctrl_row.addWidget(self.stop_spin)
        ctrl_row.addWidget(self.lbl_frame)
        ctrl_row.addWidget(self.single_frame_spin)
        ctrl_row.addWidget(self.lbl_t0)
        ctrl_row.addWidget(self.t_start_spin)
        ctrl_row.addWidget(self.lbl_t1)
        ctrl_row.addWidget(self.t_end_spin)
        ctrl_row.addWidget(QLabel("Stride:"))
        ctrl_row.addWidget(self.stride_spin)
        ctrl_row.addWidget(self.btn_auto_stride)
        ctrl_row.addWidget(self.frame_summary_lbl)
        ctrl_row.addWidget(QLabel("dt override (ps):"))
        ctrl_row.addWidget(self.dt_spin)
        ctrl_row.addWidget(self.unwrap_chk)
        ctrl_row.addWidget(QLabel("Backend:"))
        ctrl_row.addWidget(self.backend_combo)
        ctrl_row.addStretch(1)
        top_lay.addLayout(ctrl_row)

        main_lay.addWidget(top_box)

        # --- Main Splitter ---
        splitter = QSplitter(Qt.Horizontal)
        self.selection_panel = SelectionPanel()
        splitter.addWidget(self.selection_panel)

        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(0, 0, 0, 0)

        self.diag_box = QTextEdit()
        self.diag_box.setReadOnly(True)
        self.diag_box.setMaximumHeight(90)
        self.diag_box.setPlaceholderText("Load a topology and trajectory (.dcd or .xtc) to inspect PBC, dt, bonds, charges, and ligands...")
        right_lay.addWidget(self.diag_box)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_rmsd_tab(), "1. RMSD & Symmetry")
        self.tabs.addTab(self._build_rmsf_shape_tab(), "2. RMSF, Rg & Shape")
        self.tabs.addTab(self._build_contacts_tab(), "3. Contacts, Geometry & Q(t)")
        self.tabs.addTab(self._build_hbonds_rdf_msd_tab(), "4. H-Bonds, RDF & MSD")
        self.tabs.addTab(self._build_mdtraj_struct_tab(), "5. SASA, DSSP, Dihedrals & NMR")
        self.tabs.addTab(self._build_matrix_pca_tab(), "6. DCCM, PCA/FEL, DRID & Clustering")
        right_lay.addWidget(self.tabs)

        vis_splitter = QSplitter(Qt.Vertical)
        self.plot_widget = ScientificPlotWidget()
        vis_splitter.addWidget(self.plot_widget)

        bottom_panel = QWidget()
        bottom_lay = QVBoxLayout(bottom_panel)
        bottom_lay.setContentsMargins(0, 0, 0, 0)

        export_row = QHBoxLayout()
        self.status_lbl = QLabel("Ready.")
        self.plot_font_combo = QComboBox()
        self.plot_font_combo.addItems(["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Sans"])
        self.plot_font_size_spin = QSpinBox()
        self.plot_font_size_spin.setRange(7, 22)
        self.plot_font_size_spin.setValue(11)
        self.plot_font_size_spin.setSuffix(" pt")

        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(150, 1200)
        self.dpi_spin.setSingleStep(100)
        self.dpi_spin.setValue(300)
        self.dpi_spin.setSuffix(" dpi")
        self.dpi_spin.setToolTip("Customizable export resolution (300 to 1200 DPI)")

        self.plot_font_combo.currentTextChanged.connect(self._update_plot_typography)
        self.plot_font_size_spin.valueChanged.connect(self._update_plot_typography)

        self.btn_export_csv = QPushButton("Export Results (.csv / .dat / .xvg)")
        self.btn_export_plot = QPushButton("Save Plot (PNG/TIFF/PDF/SVG)")
        self.btn_extract_frames = QPushButton("Extract Frame(s) (.pdb/.xtc/.dcd)")
        self.btn_extract_frames.setToolTip("Save coordinates for the active Single Frame, Frame Range, or Time Window")
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.btn_export_plot.clicked.connect(self._export_plot)
        self.btn_extract_frames.clicked.connect(self._extract_frames_dialog)
        export_row.addWidget(self.status_lbl, 1)
        export_row.addWidget(QLabel("Font:"))
        export_row.addWidget(self.plot_font_combo)
        export_row.addWidget(self.plot_font_size_spin)
        export_row.addWidget(QLabel("DPI:"))
        export_row.addWidget(self.dpi_spin)
        export_row.addWidget(self.btn_export_csv)
        export_row.addWidget(self.btn_export_plot)
        export_row.addWidget(self.btn_extract_frames)
        bottom_lay.addLayout(export_row)

        self.result_table = QTableWidget(0, 0)
        bottom_lay.addWidget(self.result_table)
        vis_splitter.addWidget(bottom_panel)
        vis_splitter.setSizes([410, 220])

        right_lay.addWidget(vis_splitter, 1)
        splitter.addWidget(right_widget)
        splitter.setSizes([470, 1020])
        main_lay.addWidget(splitter, 1)

    # --- Tab Builders ---
    def _build_rmsd_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        self.rmsd_mode = QComboBox()
        self.rmsd_mode.addItems([
            "Receptor-Fitted Ligand RMSD (Fit Group B -> Calc Group A)",
            "Group A Self-RMSD (Fit A -> Calc A)",
            "Group B Self-RMSD (Fit B -> Calc B)",
            "No-Fit Group A RMSD",
            "MDTraj Symmetry-Aware LP-RMSD (Group A)",
        ])
        self.rmsd_ref_spin = QSpinBox()
        self.rmsd_ref_spin.setRange(0, 10_000_000)
        self.rmsd_mass_chk = QCheckBox("Mass-weighted")
        btn = QPushButton("Run RMSD")
        btn.clicked.connect(self._run_rmsd)
        lay.addWidget(QLabel("Protocol:"))
        lay.addWidget(self.rmsd_mode, 1)
        lay.addWidget(QLabel("Ref Frame:"))
        lay.addWidget(self.rmsd_ref_spin)
        lay.addWidget(self.rmsd_mass_chk)
        lay.addWidget(btn)
        return w

    def _build_rmsf_shape_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        self.rmsf_target = QComboBox()
        self.rmsf_target.addItems([
            "Group B (Pocket/Receptor)",
            "Protein (Cα)",
            "Protein (Heavy Atoms)",
            "Protein (All Atoms)",
            "Group A (Ligand/Target)",
        ])
        self.rmsf_ref_mode = QComboBox()
        self.rmsf_ref_mode.addItems(["mean", "frame0"])
        self.rmsf_mass_chk = QCheckBox("Mass-weighted")
        btn_rmsf = QPushButton("Per-Residue RMSF")

        self.rg_target = QComboBox()
        self.rg_target.addItems([
            "Protein (All Atoms)",
            "Protein (Heavy Atoms)",
            "Protein (Cα)",
            "Group B (Pocket/Receptor)",
            "Group A (Ligand/Target)",
            "Group A + Group B (Complex)",
        ])
        btn_rg = QPushButton("Radius of Gyration (Rg)")
        btn_shape = QPushButton("MDTraj Shape Tensor")
        btn_dens = QPushButton("Box Density (MDTraj)")
        btn_rmsf.clicked.connect(self._run_rmsf)
        btn_rg.clicked.connect(self._run_rg)
        btn_shape.clicked.connect(self._run_shape_descriptors)
        btn_dens.clicked.connect(self._run_density)
        lay.addWidget(QLabel("RMSF Target:"))
        lay.addWidget(self.rmsf_target)
        lay.addWidget(self.rmsf_ref_mode)
        lay.addWidget(self.rmsf_mass_chk)
        lay.addWidget(btn_rmsf)
        lay.addWidget(QLabel("Rg/Shape Target:"))
        lay.addWidget(self.rg_target)
        lay.addWidget(btn_rg)
        lay.addWidget(btn_shape)
        lay.addWidget(btn_dens)
        return w

    def _build_contacts_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(4, 4, 4, 4)

        row1 = QHBoxLayout()
        self.contact_cutoff_spin = QDoubleSpinBox()
        self.contact_cutoff_spin.setRange(1.0, 20.0)
        self.contact_cutoff_spin.setValue(4.0)
        self.contact_cutoff_spin.setSingleStep(0.5)

        self.dist_mode_combo = QComboBox()
        self.dist_mode_combo.addItems(["min", "com", "cog"])

        self.mdtraj_contact_scheme = QComboBox()
        self.mdtraj_contact_scheme.addItems(["closest-heavy", "closest", "ca"])

        btn_contacts = QPushButton("Ligand-Atom ↔ Residue Map (CUDA)")
        btn_dist = QPushButton("Group A ↔ B Dist")
        btn_res_contacts = QPushButton("MDTraj Res-Res Contacts")
        btn_nbrs = QPushButton("MDTraj Neighbor Count (A around B)")
        btn_q = QPushButton("Native Contacts Q(t)")

        btn_contacts.clicked.connect(self._run_contacts)
        btn_dist.clicked.connect(self._run_pair_distance)
        btn_res_contacts.clicked.connect(self._run_mdtraj_residue_contacts)
        btn_nbrs.clicked.connect(self._run_neighbors_count)
        btn_q.clicked.connect(self._run_native_contacts_q)

        row1.addWidget(QLabel("Cutoff (Å):"))
        row1.addWidget(self.contact_cutoff_spin)
        row1.addWidget(btn_contacts)
        row1.addWidget(self.dist_mode_combo)
        row1.addWidget(btn_dist)
        row1.addWidget(self.mdtraj_contact_scheme)
        row1.addWidget(btn_res_contacts)
        row1.addWidget(btn_nbrs)
        row1.addWidget(btn_q)
        outer.addLayout(row1)

        row2 = QHBoxLayout()
        self.geom_atoms_edit = QLineEdit()
        self.geom_atoms_edit.setPlaceholderText("Custom 2/3/4 atom indices (comma-separated, e.g. 10,12 or 8,9,10,12)")
        btn_geom_from_insp = QPushButton("Use Checked Inspector Atoms")
        btn_geom_run = QPushButton("Measure Distance / Angle / Dihedral (MDTraj)")
        btn_geom_from_insp.clicked.connect(self._fill_geom_from_inspector)
        btn_geom_run.clicked.connect(self._run_custom_geometry)
        row2.addWidget(QLabel("Exact Atom Geometry:"))
        row2.addWidget(self.geom_atoms_edit, 1)
        row2.addWidget(btn_geom_from_insp)
        row2.addWidget(btn_geom_run)
        outer.addLayout(row2)
        return w

    def _build_hbonds_rdf_msd_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        self.hb_engine_combo = QComboBox()
        self.hb_engine_combo.addItems(["MDAnalysis (D-A)", "MDTraj Baker-Hubbard (H-A)", "MDTraj Wernet-Nilsson"])
        self.hb_engine_combo.currentIndexChanged.connect(self._on_hb_engine_changed)
        self.hb_dist_spin = QDoubleSpinBox()
        self.hb_dist_spin.setRange(1.5, 6.0)
        self.hb_dist_spin.setValue(3.5)
        self.hb_ang_spin = QDoubleSpinBox()
        self.hb_ang_spin.setRange(90.0, 180.0)
        self.hb_ang_spin.setValue(150.0)
        self.hb_expand_res_chk = QCheckBox("Include full residue H/polar atoms")
        self.hb_expand_res_chk.setChecked(True)
        self.hb_expand_res_chk.setToolTip("Automatically include hydrogens and polar atoms of selected residues when Group A/B is heavy-only or C-alpha")
        btn_hb = QPushButton("Run H-Bonds (A ↔ B)")

        self.rdf_rmax_spin = QDoubleSpinBox()
        self.rdf_rmax_spin.setRange(3.0, 50.0)
        self.rdf_rmax_spin.setValue(12.0)
        btn_rdf = QPushButton("RDF g(r) (A → B)")

        self.msd_type_combo = QComboBox()
        self.msd_type_combo.addItems(["xyz", "xy", "z"])
        btn_msd = QPushButton("Einstein MSD & D (Group A)")

        btn_hb.clicked.connect(self._run_hbonds)
        btn_rdf.clicked.connect(self._run_rdf)
        btn_msd.clicked.connect(self._run_msd)

        lay.addWidget(self.hb_engine_combo)
        lay.addWidget(QLabel("Dist (Å):"))
        lay.addWidget(self.hb_dist_spin)
        lay.addWidget(QLabel("Angle (°):"))
        lay.addWidget(self.hb_ang_spin)
        lay.addWidget(self.hb_expand_res_chk)
        lay.addWidget(btn_hb)
        lay.addWidget(QLabel("RDF r_max:"))
        lay.addWidget(self.rdf_rmax_spin)
        lay.addWidget(btn_rdf)
        lay.addWidget(self.msd_type_combo)
        lay.addWidget(btn_msd)
        return w

    def _build_mdtraj_struct_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        self.sasa_probe_spin = QDoubleSpinBox()
        self.sasa_probe_spin.setRange(0.5, 4.0)
        self.sasa_probe_spin.setValue(1.4)
        self.sasa_include_lig = QCheckBox("ΔSASA vs Group A")
        self.sasa_include_lig.setChecked(True)
        btn_sasa = QPushButton("SASA / ΔSASA")
        btn_dssp = QPushButton("DSSP")

        self.dihed_combo = QComboBox()
        self.dihed_combo.addItems(["chi1", "chi2", "chi3", "chi4", "chi5", "phi", "psi", "omega"])
        btn_dihed = QPushButton("Dihedrals")
        btn_rama = QPushButton("Ramachandran (φ/ψ)")
        self.rama_all_frames_chk = QCheckBox("Rama all frames")
        self.rama_all_frames_chk.setToolTip("Show per-frame (φ, ψ, Region) rows instead of per-residue Favoured/Allowed/Outlier summary")

        self.j3_combo = QComboBox()
        self.j3_combo.addItems(["HN_HA", "HN_C", "HN_CB"])
        btn_j3 = QPushButton("NMR 3J Couplings")

        btn_sasa.clicked.connect(self._run_sasa)
        btn_dssp.clicked.connect(self._run_dssp)
        btn_dihed.clicked.connect(self._run_dihedrals)
        btn_rama.clicked.connect(self._run_ramachandran)
        btn_j3.clicked.connect(self._run_j3_couplings)

        lay.addWidget(QLabel("Probe (Å):"))
        lay.addWidget(self.sasa_probe_spin)
        lay.addWidget(self.sasa_include_lig)
        lay.addWidget(btn_sasa)
        lay.addWidget(btn_dssp)
        lay.addWidget(self.dihed_combo)
        lay.addWidget(btn_dihed)
        lay.addWidget(btn_rama)
        lay.addWidget(self.rama_all_frames_chk)
        lay.addWidget(self.j3_combo)
        lay.addWidget(btn_j3)
        return w

    def _build_matrix_pca_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        btn_dccm = QPushButton("DCCM (Group B, CUDA)")
        btn_pca = QPushButton("PCA + 2D FEL (Group B, CUDA)")
        self.cluster_cut_spin = QDoubleSpinBox()
        self.cluster_cut_spin.setRange(0.2, 10.0)
        self.cluster_cut_spin.setValue(1.5)
        self.cluster_cut_spin.setSingleStep(0.25)
        btn_pw_rmsd = QPushButton("Pairwise RMSD + GROMOS Clustering (Group A)")
        btn_drid = QPushButton("MDTraj DRID Fingerprint (Group A)")

        btn_dccm.clicked.connect(self._run_dccm)
        btn_pca.clicked.connect(self._run_pca_fel)
        btn_pw_rmsd.clicked.connect(self._run_pairwise_rmsd)
        btn_drid.clicked.connect(self._run_drid)

        lay.addWidget(btn_dccm)
        lay.addWidget(btn_pca)
        lay.addWidget(QLabel("Cluster Cutoff (Å):"))
        lay.addWidget(self.cluster_cut_spin)
        lay.addWidget(btn_pw_rmsd)
        lay.addWidget(btn_drid)
        lay.addStretch(1)
        return w

    # --- Helpers ---
    def _refresh_gpu_badge(self) -> None:
        info = cuda_engine.get_cuda_info()
        if info.available:
            self.gpu_badge.setText(f"CUDA: {info.device_name} (CC {info.compute_capability} | {info.free_vram_mb}/{info.total_vram_mb} MiB)")
            self.gpu_badge.setStyleSheet("background-color: #065f46; color: #ecfdf5; padding: 4px 10px; border-radius: 4px; font-weight: bold;")
        else:
            self.gpu_badge.setText("CPU Mode (Vectorized NumPy/SciPy)")
            self.gpu_badge.setStyleSheet("background-color: #1e3a8a; color: #eff6ff; padding: 4px 10px; border-radius: 4px; font-weight: bold;")
            model = self.backend_combo.model()
            item = model.item(1) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(False)
            self.backend_combo.setCurrentIndex(2)

    def _browse_top(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Topology", "", "Topologies (*.tpr *.psf *.prmtop *.parm7 *.gro *.pdb);;All Files (*)"
        )
        if path:
            self.top_edit.setText(path)

    def _browse_traj(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Trajectory", "", "Trajectories (*.xtc *.dcd *.trr *.pdb *.gro);;All Files (*)"
        )
        if path:
            self.traj_edit.setText(path)

    def _load_session(self) -> None:
        top = self.top_edit.text().strip()
        traj = self.traj_edit.text().strip() or None
        if not top:
            QMessageBox.warning(self, "Missing Topology", "Please select a topology file (.tpr, .psf, .gro, .pdb, etc.).")
            return

        dt_val = self.dt_spin.value()
        dt_ovr = dt_val if dt_val > 0 else None
        try:
            self.session = TrajectorySession(
                topology_path=top,
                trajectory_path=traj,
                dt_override_ps=dt_ovr,
                unwrap_pbc=self.unwrap_chk.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load trajectory:\n{exc}")
            return

        self.selection_panel.set_session(self.session)
        d = self.session.diagnostics()
        self.start_spin.blockSignals(True)
        self.stop_spin.blockSignals(True)
        self.stride_spin.blockSignals(True)
        self.single_frame_spin.blockSignals(True)
        try:
            self.start_spin.setMaximum(max(0, d.n_frames - 1))
            self.start_spin.setValue(0)
            self.stop_spin.setMaximum(d.n_frames)
            self.stop_spin.setValue(0)
            self.stride_spin.setValue(1)
            self.single_frame_spin.setMaximum(max(0, d.n_frames - 1))
            self.single_frame_spin.setValue(0)
            self.rmsd_ref_spin.setMaximum(max(0, d.n_frames - 1))
            self.rmsd_ref_spin.setValue(0)
        finally:
            self.start_spin.blockSignals(False)
            self.stop_spin.blockSignals(False)
            self.stride_spin.blockSignals(False)
            self.single_frame_spin.blockSignals(False)

        self._sync_time_window_spins()
        self.plot_widget.reset_view_range()

        lines = [
            f"Loaded: {d.topology_format} + {d.trajectory_format} | Atoms: {d.n_atoms} | Residues: {d.n_residues} | Frames: {d.n_frames}",
            f"Time step: native={d.native_dt_ps:.6g} ps, effective={d.effective_dt_ps:.6g} ps | PBC: {d.pbc_type} | Bonds: {d.has_bonds} | Masses: {d.has_masses} | Charges: {d.has_charges}",
        ]
        for w in d.warnings:
            lines.append(f"WARNING: {w}")
        self.diag_box.setPlainText("\n".join(lines))
        self._update_frame_summary()
        self.status_lbl.setText(f"Loaded {d.n_frames} frames ({d.pbc_type} PBC).")

    def _sync_time_window_spins(self) -> None:
        if not self.session:
            return
        d = self.session.diagnostics()
        t_endpoints = self.session.get_frame_times_ps([0, max(0, d.n_frames - 1)])
        t_first = float(t_endpoints[0])
        t_last = float(t_endpoints[-1])
        t_end_max = max(abs(t_last), d.n_frames * d.effective_dt_ps + abs(t_first))
        self.t_start_spin.blockSignals(True)
        self.t_end_spin.blockSignals(True)
        try:
            self.t_start_spin.setMaximum(max(1e9, t_end_max * 10.0))
            self.t_end_spin.setMaximum(max(1e9, t_end_max * 10.0))
            self.t_start_spin.setValue(t_first)
            self.t_end_spin.setValue(t_last)
        finally:
            self.t_start_spin.blockSignals(False)
            self.t_end_spin.blockSignals(False)

    def _on_window_mode_changed(self, idx: int) -> None:
        is_slice = idx == 0
        is_single = idx == 1
        is_time = idx == 2

        for w in (self.lbl_start, self.start_spin, self.lbl_stop, self.stop_spin):
            w.setVisible(is_slice)
        for w in (self.lbl_frame, self.single_frame_spin):
            w.setVisible(is_single)
        for w in (self.lbl_t0, self.t_start_spin, self.lbl_t1, self.t_end_spin):
            w.setVisible(is_time)
        self.stride_spin.setEnabled(not is_single)
        self.btn_auto_stride.setEnabled(not is_single)
        self._update_frame_summary()

    def _on_dt_changed(self, val: float) -> None:
        if self.session is not None:
            self.session.set_dt_override(val if val > 0 else None)
            self._sync_time_window_spins()
        self._update_frame_summary()

    def _update_frame_summary(self) -> None:
        if not self.session:
            self.frame_summary_lbl.setText("Frames: -")
            return
        try:
            fargs = self._frame_args()
            idx = self.session.frame_slice_indices(**fargs)
        except Exception as exc:
            self.frame_summary_lbl.setText(f"Window: {exc}")
            return
        if len(idx) > 1:
            t_bounds = self.session.get_frame_times_ps([int(idx[0]), int(idx[-1])])
            span_ns = max(0.0, float(t_bounds[1] - t_bounds[0])) / 1000.0
        else:
            span_ns = 0.0
        self.frame_summary_lbl.setText(
            f"Effective: {len(idx)} / {self.session.n_frames} frames (stride={fargs['stride']}, ~{span_ns:.2f} ns)"
        )

    def _apply_auto_stride(self) -> None:
        if not self.session:
            return
        mode = self.window_mode_combo.currentIndex()
        if mode == 1:
            self.stride_spin.setValue(1)
            return
        if mode == 2:
            try:
                start, end = self.session.frame_range_for_time_window(
                    self.t_start_spin.value(), self.t_end_spin.value()
                )
            except Exception:
                start, end = 0, self.session.n_frames
        else:
            start = self.start_spin.value()
            stop_v = self.stop_spin.value()
            end = self.session.n_frames if stop_v <= 0 else min(stop_v, self.session.n_frames)
        span = max(1, end - start)
        stride = max(1, span // 1000)
        self.stride_spin.setValue(stride)
        self._update_frame_summary()

    def _frame_args(self) -> Dict[str, Any]:
        mode = self.window_mode_combo.currentIndex()
        if mode == 1:
            f = self.single_frame_spin.value()
            return {"start": f, "stop": f + 1, "stride": 1}
        if mode == 2 and self.session is not None:
            s_idx, e_idx = self.session.frame_range_for_time_window(
                self.t_start_spin.value(), self.t_end_spin.value()
            )
            return {"start": s_idx, "stop": e_idx, "stride": self.stride_spin.value()}
        stop_v = self.stop_spin.value()
        return {
            "start": self.start_spin.value(),
            "stop": stop_v if stop_v > 0 else None,
            "stride": self.stride_spin.value(),
        }

    def _expand_ca_only_selection(self, indices: np.ndarray, heavy_only: bool = False) -> np.ndarray:
        """If selection consists purely of C-alpha atoms (default receptor alignment group),
        expand to full residue atoms/heavy atoms for physically accurate SASA and contacts."""
        assert self.session is not None
        if len(indices) == 0:
            return indices
        if all(self.session.atoms_info[int(i)].name == "CA" for i in indices):
            res_ids = sorted(set(int(self.session.atom_resindex[int(i)]) for i in indices))
            return self.session.get_atoms_for_residues(res_ids, heavy_only=heavy_only)
        return indices

    def _selected_residues_or_group_b(self) -> list:
        assert self.session is not None
        sel_res = self.selection_panel.selected_resindices()
        if not sel_res:
            sel_res = sorted(set(int(self.session.atom_resindex[i]) for i in self.selection_panel.group_b_indices))
        return sel_res

    def _launch_task(self, task_name: str, fn: Callable[[], Dict[str, Any]], on_done: Callable[[Dict[str, Any]], None]) -> None:
        if not self.session:
            QMessageBox.warning(self, "No Session", "Please load a topology and trajectory first.")
            return
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Busy", "Another analysis is currently running.")
            return

        self.session.unwrap_pbc = self.unwrap_chk.isChecked()
        self.status_lbl.setText(f"Running {task_name}...")
        self._worker = AnalysisWorker(fn)
        self._worker.finished_ok.connect(lambda res: self._on_task_done(task_name, res, on_done))
        self._worker.failed.connect(self._on_task_failed)
        self._worker.start()

    def _on_task_done(self, task_name: str, res: Dict[str, Any], on_done: Callable[[Dict[str, Any]], None]) -> None:
        self._refresh_gpu_badge()
        self._last_params = {
            "task_name": task_name,
            "topology_path": self.session.topology_path if self.session else "",
            "trajectory_path": self.session.trajectory_path if self.session else None,
            "dt_override_ps": self.session.dt_override_ps if self.session else None,
            "unwrap_pbc": self.unwrap_chk.isChecked(),
            "frame_args": self._frame_args(),
            "group_a_label": self.selection_panel.group_a_label,
            "group_b_label": self.selection_panel.group_b_label,
            "group_a_indices": self.selection_panel.group_a_indices,
            "group_b_indices": self.selection_panel.group_b_indices,
            "backend": res.get("backend", ""),
        }
        on_done(res)
        extra = ""
        if self._last_df is not None and len(self._last_df) > 2000:
            extra = f" (table preview: first 2000 of {len(self._last_df)} rows; full data plotted & exported)"
        self.status_lbl.setText(f"Done: {task_name} [{res.get('backend', '')}]{extra}")

    def _on_task_failed(self, msg: str) -> None:
        self.status_lbl.setText("Error.")
        QMessageBox.critical(self, "Analysis Failed", msg)

    def _set_result_dataframe(self, df: pd.DataFrame) -> None:
        self._last_df = df
        preview = df.head(2000)
        self.result_table.setUpdatesEnabled(False)
        try:
            self.result_table.setRowCount(len(preview))
            self.result_table.setColumnCount(len(preview.columns))
            self.result_table.setHorizontalHeaderLabels([str(c) for c in preview.columns])
            for r in range(len(preview)):
                for c, col in enumerate(preview.columns):
                    val = preview.iloc[r, c]
                    txt = f"{val:.4f}" if isinstance(val, (float, np.floating)) else str(val)
                    self.result_table.setItem(r, c, QTableWidgetItem(txt))
        finally:
            self.result_table.setUpdatesEnabled(True)

    # --- Analysis Runners ---
    def _run_rmsd(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        idx_b = self.selection_panel.group_b_indices
        mode_idx = self.rmsd_mode.currentIndex()
        fargs = self._frame_args()
        ref_f = self.rmsd_ref_spin.value()

        if mode_idx == 4:
            def job_lp():
                return mdtraj_analyses.compute_lprmsd_symmetry(self.session, idx_a, ref_frame=ref_f, superpose=True, **fargs)

            def finish_lp(res):
                self.plot_widget.plot_lines(
                    f"MDTraj Symmetry-Aware LP-RMSD ({self.selection_panel.group_a_label}) | mean={res['mean_A']:.3f} ± {res['std_A']:.3f} Å",
                    "Time (ps)", "LP-RMSD (Å)", [("LP-RMSD (Å)", res["times_ps"], res["lprmsd_A"])]
                )
                self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], "lprmsd_A": res["lprmsd_A"]}))

            self._launch_task("LP-RMSD (MDTraj)", job_lp, finish_lp)
            return

        if mode_idx == 0:
            fit_idx, calc_idx, superpose = idx_b, idx_a, True
        elif mode_idx == 1:
            fit_idx, calc_idx, superpose = idx_a, idx_a, True
        elif mode_idx == 2:
            fit_idx, calc_idx, superpose = idx_b, idx_b, True
        else:
            fit_idx, calc_idx, superpose = idx_a, idx_a, False

        mw = self.rmsd_mass_chk.isChecked()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_rmsd_trajectory,
                backend,
                self.session, fit_idx, calc_idx, ref_frame=ref_f, mass_weighted=mw, superpose=superpose, **fargs,
            )

        def finish(res):
            t, r = res["times_ps"], res["rmsd_A"]
            self.plot_widget.plot_lines(
                f"RMSD ({self.rmsd_mode.currentText()}) | mean={res['mean_A']:.3f} ± {res['std_A']:.3f} Å",
                "Time (ps)", "RMSD (Å)", [("RMSD (Å)", t, r)],
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": t, "rmsd_A": r}))

        self._launch_task("RMSD", job, finish)

    def _resolve_target_indices(self, target_label: str) -> np.ndarray:
        """Resolve a named target selection (Protein All/Heavy/CA, Group A, Group B, Complex) into 0-based atom indices."""
        assert self.session is not None
        if target_label == "Protein (All Atoms)":
            prot_res = [r.resindex for r in self.session.get_residues_by_category(["protein"])]
            idx = self.session.get_atoms_for_residues(prot_res, heavy_only=False)
            if len(idx) == 0:
                raise ValueError("No protein residues found in loaded topology; select Group A or Group B.")
            return idx
        if target_label == "Protein (Heavy Atoms)":
            prot_res = [r.resindex for r in self.session.get_residues_by_category(["protein"])]
            idx = self.session.get_atoms_for_residues(prot_res, heavy_only=True)
            if len(idx) == 0:
                raise ValueError("No protein residues found in loaded topology; select Group A or Group B.")
            return idx
        if target_label == "Protein (Cα)":
            idx = self.session.select_indices("protein and name CA")
            if len(idx) == 0:
                raise ValueError("No protein C-alpha atoms found in loaded topology; select Group A or Group B.")
            return idx
        if target_label == "Group A + Group B (Complex)":
            return np.unique(
                np.concatenate([self.selection_panel.group_a_indices, self.selection_panel.group_b_indices])
            ).astype(np.int32)
        if target_label.startswith("Group A"):
            return self.selection_panel.group_a_indices
        return self.selection_panel.group_b_indices

    def _run_rmsf(self) -> None:
        assert self.session is not None
        target_label = self.rmsf_target.currentText()
        try:
            calc_idx = self._resolve_target_indices(target_label)
        except ValueError as exc:
            QMessageBox.warning(self, "Selection Error", str(exc))
            return

        if target_label.startswith("Protein"):
            ca = self.session.select_indices("protein and name CA")
            fit_idx = ca if len(ca) >= 3 else calc_idx
        else:
            fit_idx = self.selection_panel.group_b_indices
            if len(fit_idx) < 3:
                fit_idx = calc_idx

        ref_mode = self.rmsf_ref_mode.currentText()
        mw = self.rmsf_mass_chk.isChecked()
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_rmsf_per_residue,
                backend,
                self.session, fit_idx, calc_idx, ref_mode=ref_mode, mass_weighted=mw, **fargs,
            )

        def finish(res):
            if len(res["resindices"]) <= 1 and len(res["atom_indices"]) > 1:
                self.plot_widget.plot_bars(
                    f"Per-Atom RMSF ({target_label}, ref={ref_mode})",
                    "Atom", "RMSF (Å)", res["atom_labels"], res["atom_rmsf_A"],
                )
                self._set_result_dataframe(
                    pd.DataFrame({
                        "atom_index": res["atom_indices"],
                        "atom": res["atom_labels"],
                        "rmsf_A": res["atom_rmsf_A"],
                    })
                )
            else:
                self.plot_widget.plot_bars(
                    f"Per-Residue RMSF ({target_label}, ref={ref_mode})",
                    "Residue", "RMSF (Å)", res["res_labels"], res["res_rmsf_A"],
                )
                self._set_result_dataframe(
                    pd.DataFrame({
                        "resid": res["resids"],
                        "residue": res["res_labels"],
                        "rmsf_A": res["res_rmsf_A"],
                    })
                )

        self._launch_task("Per-Residue RMSF", job, finish)

    def _run_rg(self) -> None:
        assert self.session is not None
        target_label = self.rg_target.currentText()
        try:
            target_idx = self._resolve_target_indices(target_label)
        except ValueError as exc:
            QMessageBox.warning(self, "Selection Error", str(exc))
            return

        mw = self.rmsf_mass_chk.isChecked()
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_radius_of_gyration,
                backend,
                self.session, target_idx, mass_weighted=mw, **fargs,
            )

        def finish(res):
            self.plot_widget.plot_lines(
                f"Radius of Gyration ({target_label}) | mean={res['mean_A']:.3f} ± {res['std_A']:.3f} Å",
                "Time (ps)", "Rg (Å)", [("Rg (Å)", res["times_ps"], res["rg_A"])],
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], "rg_A": res["rg_A"]}))

        self._launch_task("Radius of Gyration", job, finish)

    def _run_shape_descriptors(self) -> None:
        assert self.session is not None
        target_label = self.rg_target.currentText()
        try:
            target_idx = self._resolve_target_indices(target_label)
        except ValueError as exc:
            QMessageBox.warning(self, "Selection Error", str(exc))
            return
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_shape_descriptors(self.session, target_idx, **fargs)

        def finish(res):
            t = res["times_ps"]
            self.plot_widget.plot_lines(
                f"MDTraj Shape Tensor ({target_label})",
                "Time (ps)", "Value",
                [
                    ("Rg (Å)", t, res["rg_A"]),
                    ("Anisotropy κ²", t, res["anisotropy_kappa2"]),
                ],
            )
            self._set_result_dataframe(pd.DataFrame({
                "time_ps": t,
                "rg_A": res["rg_A"],
                "asphericity_A2": res["asphericity_A2"],
                "acylindricity_A2": res["acylindricity_A2"],
                "anisotropy_kappa2": res["anisotropy_kappa2"],
                "pm1_A2": res["principal_moments_A2"][:, 0],
                "pm2_A2": res["principal_moments_A2"][:, 1],
                "pm3_A2": res["principal_moments_A2"][:, 2],
            }))

        self._launch_task("Shape Descriptors (MDTraj)", job, finish)

    def _run_density(self) -> None:
        assert self.session is not None
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_system_density(self.session, **fargs)

        def finish(res):
            self.plot_widget.plot_lines(
                f"MDTraj System Density | mean={res['mean_kg_m3']:.2f} ± {res['std_kg_m3']:.2f} kg/m³",
                "Time (ps)", "Density (kg/m³)", [("Density", res["times_ps"], res["density_kg_m3"])]
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], "density_kg_m3": res["density_kg_m3"]}))

        self._launch_task("Box Density (MDTraj)", job, finish)

    def _run_contacts(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        idx_b = self._expand_ca_only_selection(self.selection_panel.group_b_indices, heavy_only=True)
        cutoff = self.contact_cutoff_spin.value()
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_ligand_atom_residue_contacts,
                backend,
                self.session, idx_a, idx_b, cutoff_A=cutoff, **fargs,
            )

        def finish(res):
            mat = res["contact_freq_atom_res"]
            active_cols = np.where(res["res_contact_freq"] > 0.0)[0]
            if len(active_cols) == 0:
                active_cols = np.arange(min(25, len(res["res_labels"])))
            sub_mat = mat[:, active_cols]
            sub_res_labels = [res["res_labels"][i] for i in active_cols]

            self.plot_widget.plot_heatmap(
                f"Ligand-Atom ↔ Receptor-Residue Contact Frequency (≤ {cutoff:.1f} Å)",
                "Receptor Residue", "Ligand Atom", sub_mat,
                x_labels=sub_res_labels, y_labels=res["ligand_atom_labels"],
                cmap_name="viridis", levels=(0.0, 1.0),
            )
            rows = []
            for r_i, r_lbl in enumerate(res["res_labels"]):
                if res["res_contact_freq"][r_i] > 0:
                    best_atom_slot = int(np.argmax(mat[:, r_i]))
                    rows.append({
                        "residue": r_lbl,
                        "contact_freq": float(res["res_contact_freq"][r_i]),
                        "top_ligand_atom": res["ligand_atom_labels"][best_atom_slot],
                        "top_atom_contact_freq": float(mat[best_atom_slot, r_i]),
                        "top_atom_mean_dist_A": float(res["mean_dist_atom_res_A"][best_atom_slot, r_i]),
                    })
            df = pd.DataFrame(rows).sort_values("contact_freq", ascending=False) if rows else pd.DataFrame(
                {"residue": res["res_labels"], "contact_freq": res["res_contact_freq"]}
            )
            self._set_result_dataframe(df)

        self._launch_task("Ligand-Atom Contacts", job, finish)

    def _run_pair_distance(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        idx_b = self.selection_panel.group_b_indices
        mode = self.dist_mode_combo.currentText()
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_pair_distance_timeseries,
                backend,
                self.session, idx_a, idx_b, mode=mode, **fargs,
            )

        def finish(res):
            self.plot_widget.plot_lines(
                f"Group A ↔ Group B Distance ({mode.upper()}) | mean={res['mean_A']:.3f} ± {res['std_A']:.3f} Å",
                "Time (ps)", "Distance (Å)", [(f"{mode.upper()} distance (Å)", res["times_ps"], res["distance_A"])],
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], "distance_A": res["distance_A"]}))

        self._launch_task("Pair Distance", job, finish)

    def _run_mdtraj_residue_contacts(self) -> None:
        assert self.session is not None
        sel_res = self.selection_panel.selected_resindices()
        if len(sel_res) < 2:
            sel_res = sorted(
                set(int(self.session.atom_resindex[i]) for i in self.selection_panel.group_a_indices)
                | set(int(self.session.atom_resindex[i]) for i in self.selection_panel.group_b_indices)
            )
        scheme = self.mdtraj_contact_scheme.currentText()
        cutoff = self.contact_cutoff_spin.value()
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_mdtraj_residue_contacts(
                self.session, sel_res, scheme=scheme, cutoff_A=cutoff, **fargs
            )

        def finish(res):
            self.plot_widget.plot_heatmap(
                f"MDTraj Residue-Residue Contact Frequency ({scheme}, ≤ {cutoff:.1f} Å)",
                "Residue", "Residue", res["contact_freq_matrix"],
                x_labels=res["res_labels"], y_labels=res["res_labels"],
                cmap_name="viridis", levels=(0.0, 1.0),
            )
            self._set_result_dataframe(pd.DataFrame(res["mean_dist_matrix_A"], columns=res["res_labels"]))

        self._launch_task("MDTraj Residue Contacts", job, finish)

    def _run_neighbors_count(self) -> None:
        assert self.session is not None
        q_idx = self.selection_panel.group_a_indices
        h_idx = self.selection_panel.group_b_indices
        cutoff = self.contact_cutoff_spin.value()
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_mdtraj_neighbors_count(
                self.session, q_idx, h_idx, cutoff_A=cutoff, **fargs
            )

        def finish(res):
            self.plot_widget.plot_lines(
                f"MDTraj Neighbors of Group A in Group B (≤ {cutoff:.1f} Å) | mean={res['mean_count']:.2f}",
                "Time (ps)", "Atom Count", [("Neighbors", res["times_ps"], res["neighbor_counts"])]
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], "neighbor_count": res["neighbor_counts"]}))

        self._launch_task("Neighbor Coordination (MDTraj)", job, finish)

    def _run_native_contacts_q(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        idx_b = self.selection_panel.group_b_indices
        rad = self.contact_cutoff_spin.value()
        ref_f = self.rmsd_ref_spin.value()
        fargs = self._frame_args()

        def job():
            return mda_analyses.compute_native_contacts_q(
                self.session, idx_a, idx_b, method="soft_cut", radius_A=rad, ref_frame=ref_f, **fargs
            )

        def finish(res):
            self.plot_widget.plot_lines(
                f"Native Contacts Q(t) (radius={rad:.1f} Å) | mean Q={res['mean_q']:.3f}",
                "Time (ps)", "Q(t)", [("Q(t)", res["times_ps"], res["q_fraction"])]
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], "Q_fraction": res["q_fraction"]}))

        self._launch_task("Native Contacts Q(t)", job, finish)

    def _fill_geom_from_inspector(self) -> None:
        chosen = []
        for row, a in enumerate(self.selection_panel._inspected_atoms):
            item = self.selection_panel.atom_table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                chosen.append(str(a.index))
        if chosen:
            self.geom_atoms_edit.setText(",".join(chosen[:4]))

    def _run_custom_geometry(self) -> None:
        assert self.session is not None
        raw = self.geom_atoms_edit.text().strip()
        try:
            atoms = [int(tok.strip()) for tok in raw.replace(" ", ",").split(",") if tok.strip()]
        except ValueError:
            QMessageBox.warning(self, "Invalid Indices", "Enter 2, 3, or 4 integer atom indices.")
            return
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_custom_geometry_mdtraj(self.session, atoms, **fargs)

        def finish(res):
            self.plot_widget.plot_lines(
                f"{res['kind']}: {res['description']} | mean={res['mean']:.2f} ± {res['std']:.2f} {res['unit']}",
                "Time (ps)", f"{res['kind']} ({res['unit']})",
                [(res["kind"], res["times_ps"], res["values"])],
            )
            self._set_result_dataframe(pd.DataFrame({"time_ps": res["times_ps"], res["kind"]: res["values"]}))

        self._launch_task("Custom Atom Geometry (MDTraj)", job, finish)

    def _on_hb_engine_changed(self, idx: int) -> None:
        if idx == 0:
            self.hb_dist_spin.setEnabled(True)
            self.hb_ang_spin.setEnabled(True)
            self.hb_dist_spin.setValue(3.5)
            self.hb_ang_spin.setValue(150.0)
        elif idx == 1:
            self.hb_dist_spin.setEnabled(True)
            self.hb_ang_spin.setEnabled(True)
            self.hb_dist_spin.setValue(2.5)
            self.hb_ang_spin.setValue(120.0)
        else:
            self.hb_dist_spin.setEnabled(False)
            self.hb_ang_spin.setEnabled(False)

    def _run_hbonds(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        idx_b = self.selection_panel.group_b_indices
        if self.hb_expand_res_chk.isChecked():
            res_a = sorted(set(int(self.session.atom_resindex[i]) for i in idx_a))
            res_b = sorted(set(int(self.session.atom_resindex[i]) for i in idx_b))
            if res_a:
                idx_a = self.session.get_atoms_for_residues(res_a, heavy_only=False)
            if res_b:
                idx_b = self.session.get_atoms_for_residues(res_b, heavy_only=False)
        dist = self.hb_dist_spin.value()
        ang = self.hb_ang_spin.value()
        eng_idx = self.hb_engine_combo.currentIndex()
        fargs = self._frame_args()

        def job():
            if eng_idx == 0:
                return mda_analyses.compute_hbonds_between(
                    self.session, idx_a, idx_b, d_a_cutoff_A=dist, angle_cutoff_deg=ang, **fargs
                )
            method = "baker_hubbard" if eng_idx == 1 else "wernet_nilsson"
            return mdtraj_analyses.compute_mdtraj_hbonds(
                self.session, idx_a, idx_b, method=method, distance_cutoff_A=dist, angle_cutoff_deg=ang, **fargs
            )

        def finish(res):
            self.plot_widget.plot_lines(
                f"Hydrogen Bonds ({res['backend']}) | mean={res['mean_hbonds']:.2f}",
                "Time (ps)", "H-Bond Count", [("H-Bonds", res["times_ps"], res["counts"])],
            )
            df = pd.DataFrame(res["pairs"]) if res["pairs"] else pd.DataFrame(
                {"time_ps": res["times_ps"], "hbond_count": res["counts"]}
            )
            self._set_result_dataframe(df)

        self._launch_task("Hydrogen Bonds", job, finish)

    def _run_rdf(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        idx_b = self.selection_panel.group_b_indices
        rmax = self.rdf_rmax_spin.value()
        fargs = self._frame_args()

        def job():
            return mda_analyses.compute_rdf(self.session, idx_a, idx_b, r_max_A=rmax, **fargs)

        def finish(res):
            self.plot_widget.plot_lines(
                f"Radial Distribution Function g(r) ({self.selection_panel.group_a_label} → {self.selection_panel.group_b_label})",
                "r (Å)", "g(r)", [("g(r)", res["bins_A"], res["g_r"])],
            )
            self._set_result_dataframe(pd.DataFrame({"r_A": res["bins_A"], "g_r": res["g_r"]}))

        self._launch_task("RDF", job, finish)

    def _run_msd(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        mtype = self.msd_type_combo.currentText()
        fargs = self._frame_args()

        def job():
            return mda_analyses.compute_msd_diffusion(self.session, idx_a, msd_type=mtype, **fargs)

        def finish(res):
            self.plot_widget.plot_lines(
                f"Einstein MSD ({mtype}) | D = {res['diffusion_A2_ps']:.4g} Å²/ps ({res['diffusion_cm2_s']:.4g} cm²/s)",
                "Lag Time (ps)", "MSD (Å²)", [("MSD", res["lag_times_ps"], res["msd_A2"])],
            )
            self._set_result_dataframe(pd.DataFrame({"lag_time_ps": res["lag_times_ps"], "msd_A2": res["msd_A2"]}))

        self._launch_task("MSD & Diffusion", job, finish)

    def _run_sasa(self) -> None:
        assert self.session is not None
        rec_idx = self._expand_ca_only_selection(self.selection_panel.group_b_indices, heavy_only=False)
        lig_idx = self.selection_panel.group_a_indices if self.sasa_include_lig.isChecked() else None
        if lig_idx is not None and len(np.intersect1d(rec_idx, lig_idx)) > 0:
            # Apo protein / overlapping groups: fall back to receptor-only SASA cleanly
            lig_idx = None
        probe = self.sasa_probe_spin.value()
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_sasa_and_burial(
                self.session, rec_idx, ligand_indices=lig_idx, probe_radius_A=probe, **fargs
            )

        def finish(res):
            if res["res_delta_sasa_mean_A2"] is not None:
                self.plot_widget.plot_bars(
                    "Per-Residue Buried Surface Area ΔSASA (Free − Complex)",
                    "Residue", "ΔSASA (Å²)", res["res_labels"], res["res_delta_sasa_mean_A2"],
                )
                df = pd.DataFrame({
                    "residue": res["res_labels"],
                    "mean_bound_sasa_A2": res["res_sasa_mean_A2"],
                    "mean_delta_sasa_A2": res["res_delta_sasa_mean_A2"],
                })
            else:
                self.plot_widget.plot_bars(
                    "Per-Residue SASA", "Residue", "SASA (Å²)", res["res_labels"], res["res_sasa_mean_A2"],
                )
                df = pd.DataFrame({"residue": res["res_labels"], "mean_sasa_A2": res["res_sasa_mean_A2"]})
            self._set_result_dataframe(df)

        self._launch_task("SASA / ΔSASA", job, finish)

    def _run_dssp(self) -> None:
        assert self.session is not None
        sel_res = self._selected_residues_or_group_b()
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_dssp_per_residue(self.session, sel_res, **fargs)

        def finish(res):
            time_lbls = [f"{t:.0f}" for t in res["times_ps"]]
            self.plot_widget.plot_heatmap(
                "DSSP Secondary Structure (2=Helix, 1=Strand, 0=Coil)",
                "Time (ps)", "Residue", res["dssp_numeric"].T,
                x_labels=time_lbls, y_labels=res["res_labels"], cmap_name="plasma", levels=(-1.0, 2.0),
            )
            self._set_result_dataframe(pd.DataFrame({
                "residue": res["res_labels"],
                "helix_pct": res["helix_pct"],
                "strand_pct": res["strand_pct"],
                "coil_pct": res["coil_pct"],
            }))

        self._launch_task("DSSP", job, finish)

    def _run_dihedrals(self) -> None:
        assert self.session is not None
        sel_res = self._selected_residues_or_group_b()[:8]
        ang_type = self.dihed_combo.currentText()
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_residue_dihedrals(self.session, sel_res, angle_type=ang_type, **fargs)

        def finish(res):
            t = res["times_ps"]
            ang = res["angles_deg"]
            series = [(lbl, t, ang[:, c]) for c, lbl in enumerate(res["labels"][:6])]
            self.plot_widget.plot_lines(f"Residue {ang_type.upper()} Dihedral Angles", "Time (ps)", "Angle (°)", series)
            data = {"time_ps": t}
            for c, lbl in enumerate(res["labels"]):
                data[lbl] = ang[:, c]
            self._set_result_dataframe(pd.DataFrame(data))

        self._launch_task(f"Dihedrals ({ang_type})", job, finish)

    def _run_ramachandran(self) -> None:
        assert self.session is not None
        sel_res = self._selected_residues_or_group_b()
        fargs = self._frame_args()
        show_all = self.rama_all_frames_chk.isChecked()

        def job():
            return mdtraj_analyses.compute_ramachandran(self.session, sel_res, **fargs)

        def finish(res):
            self.plot_widget.plot_ramachandran(
                f"Ramachandran ({res['n_residues']} res) | Favoured {res['favoured_pct']:.1f}% | Allowed {res['allowed_pct']:.1f}% | Outlier {res['outlier_pct']:.1f}%",
                res["phi_deg"],
                res["psi_deg"],
                res["regions"],
                res["rama_grid"],
                res["favoured_pct"],
                res["allowed_pct"],
                res["outlier_pct"],
            )
            if show_all:
                self._set_result_dataframe(pd.DataFrame({
                    "residue": res["residue_labels"],
                    "time_ps": res["times_ps"],
                    "phi_deg": res["phi_deg"],
                    "psi_deg": res["psi_deg"],
                    "region": res["regions"],
                }))
            else:
                df_sum = pd.DataFrame(res["per_residue_summary"]).sort_values("outlier_pct", ascending=False)
                self._set_result_dataframe(df_sum)

        self._launch_task("Ramachandran (MDTraj)", job, finish)

    def _run_j3_couplings(self) -> None:
        assert self.session is not None
        sel_res = self._selected_residues_or_group_b()
        ctype = self.j3_combo.currentText()
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_nmr_j3_couplings(self.session, sel_res, coupling_type=ctype, **fargs)

        def finish(res):
            self.plot_widget.plot_bars(
                f"MDTraj NMR ³J({ctype}) Couplings (Bax2007)",
                "Residue", "³J (Hz)", res["res_labels"], res["mean_J_Hz"],
            )
            self._set_result_dataframe(pd.DataFrame({
                "residue": res["res_labels"],
                "mean_J_Hz": res["mean_J_Hz"],
                "std_J_Hz": res["std_J_Hz"],
            }))

        self._launch_task(f"NMR 3J({ctype})", job, finish)

    def _run_dccm(self) -> None:
        assert self.session is not None
        idx_b = self.selection_panel.group_b_indices
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_dccm,
                backend,
                self.session, idx_b, idx_b, **fargs,
            )

        def finish(res):
            self.plot_widget.plot_heatmap(
                "Dynamic Cross-Correlation Matrix (DCCM)", "Node", "Node", res["dccm"],
                x_labels=res["labels"], y_labels=res["labels"], cmap_name="coolwarm", levels=(-1.0, 1.0),
            )
            self._set_result_dataframe(pd.DataFrame(res["dccm"], columns=res["labels"]))

        self._launch_task("DCCM", job, finish)

    def _run_pca_fel(self) -> None:
        assert self.session is not None
        idx_b = self.selection_panel.group_b_indices
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            return cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_pca_and_fel,
                backend,
                self.session, idx_b, idx_b, **fargs,
            )

        def finish(res):
            var = res["explained_variance_ratio"] * 100.0
            v1 = var[0] if len(var) > 0 else 0.0
            v2 = var[1] if len(var) > 1 else 0.0
            self.plot_widget.plot_heatmap(
                f"2D Free Energy Landscape (PC1={v1:.1f}%, PC2={v2:.1f}% variance) [kcal/mol]",
                "PC1 Bin", "PC2 Bin", res["fel_kcal_mol"].T, cmap_name="viridis",
            )
            proj = res["projections"]
            data = {"time_ps": res["times_ps"]}
            for k in range(proj.shape[1]):
                data[f"PC{k+1}"] = proj[:, k]
            self._set_result_dataframe(pd.DataFrame(data))

        self._launch_task("PCA & FEL (CUDA)", job, finish)

    def _run_pairwise_rmsd(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        cut = self.cluster_cut_spin.value()
        fargs = self._frame_args()
        backend = self.backend_combo.currentText()

        def job():
            pw = cuda_engine.execute_with_cpu_fallback(
                cuda_engine.compute_pairwise_rmsd_matrix,
                backend,
                self.session, idx_a, **fargs,
            )
            cl = cuda_engine.cluster_pairwise_rmsd_gromos(pw["rmsd_matrix_A"], pw["times_ps"], cutoff_A=cut)
            pw["clusters"] = cl["clusters"]
            pw["frame_cluster_ids"] = cl["frame_cluster_ids"]
            return pw

        def finish(res):
            mat = res["rmsd_matrix_A"]
            n_cl = len(res["clusters"])
            top_pop = res["clusters"][0]["population_pct"] if n_cl else 0.0
            time_lbls = [f"{t:.0f}" for t in res["times_ps"]]
            self.plot_widget.plot_heatmap(
                f"All-to-All RMSD & GROMOS Clusters (n={n_cl}, top={top_pop:.1f}%)",
                "Time (ps)", "Time (ps)", mat, x_labels=time_lbls, y_labels=time_lbls, cmap_name="magma",
            )
            self._set_result_dataframe(pd.DataFrame(res["clusters"]))

        self._launch_task("Pairwise RMSD & Clustering", job, finish)

    def _run_drid(self) -> None:
        assert self.session is not None
        idx_a = self.selection_panel.group_a_indices
        fargs = self._frame_args()

        def job():
            return mdtraj_analyses.compute_mdtraj_drid(self.session, idx_a, **fargs)

        def finish(res):
            self.plot_widget.plot_lines(
                f"MDTraj DRID Conformational Drift ({res['n_features']} features)",
                "Time (ps)", "DRID L2 Distance", [("DRID drift", res["times_ps"], res["drid_drift_from_ref"])],
            )
            self._set_result_dataframe(pd.DataFrame({
                "time_ps": res["times_ps"],
                "drid_drift_from_ref": res["drid_drift_from_ref"],
            }))

        self._launch_task("DRID (MDTraj)", job, finish)

    # --- Exporters ---
    def _export_csv(self) -> None:
        if self._last_df is None:
            QMessageBox.information(self, "Nothing to Export", "Run an analysis first.")
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Results (.csv / .dat / .xvg)",
            "analysis_results.xvg",
            "Xmgrace XVG (*.xvg);;Data Table DAT (*.dat);;CSV Files (*.csv)",
        )
        if not path:
            return
        from pathlib import Path
        p = Path(path)
        if p.suffix.lower() not in {".csv", ".dat", ".xvg"}:
            if "xvg" in selected_filter.lower():
                p = p.with_suffix(".xvg")
            elif "dat" in selected_filter.lower():
                p = p.with_suffix(".dat")
            else:
                p = p.with_suffix(".csv")

        spec = self.plot_widget._last_spec or {}
        paths = script_exporter.export_table_and_metadata(
            str(p),
            self._last_df,
            self._last_params,
            title=str(spec.get("title")) if spec.get("title") else None,
            x_label=str(spec.get("x_label")) if spec.get("x_label") else None,
            y_label=str(spec.get("y_label")) if spec.get("y_label") else None,
        )
        QMessageBox.information(
            self, "Exported",
            f"Saved:\n- Data: {paths['data']}\n- Metadata: {paths['json']}\n- Repro Script: {paths['python']}",
        )

    def _update_plot_typography(self) -> None:
        self.plot_widget.set_plot_font(
            self.plot_font_combo.currentText(),
            self.plot_font_size_spin.value(),
        )

    def _export_plot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Publication Plot",
            "plot.png",
            "PNG (*.png);;TIFF (*.tif *.tiff);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path:
            return
        try:
            self.plot_widget.export_publication_figure(
                path,
                dpi=self.dpi_spin.value(),
                font_family=self.plot_font_combo.currentText(),
                font_size=self.plot_font_size_spin.value(),
            )
            QMessageBox.information(
                self,
                "Plot Saved",
                f"Saved publication figure ({self.dpi_spin.value()} DPI, {self.plot_font_combo.currentText()}) to:\n{path}",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Export Error", str(exc))

    def _extract_frames_dialog(self) -> None:
        if not self.session:
            QMessageBox.warning(self, "No Session", "Please load a structure/trajectory first.")
            return
        from PySide6.QtWidgets import QInputDialog

        try:
            fargs = self._frame_args()
            frames = self.session.frame_slice_indices(**fargs)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Frame Window", str(exc))
            return

        if len(frames) > 1:
            t_bounds = self.session.get_frame_times_ps([int(frames[0]), int(frames[-1])])
            scope_choices = [
                f"Active Window / Slice ({len(frames)} frames: #{frames[0]}..#{frames[-1]}, {t_bounds[0]:.1f}..{t_bounds[1]:.1f} ps)",
                f"First Frame of Active Window Only (Frame #{frames[0]}, {t_bounds[0]:.1f} ps)",
                f"Last Frame of Active Window Only (Frame #{frames[-1]}, {t_bounds[1]:.1f} ps)",
            ]
            scope_choice, ok = QInputDialog.getItem(self, "Frame Scope to Extract", "Frames:", scope_choices, 0, False)
            if not ok:
                return
            if scope_choice.startswith("First Frame"):
                fargs = {"start": int(frames[0]), "stop": int(frames[0]) + 1, "stride": 1}
            elif scope_choice.startswith("Last Frame"):
                fargs = {"start": int(frames[-1]), "stop": int(frames[-1]) + 1, "stride": 1}

        choices = [
            "All Non-Solvent (Solute)",
            "All Atoms",
            "Group A + Group B (Complex)",
            "Group A Only",
            "Group B Only",
        ]
        choice, ok = QInputDialog.getItem(self, "Select Atoms to Extract", "Atom subset:", choices, 0, False)
        if not ok:
            return

        if choice == "All Atoms":
            atom_idx = None
        elif choice == "Group A + Group B (Complex)":
            atom_idx = np.unique(np.concatenate([self.selection_panel.group_a_indices, self.selection_panel.group_b_indices]))
        elif choice == "Group A Only":
            atom_idx = self.selection_panel.group_a_indices
        elif choice == "Group B Only":
            atom_idx = self.selection_panel.group_b_indices
        else:
            solute_res = [r.resindex for r in self.session.get_residues_by_category(["protein", "nucleic", "ligand", "ion", "other"])]
            atom_idx = self.session.get_atoms_for_residues(solute_res, heavy_only=False)

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Frame(s) / Duration Coordinates",
            "extracted_frames.pdb",
            "PDB (*.pdb);;XTC (*.xtc);;DCD (*.dcd);;GRO (*.gro)",
        )
        if not path:
            return
        from pathlib import Path
        p = Path(path)
        if p.suffix.lower() not in {".pdb", ".xtc", ".dcd", ".gro"}:
            if "xtc" in selected_filter.lower():
                p = p.with_suffix(".xtc")
            elif "dcd" in selected_filter.lower():
                p = p.with_suffix(".dcd")
            elif "gro" in selected_filter.lower():
                p = p.with_suffix(".gro")
            else:
                p = p.with_suffix(".pdb")

        try:
            self.session.unwrap_pbc = self.unwrap_chk.isChecked()
            n_written = self.session.export_frames(str(p), atom_indices=atom_idx, **fargs)
            QMessageBox.information(self, "Extracted", f"Wrote {n_written} frame(s) ({choice}) to:\n{p}")
        except Exception as exc:
            QMessageBox.critical(self, "Extract Error", str(exc))
