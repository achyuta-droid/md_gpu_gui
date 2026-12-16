"""Interactive Residue Selector and Ligand/Residue Atom Inspector panel."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from md_gpu_gui.core.session import AtomInfo, ResidueInfo, TrajectorySession


class SelectionPanel(QWidget):
    """Left panel for residue browsing, ligand atom inspection, and Group A / B assignment."""

    selectionsChanged = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.session: Optional[TrajectorySession] = None
        self._filtered_residues: List[ResidueInfo] = []
        self._inspected_atoms: List[AtomInfo] = []

        self.group_a_indices: np.ndarray = np.array([], dtype=np.int32)
        self.group_b_indices: np.ndarray = np.array([], dtype=np.int32)
        self.group_a_label: str = "None"
        self.group_b_label: str = "None"

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- Residue Browser ---
        res_box = QGroupBox("1. Residue & Ligand Browser (Keyed by Unique ResIdx)")
        res_lay = QVBoxLayout(res_box)

        filter_row = QHBoxLayout()
        self.cat_combo = QComboBox()
        self.cat_combo.addItems(["All Non-Solvent", "Ligands", "Protein", "Nucleic", "Ions", "Solvent", "All"])
        self.cat_combo.currentTextChanged.connect(self._refresh_residue_table)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter resname, resid, chain...")
        self.search_edit.textChanged.connect(self._refresh_residue_table)
        filter_row.addWidget(self.cat_combo, 1)
        filter_row.addWidget(self.search_edit, 2)
        res_lay.addLayout(filter_row)

        self.res_table = QTableWidget(0, 6)
        self.res_table.setHorizontalHeaderLabels(["ResIdx", "Chain", "ResName", "ResID", "Type", "Atoms(Heavy)"])
        self.res_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.res_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.res_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.res_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.res_table.horizontalHeader().setStretchLastSection(True)
        self.res_table.itemSelectionChanged.connect(self._on_residue_selection_changed)
        res_lay.addWidget(self.res_table, 2)

        res_opt_row = QHBoxLayout()
        self.res_heavy_chk = QCheckBox("Heavy atoms only")
        self.res_heavy_chk.setChecked(True)
        self.btn_set_a_res = QPushButton("Set -> Group A (Ligand/Target)")
        self.btn_set_b_res = QPushButton("Set -> Group B (Receptor/Pocket)")
        self.btn_set_a_res.clicked.connect(lambda: self._assign_selected_residues("A"))
        self.btn_set_b_res.clicked.connect(lambda: self._assign_selected_residues("B"))
        res_opt_row.addWidget(self.res_heavy_chk)
        res_lay.addLayout(res_opt_row)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_set_a_res)
        btn_row.addWidget(self.btn_set_b_res)
        res_lay.addLayout(btn_row)
        root.addWidget(res_box, 3)

        # --- Ligand / Residue Atom Inspector ---
        atom_box = QGroupBox("2. Ligand & Residue Atom Inspector")
        atom_lay = QVBoxLayout(atom_box)

        quick_row = QHBoxLayout()
        self.btn_chk_all = QPushButton("Check All")
        self.btn_chk_heavy = QPushButton("Heavy Only")
        self.btn_chk_polar = QPushButton("Polar (N/O/S/F)")
        self.btn_chk_none = QPushButton("Clear")
        self.btn_chk_all.clicked.connect(lambda: self._check_atoms_by("all"))
        self.btn_chk_heavy.clicked.connect(lambda: self._check_atoms_by("heavy"))
        self.btn_chk_polar.clicked.connect(lambda: self._check_atoms_by("polar"))
        self.btn_chk_none.clicked.connect(lambda: self._check_atoms_by("none"))
        for b in (self.btn_chk_all, self.btn_chk_heavy, self.btn_chk_polar, self.btn_chk_none):
            quick_row.addWidget(b)
        atom_lay.addLayout(quick_row)

        self.atom_table = QTableWidget(0, 7)
        self.atom_table.setHorizontalHeaderLabels(["Use", "Idx", "Name", "Elem", "Mass", "Charge", "Heavy"])
        self.atom_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.atom_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.atom_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.atom_table.horizontalHeader().setStretchLastSection(True)
        atom_lay.addWidget(self.atom_table, 2)

        assign_atom_row = QHBoxLayout()
        self.btn_atom_to_a = QPushButton("Checked Atoms -> Group A")
        self.btn_atom_to_b = QPushButton("Checked Atoms -> Group B")
        self.btn_atom_to_a.clicked.connect(lambda: self._assign_checked_atoms("A"))
        self.btn_atom_to_b.clicked.connect(lambda: self._assign_checked_atoms("B"))
        assign_atom_row.addWidget(self.btn_atom_to_a)
        assign_atom_row.addWidget(self.btn_atom_to_b)
        atom_lay.addLayout(assign_atom_row)
        root.addWidget(atom_box, 3)

        # --- MDAnalysis Selection Expression & Active Verification ---
        expr_box = QGroupBox("3. Custom MDAnalysis Expression & Verified Groups")
        expr_lay = QVBoxLayout(expr_box)
        expr_row = QHBoxLayout()
        self.expr_edit = QLineEdit()
        self.expr_edit.setPlaceholderText("e.g. protein and name CA  |  around 5.0 resname LIG")
        self.btn_expr_a = QPushButton("-> A")
        self.btn_expr_b = QPushButton("-> B")
        self.btn_expr_a.clicked.connect(lambda: self._eval_expr("A"))
        self.btn_expr_b.clicked.connect(lambda: self._eval_expr("B"))
        expr_row.addWidget(self.expr_edit, 1)
        expr_row.addWidget(self.btn_expr_a)
        expr_row.addWidget(self.btn_expr_b)
        expr_lay.addLayout(expr_row)

        self.lbl_group_a = QLabel("Group A: (none)")
        self.lbl_group_b = QLabel("Group B: (none)")
        self.lbl_group_a.setWordWrap(True)
        self.lbl_group_b.setWordWrap(True)
        self.lbl_group_a.setStyleSheet("color: #2563eb; font-weight: 600;")
        self.lbl_group_b.setStyleSheet("color: #059669; font-weight: 600;")
        expr_lay.addWidget(self.lbl_group_a)
        expr_lay.addWidget(self.lbl_group_b)
        root.addWidget(expr_box, 1)

    def set_session(self, session: TrajectorySession) -> None:
        self.session = session
        self._refresh_residue_table()
        self._auto_populate_defaults()

    def _auto_populate_defaults(self) -> None:
        if not self.session:
            return
        ligands = self.session.get_residues_by_category(["ligand"])
        protein = self.session.get_residues_by_category(["protein"])

        if ligands:
            lig_res = [ligands[0].resindex]
            self.group_a_indices = self.session.get_atoms_for_residues(lig_res, heavy_only=True)
            self.group_a_label = f"{ligands[0].label} (heavy)"
            self._populate_atom_inspector(lig_res)
        elif protein:
            self.group_a_indices = self.session.select_indices("protein and name CA")
            self.group_a_label = "protein and name CA"
            self._populate_atom_inspector([protein[0].resindex])
        else:
            self.group_a_indices = np.arange(min(10, self.session.n_atoms), dtype=np.int32)
            self.group_a_label = "first atoms"

        if protein:
            ca = self.session.select_indices("protein and name CA")
            self.group_b_indices = ca if len(ca) >= 3 else self.session.get_atoms_for_residues([r.resindex for r in protein], heavy_only=True)
            self.group_b_label = "protein and name CA" if len(ca) >= 3 else "protein (heavy)"
        else:
            self.group_b_indices = np.arange(self.session.n_atoms, dtype=np.int32)
            self.group_b_label = "all"

        self._update_group_labels()
        self.selectionsChanged.emit()

    def _refresh_residue_table(self) -> None:
        if not self.session:
            self.res_table.setRowCount(0)
            return

        cat = self.cat_combo.currentText()
        cat_map = {
            "All Non-Solvent": {"protein", "nucleic", "ligand", "ion", "other"},
            "Ligands": {"ligand"},
            "Protein": {"protein"},
            "Nucleic": {"nucleic"},
            "Ions": {"ion"},
            "Solvent": {"solvent"},
            "All": {"protein", "nucleic", "ligand", "ion", "solvent", "other"},
        }
        allowed = cat_map.get(cat, {"protein", "nucleic", "ligand"})
        query = self.search_edit.text().strip().lower()

        filtered = []
        for r in self.session.residues_info:
            if r.category not in allowed:
                continue
            if query and query not in r.label.lower() and query not in r.category.lower():
                continue
            filtered.append(r)

        self._filtered_residues = filtered[:5000]
        self.res_table.setUpdatesEnabled(False)
        try:
            self.res_table.setRowCount(len(self._filtered_residues))
            for row, r in enumerate(self._filtered_residues):
                vals = [
                    str(r.resindex),
                    r.chain_id or r.segid or "-",
                    r.resname,
                    str(r.resid),
                    r.category,
                    f"{r.n_atoms} ({r.n_heavy_atoms})",
                ]
                for col, v in enumerate(vals):
                    item = QTableWidgetItem(v)
                    item.setData(Qt.UserRole, r.resindex)
                    self.res_table.setItem(row, col, item)
        finally:
            self.res_table.setUpdatesEnabled(True)

    def selected_resindices(self) -> List[int]:
        rows = sorted(set(idx.row() for idx in self.res_table.selectedIndexes()))
        return [self._filtered_residues[r].resindex for r in rows if 0 <= r < len(self._filtered_residues)]

    def _on_residue_selection_changed(self) -> None:
        resindices = self.selected_resindices()
        if resindices:
            self._populate_atom_inspector(resindices[:10])  # keep inspector snappy if 1000 residues selected

    def _populate_atom_inspector(self, resindices: Sequence[int]) -> None:
        if not self.session:
            return
        atoms: List[AtomInfo] = []
        for r_idx in resindices:
            r_info = self.session.residues_info[int(r_idx)]
            for a_idx in r_info.atom_indices:
                atoms.append(self.session.atoms_info[a_idx])
        self._inspected_atoms = atoms
        self.atom_table.setRowCount(len(atoms))
        for row, a in enumerate(atoms):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if a.is_heavy else Qt.Unchecked)
            self.atom_table.setItem(row, 0, chk)
            vals = [
                str(a.index),
                f"{a.resname}:{a.name}",
                a.element,
                f"{a.mass:.2f}",
                f"{a.charge:+.3f}",
                "Yes" if a.is_heavy else "No",
            ]
            for col, val in enumerate(vals, start=1):
                self.atom_table.setItem(row, col, QTableWidgetItem(val))

    def _check_atoms_by(self, mode: str) -> None:
        for row, a in enumerate(self._inspected_atoms):
            item = self.atom_table.item(row, 0)
            if item is None:
                continue
            if mode == "all":
                cond = True
            elif mode == "heavy":
                cond = a.is_heavy
            elif mode == "polar":
                cond = a.element.upper() in {"N", "O", "S", "F"}
            else:
                cond = False
            item.setCheckState(Qt.Checked if cond else Qt.Unchecked)

    def _assign_selected_residues(self, target: str) -> None:
        if not self.session:
            return
        resindices = self.selected_resindices()
        if not resindices:
            return
        heavy = self.res_heavy_chk.isChecked()
        indices = self.session.get_atoms_for_residues(resindices, heavy_only=heavy)
        if len(resindices) == 1:
            lbl = self.session.residues_info[resindices[0]].label + (" (heavy)" if heavy else " (all)")
        else:
            lbl = f"{len(resindices)} residues" + (" (heavy)" if heavy else " (all)")
        self._set_group(target, indices, lbl)

    def _assign_checked_atoms(self, target: str) -> None:
        if not self.session:
            return
        chosen = []
        for row, a in enumerate(self._inspected_atoms):
            item = self.atom_table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                chosen.append(a.index)
        if not chosen:
            return
        indices = np.asarray(sorted(chosen), dtype=np.int32)
        lbl = f"{len(indices)} inspected atom(s)"
        self._set_group(target, indices, lbl)

    def _eval_expr(self, target: str) -> None:
        if not self.session:
            return
        expr = self.expr_edit.text().strip()
        if not expr:
            return
        try:
            indices = self.session.select_indices(expr)
        except Exception as exc:
            if target == "A":
                self.lbl_group_a.setText(f"Group A error: {exc}")
            else:
                self.lbl_group_b.setText(f"Group B error: {exc}")
            return
        self._set_group(target, indices, expr)

    def _set_group(self, target: str, indices: np.ndarray, label: str) -> None:
        if target == "A":
            self.group_a_indices = indices
            self.group_a_label = label
        else:
            self.group_b_indices = indices
            self.group_b_label = label
        self._update_group_labels()
        self.selectionsChanged.emit()

    def _update_group_labels(self) -> None:
        if not self.session:
            return
        da = self.session.describe_selection(self.group_a_indices)
        db = self.session.describe_selection(self.group_b_indices)
        self.lbl_group_a.setText(
            f"Group A [{self.group_a_label}]: {da['n_atoms']} atoms ({da['n_heavy']} heavy, "
            f"{da['n_residues']} res, {da['mass']:.1f} Da, q={da['charge']:+.2f})"
        )
        self.lbl_group_b.setText(
            f"Group B [{self.group_b_label}]: {db['n_atoms']} atoms ({db['n_heavy']} heavy, "
            f"{db['n_residues']} res, {db['mass']:.1f} Da, q={db['charge']:+.2f})"
        )
