# MD-GPU Workbench (MDAnalysis + MDTraj + CUDA)

GPU-accelerated desktop workbench combining **MDAnalysis** (`2.9.0+`), **MDTraj** (`1.10.3+`), **CuPy CUDA** (optional with automatic CPU NumPy FP64 fallback), and **PySide6 + PyQtGraph**.

## Installation

```bash
conda create -n md_gpu_gui python=3.10 -y
conda activate md_gpu_gui
pip install -r requirements.txt
# Optional CUDA acceleration (match your installed CUDA toolkit, e.g. 12.x or 13.x):
# pip install cupy-cuda13x
```

## Launch

```bash
python run_gui.py
```

## Included Analyses

* **Tab 1 — RMSD & Symmetry**:
  * CUDA/CPU Receptor-Fitted Ligand RMSD (fit Group B, calculate Group A), Self-RMSD, No-Fit RMSD, and **MDTraj Symmetry-Aware LP-RMSD** (`md.lprmsd`, element-grouped with anchor check).
* **Tab 2 — RMSF, Rg & Shape**:
  * Per-Residue / Per-Atom RMSF (mean-structure or frame-0 reference, mass-weighted option), Radius of Gyration ($R_g$) with Protein (All / Heavy / Cα), Group A, Group B, and Complex selection, **MDTraj Gyration Shape Tensor** (Principal Moments, Asphericity, Acylindricity, Relative Shape Anisotropy $\kappa^2$), and **MDTraj Box Density** ($\text{kg/m}^3$).
* **Tab 3 — Contacts, Geometry & Q(t)**:
  * **CUDA RawKernel** (`pbc_pair_dist_fp64`) Ligand-Atom ↔ Receptor-Residue Contact Matrix (orthorhombic & 27-image triclinic MIC), Group A ↔ Group B Min/COM/COG Distance, **MDTraj Residue-Residue Contacts** (`closest-heavy`, `closest`, `ca`), **MDTraj Neighbor Coordination Count** (`md.compute_neighbors`), **MDAnalysis Native Contacts Q(t)** (`soft_cut`), and **Custom 2/3/4-Atom Geometry** (exact PBC Distance, Angle, or Dihedral).
* **Tab 4 — H-Bonds, RDF & MSD**:
  * **MDAnalysis H-Bonds** (`D–A` cutoff), **MDTraj Baker-Hubbard** (`H–A` cutoff) & **Wernet-Nilsson H-Bonds** (with automatic PBC covalent-radii bond inference when `.gro`/`.pdb` lacks bonds), **MDAnalysis `InterRDF`**, and **MDAnalysis `EinsteinMSD`** + diffusion coefficient $D$.
* **Tab 5 — SASA, DSSP, Dihedrals & NMR**:
  * **MDTraj Shrake–Rupley SASA & $\Delta\text{SASA}$** buried interface area ($\text{Å}^2$, per-residue & per-ligand-atom), **DSSP**, **Dihedrals** ($\chi_1\text{--}\chi_5, \phi, \psi, \omega$), **Ramachandran ($\phi/\psi$)** scatter, and **Karplus NMR $^3J$ Couplings** (`HN_HA`, `HN_C`, `HN_CB`).
* **Tab 6 — DCCM, PCA/FEL, DRID & Clustering**:
  * **CUDA FP64 DCCM**, **CUDA Cartesian PCA + 2D Free Energy Landscape** ($\text{kcal/mol}$), **CUDA All-to-All Pairwise RMSD + GROMOS Clustering** (medoids & populations), and **MDTraj DRID** conformational drift.
* **Exports**:
  * Export results as **Xmgrace `.xvg`**, whitespace-delimited **`.dat`**, or **`.csv`** alongside `.params.json` metadata, `.repro.py` replay scripts, and customizable square (1:1) **150–1200 DPI** PNG/TIFF/PDF/SVG plots (default **Times New Roman** font).

## Verify Tests & Self-Check

```bash
pytest -v tests/test_scientific_parity.py
python run_gui.py --self-check
```

## Single-PDB Analysis, Frame Windows & Frame Extraction

* **Single `.pdb` file**: Leave the Trajectory field blank (or click **Clear**) and load a `.pdb` topology directly (`n_frames = 1`).
* **Frame / Duration Scope**: Switch between **All / Slice** (`start`–`stop` with `stride`), **Single Frame** (exact 0-based frame index), and **Time Window (ps)** (`t_start`–`t_end` ps resolved to exact frame indices).
* **Extract Frame(s)**: Click **Extract Frame(s) (.pdb/.xtc/.dcd)** to export PBC-whole, complex-assembled, box-centered `.pdb` (with `CRYST1`, `ATOM`/`HETATM`, `chainID`, elements, `TER`, and `CONECT`) or `.xtc`/`.dcd`/`.gro` trajectories.

## Building Standalone Linux Executable (CPU Bundle)

Build a standalone 64-bit Linux one-file executable (CPU bundle without CUDA dependencies) using [md_gpu_workbench.spec](md_gpu_workbench.spec):

```bash
env -u PYTHONPATH LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
  pyinstaller --noconfirm --clean md_gpu_workbench.spec
./dist/MD_GPU_Workbench
```

> **Note for GitHub**: `build/` and `dist/` are excluded via `.gitignore` because the compiled binary (`173,741,312` bytes / ~165.7 MiB) exceeds GitHub's 100 MB file-size limit; use the download links below.

### Prebuilt Linux Executable Download

* **GitHub Releases**: [Download `MD_GPU_Workbench` (`v1.0.0`, Linux x86_64)](https://github.com/achyuta-droid/md_gpu_gui/releases/tag/v1.0.0)
* **Google Drive**: [Download `MD_GPU_Workbench` (Linux x86_64 folder)](https://drive.google.com/drive/folders/172MCfUUwXStn8WKnsRq23BAnMBt6Bdw3?usp=drive_link)
* **SHA-256**: `783a7b31dc091350709d25ff48aefa4e3d28be3233febc83b1ad0664802188f9`

After downloading `MD_GPU_Workbench`:

```bash
echo "783a7b31dc091350709d25ff48aefa4e3d28be3233febc83b1ad0664802188f9  MD_GPU_Workbench" | sha256sum -c -
chmod +x MD_GPU_Workbench
./MD_GPU_Workbench
```
