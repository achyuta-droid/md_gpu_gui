# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-file specification for MD Workbench (CPU bundle without CUDA)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

PROJECT_DIR = Path(SPECPATH).resolve()

hiddenimports = [
    "chunk",
    "sched",
    "trace",
]
datas = []
binaries = []

# App modules
hiddenimports += collect_submodules("md_gpu_gui")

# MDAnalysis (exclude test suites, keep analysis/data/*.npy for Ramachandran/Janin reference contours)
hiddenimports += collect_submodules("MDAnalysis", filter=lambda name: ".tests" not in name)
datas += [
    item
    for item in collect_data_files("MDAnalysis")
    if "/tests/" not in item[0].replace("\\", "/")
]

# MDTraj (exclude test suites, keep formats/pdb/data XML + core/lib)
hiddenimports += collect_submodules(
    "mdtraj", filter=lambda name: ".tests" not in name and ".testing" not in name
)
datas += [
    item
    for item in collect_data_files("mdtraj")
    if "/testing/" not in item[0].replace("\\", "/") and "/tests/" not in item[0].replace("\\", "/")
]

# Scientific / format dependencies often loaded dynamically
for pkg in (
    "tidynamics",
    "pyedr",
    "pytng",
    "gsd",
    "mda_xdrlib",
    "GridDataFormats",
    "mrcfile",
    "mmtf",
    "Bio",
    "netCDF4",
    "cftime",
    "h5py",
    "tables",
    "scipy",
    "pyqtgraph",
    "OpenGL",
    "matplotlib",
):
    try:
        hiddenimports += collect_submodules(pkg, filter=lambda name: ".tests" not in name)
    except Exception:
        pass

for pkg in ("matplotlib", "pyqtgraph", "scipy", "GridDataFormats", "Bio"):
    try:
        datas += [
            item
            for item in collect_data_files(pkg)
            if "/tests/" not in item[0].replace("\\", "/")
        ]
    except Exception:
        pass

excludes = [
    # Exclude CUDA / CuPy runtime for a portable, lightweight CPU-only executable
    "cupy",
    "cupy_backends",
    "cupyx",
    "cuda",
    "cuda_pathfinder",
    "fastrlock",
    # Unused heavy interactive / build / chemistry packages
    "tkinter",
    "_tkinter",
    "IPython",
    "ipykernel",
    "jupyter",
    "jupyterlab",
    "jupyter_client",
    "jupyter_core",
    "jupyter_server",
    "notebook",
    "nbconvert",
    "nbformat",
    "jedi",
    "pytest",
    "sander",
    "pytraj",
    "nglview",
    "ParmEd",
    "MMPBSA",
    "packmol_memgen",
    # Unused PySide6 modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.QtQml",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtSql",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSerialBus",
    "PySide6.QtTextToSpeech",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtHttpServer",
    "PySide6.QtWebSockets",
    "PySide6.QtWebChannel",
    "PySide6.QtSpatialAudio",
]

a = Analysis(
    [str(PROJECT_DIR / "run_gui.py")],
    pathex=[str(PROJECT_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="MD_GPU_Workbench",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=True,
)
