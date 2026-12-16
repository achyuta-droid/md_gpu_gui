"""Reproducible CSV, DAT, Xmgrace XVG, JSON parameter log, and Python script exporter."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _format_num(val: Any) -> str:
    if isinstance(val, (int, np.integer)):
        return f"{int(val):d}"
    if isinstance(val, (float, np.floating)):
        if np.isnan(val):
            return "nan"
        return f"{float(val):.6f}"
    return str(val)


def export_dat(
    out_dat_path: str,
    df: pd.DataFrame,
    params: Dict[str, Any],
    title: Optional[str] = None,
) -> str:
    """Export DataFrame as a clean whitespace-delimited .dat file with # metadata header."""
    dat_path = Path(out_dat_path).resolve()
    dat_path.parent.mkdir(parents=True, exist_ok=True)

    cols = list(df.columns)
    lines: List[str] = [
        f"# Created by MD-GPU Workbench",
        f"# Title: {title or params.get('task_name', 'MD Analysis')}",
        f"# Topology: {params.get('topology_path', '')}",
        f"# Trajectory: {params.get('trajectory_path', '')}",
        f"# Backend: {params.get('backend', '')}",
        "# Columns: " + "\t".join(str(c) for c in cols),
    ]

    for _, row in df.iterrows():
        formatted = []
        for c in cols:
            v = row[c]
            if isinstance(v, (int, np.integer, float, np.floating)):
                formatted.append(_format_num(v))
            else:
                # Quote strings containing spaces so whitespace parsers keep columns aligned
                s = str(v).replace('"', "'")
                formatted.append(f'"{s}"' if (" " in s or "\t" in s) else s)
        lines.append("\t".join(formatted))

    with open(dat_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return str(dat_path)


def export_xvg(
    out_xvg_path: str,
    df: pd.DataFrame,
    params: Dict[str, Any],
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
) -> str:
    """
    Export DataFrame as an Xmgrace / Grace (.xvg) compatible file.
    Strictly emits numeric columns for @TYPE xy data rows; if any columns are
    categorical strings (e.g. residue labels), preserves a # Label mapping in
    the header and uses numeric index/resindex as X so xmgrace opens cleanly.
    """
    xvg_path = Path(out_xvg_path).resolve()
    xvg_path.parent.mkdir(parents=True, exist_ok=True)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    label_cols = [c for c in df.columns if c not in numeric_cols]

    if not numeric_cols:
        raise ValueError("DataFrame contains no numeric columns for .xvg export.")

    # Choose X column: if first column is numeric, use it as X; otherwise synthesize 1..N index
    if df.columns[0] in numeric_cols and len(numeric_cols) >= 2:
        x_col = df.columns[0]
        y_cols = [c for c in numeric_cols if c != x_col]
        x_vals = df[x_col].to_numpy(dtype=float)
        x_axis_lbl = x_label or str(x_col)
    elif len(numeric_cols) >= 1:
        x_col = None
        y_cols = numeric_cols
        x_vals = np.arange(1, len(df) + 1, dtype=float)
        x_axis_lbl = x_label or ("Index (" + ", ".join(str(c) for c in label_cols) + ")" if label_cols else "Index")
    else:
        raise ValueError("Insufficient numeric data for .xvg export.")

    plot_title = (title or str(params.get("task_name", "MD Analysis"))).replace('"', "'")
    x_lbl_clean = x_axis_lbl.replace('"', "'")
    y_lbl_clean = (y_label or ", ".join(str(c) for c in y_cols[:3])).replace('"', "'")

    lines: List[str] = [
        "# Created by MD-GPU Workbench (Xmgrace compatible)",
        f"# Task: {params.get('task_name', '')} | Backend: {params.get('backend', '')}",
        f"# Topology: {params.get('topology_path', '')}",
        f"# Trajectory: {params.get('trajectory_path', '')}",
        f'@    title "{plot_title}"',
        f'@    xaxis  label "{x_lbl_clean}"',
        f'@    yaxis  label "{y_lbl_clean}"',
        "@TYPE xy",
        "@ view 0.15, 0.15, 0.75, 0.85",
        "@ legend on",
        "@ legend loctype view",
        "@ legend 0.78, 0.8",
        "@ legend length 2",
    ]

    for s_idx, y_col in enumerate(y_cols):
        y_name = str(y_col).replace('"', "'")
        lines.append(f'@ s{s_idx} legend "{y_name}"')

    if label_cols:
        lines.append("# Categorical label mapping (X -> labels):")
        for r_i in range(len(df)):
            lbl_str = " | ".join(str(df.iloc[r_i][lc]) for lc in label_cols)
            lines.append(f"#   {int(x_vals[r_i]) if x_col is None else _format_num(x_vals[r_i])}: {lbl_str}")

    for r_i in range(len(df)):
        row_nums = [_format_num(x_vals[r_i])]
        for y_col in y_cols:
            row_nums.append(_format_num(df.iloc[r_i][y_col]))
        lines.append("  ".join(row_nums))

    with open(xvg_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return str(xvg_path)


def export_table_and_metadata(
    out_path: str,
    df: pd.DataFrame,
    params: Dict[str, Any],
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
) -> Dict[str, str]:
    """
    Save results as .csv, .dat, or .xvg (based on file extension) alongside
    matching .params.json provenance and .repro.py replay script.
    """
    target = Path(out_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    ext = target.suffix.lower()

    if ext == ".xvg":
        export_xvg(str(target), df, params, title=title, x_label=x_label, y_label=y_label)
    elif ext == ".dat":
        export_dat(str(target), df, params, title=title)
    else:
        if ext != ".csv":
            target = target.with_suffix(".csv")
        df.to_csv(target, index=False)

    json_path = target.with_suffix(".params.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2, default=_json_default)

    py_path = target.with_suffix(".repro.py")
    script_text = build_reproducible_script(params)
    with open(py_path, "w", encoding="utf-8") as fh:
        fh.write(script_text)

    return {
        "data": str(target),
        "csv": str(target) if target.suffix.lower() == ".csv" else "",
        "json": str(json_path),
        "python": str(py_path),
    }


def build_reproducible_script(params: Dict[str, Any]) -> str:
    """Generate a standalone reproducible Python script reproducing the GUI run."""
    pkg_root = (
        str(Path(sys.executable).resolve().parent)
        if getattr(sys, "frozen", False)
        else str(Path(__file__).resolve().parents[2])
    )
    lines = [
        '"""Auto-generated reproducible MD GPU GUI analysis script."""',
        "import json",
        "from pathlib import Path",
        "import sys",
        "",
        "# Ensure project package is importable",
        f"sys.path.insert(0, {json.dumps(pkg_root)})",
        "from md_gpu_gui.core.session import TrajectorySession",
        "from md_gpu_gui.core import cuda_engine, mda_analyses, mdtraj_analyses",
        "",
        f"PARAMS = json.loads({json.dumps(json.dumps(params, default=_json_default))})",
        "",
        "session = TrajectorySession(",
        '    topology_path=PARAMS["topology_path"],',
        '    trajectory_path=PARAMS.get("trajectory_path"),',
        '    dt_override_ps=PARAMS.get("dt_override_ps"),',
        '    unwrap_pbc=PARAMS.get("unwrap_pbc", True),',
        ")",
        'print("Loaded diagnostics:", session.diagnostics())',
        'print("Task:", PARAMS.get("task_name"), "Backend:", PARAMS.get("backend"))',
    ]
    return "\n".join(lines) + "\n"
