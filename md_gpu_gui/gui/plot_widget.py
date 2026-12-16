"""GPU/OpenGL-accelerated PyQtGraph plotting widget with Matplotlib publication export."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QVBoxLayout, QWidget

_USE_OPENGL = os.environ.get("MD_GUI_OPENGL", "0") == "1"
pg.setConfigOptions(antialias=True, useOpenGL=_USE_OPENGL, background="#0f172a", foreground="#e2e8f0")


class ScientificPlotWidget(QWidget):
    """Switches cleanly between multi-line plots, bar charts, and 2D heatmaps."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot_widget.getAxis("left").enableAutoSIPrefix(False)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self._layout.addWidget(self.plot_widget)

        self._font_family: str = "Times New Roman"
        self._font_size: int = 11
        self._last_spec: Optional[Dict[str, object]] = None
        self.set_plot_font(self._font_family, self._font_size)

    def reset_view_range(self) -> None:
        """Re-enable full X/Y auto-ranging (e.g. after Ramachandran fixed range or manual zoom)."""
        self.plot_widget.setAspectLocked(False)
        self.plot_widget.enableAutoRange(axis=pg.ViewBox.XYAxes, enable=True)
        self.plot_widget.autoRange()

    def set_plot_font(self, font_family: str = "Times New Roman", font_size: int = 11) -> None:
        self._font_family = font_family
        self._font_size = int(font_size)
        tick_font = QFont(font_family, max(8, self._font_size - 1))
        label_style = {"font-family": font_family, "font-size": f"{self._font_size}pt", "color": "#e2e8f0"}
        for axis_name in ("bottom", "left"):
            ax = self.plot_widget.getAxis(axis_name)
            ax.setTickFont(tick_font)
            ax.setStyle(tickFont=tick_font)
            if ax.labelText:
                ax.setLabel(ax.labelText, **label_style)
        if self._last_spec and self._last_spec.get("title"):
            self.plot_widget.setTitle(
                str(self._last_spec["title"]),
                color="#f8fafc",
                size=f"{self._font_size + 1}pt",
                **{"font-family": font_family},
            )

    def _apply_axis_style(self, title: str, x_label: str, y_label: str) -> None:
        self.plot_widget.setTitle(
            title,
            color="#f8fafc",
            size=f"{self._font_size + 1}pt",
            **{"font-family": self._font_family},
        )
        label_style = {"font-family": self._font_family, "font-size": f"{self._font_size}pt", "color": "#e2e8f0"}
        self.plot_widget.setLabel("bottom", x_label, **label_style)
        self.plot_widget.setLabel("left", y_label, **label_style)
        tick_font = QFont(self._font_family, max(8, self._font_size - 1))
        self.plot_widget.getAxis("bottom").setTickFont(tick_font)
        self.plot_widget.getAxis("left").setTickFont(tick_font)

    def plot_lines(
        self,
        title: str,
        x_label: str,
        y_label: str,
        series: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    ) -> None:
        self.plot_widget.clear()
        self.legend.clear()
        self._apply_axis_style(title, x_label, y_label)
        self.plot_widget.getAxis("bottom").setTicks(None)
        self.plot_widget.getAxis("left").setTicks(None)
        self.plot_widget.setAspectLocked(False)
        self.plot_widget.enableAutoRange(axis=pg.ViewBox.XYAxes, enable=True)

        palette = ["#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb7185"]
        x_mins, x_maxs, y_mins, y_maxs = [], [], [], []
        for i, (name, x, y) in enumerate(series):
            x_arr = np.asarray(x, dtype=float)
            y_arr = np.asarray(y, dtype=float)
            finite = np.isfinite(x_arr) & np.isfinite(y_arr)
            if np.any(finite):
                x_f, y_f = x_arr[finite], y_arr[finite]
                x_mins.append(float(np.min(x_f)))
                x_maxs.append(float(np.max(x_f)))
                y_mins.append(float(np.min(y_f)))
                y_maxs.append(float(np.max(y_f)))
            color = palette[i % len(palette)]
            pen = pg.mkPen(color=color, width=2.0)
            if len(x_arr) == 1:
                self.plot_widget.plot(x_arr, y_arr, pen=pen, symbol="o", symbolSize=10, symbolBrush=color, name=name)
            else:
                self.plot_widget.plot(x_arr, y_arr, pen=pen, name=name)

        self.plot_widget.autoRange()
        if x_mins and max(x_maxs) > min(x_mins):
            self.plot_widget.setXRange(min(x_mins), max(x_maxs), padding=0.02)
            self.plot_widget.enableAutoRange(axis=pg.ViewBox.XYAxes, enable=True)

        self._last_spec = {
            "kind": "lines",
            "title": title,
            "x_label": x_label,
            "y_label": y_label,
            "series": [(n, np.asarray(x), np.asarray(y)) for n, x, y in series],
        }

    def plot_scatter(
        self,
        title: str,
        x_label: str,
        y_label: str,
        x: np.ndarray,
        y: np.ndarray,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.plot_widget.clear()
        self.legend.clear()
        self._apply_axis_style(title, x_label, y_label)
        self.plot_widget.getAxis("bottom").setTicks(None)
        self.plot_widget.getAxis("left").setTicks(None)
        self.plot_widget.setAspectLocked(False)
        self.plot_widget.enableAutoRange(axis=pg.ViewBox.XYAxes, enable=True)

        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        scatter = pg.ScatterPlotItem(
            x=x_arr,
            y=y_arr,
            size=6,
            pen=pg.mkPen(None),
            brush=pg.mkBrush(56, 189, 248, 160),
        )
        self.plot_widget.addItem(scatter)
        if x_range is not None:
            self.plot_widget.setXRange(x_range[0], x_range[1])
        if y_range is not None:
            self.plot_widget.setYRange(y_range[0], y_range[1])
        if x_range is None and y_range is None:
            self.plot_widget.autoRange()

        self._last_spec = {
            "kind": "scatter",
            "title": title,
            "x_label": x_label,
            "y_label": y_label,
            "x": x_arr,
            "y": y_arr,
            "x_range": x_range,
            "y_range": y_range,
        }

    def plot_ramachandran(
        self,
        title: str,
        phi_deg: np.ndarray,
        psi_deg: np.ndarray,
        regions: np.ndarray,
        rama_grid: np.ndarray,
        favoured_pct: float,
        allowed_pct: float,
        outlier_pct: float,
    ) -> None:
        self.plot_widget.clear()
        self.legend.clear()
        self._apply_axis_style(title, "φ (deg)", "ψ (deg)")
        self.plot_widget.getAxis("bottom").setTicks([[(-180, "-180"), (-120, "-120"), (-60, "-60"), (0, "0"), (60, "60"), (120, "120"), (180, "180")]])
        self.plot_widget.getAxis("left").setTicks([[(-180, "-180"), (-120, "-120"), (-60, "-60"), (0, "0"), (60, "60"), (120, "120"), (180, "180")]])
        self.plot_widget.setAspectLocked(True, ratio=1.0)
        self.plot_widget.setXRange(-180.0, 180.0)
        self.plot_widget.setYRange(-180.0, 180.0)

        # Render Favoured (>=17) and Allowed (1..17) contour map in [-180, 180] x [-180, 180]
        # rama_grid is (90_psi, 90_phi); ImageItem maps row->X, col->Y so transpose to (phi, psi)
        bg = np.zeros((90, 90, 4), dtype=np.ubyte)
        grid_t = rama_grid.T
        allowed_mask = (grid_t >= 1.0) & (grid_t < 17.0)
        favoured_mask = grid_t >= 17.0
        bg[allowed_mask] = [147, 197, 253, 55]
        bg[favoured_mask] = [59, 130, 246, 110]
        img = pg.ImageItem(bg)
        img.setRect(-180.0, -180.0, 360.0, 360.0)
        img.setZValue(-10)
        self.plot_widget.addItem(img)

        # Zero axes
        self.plot_widget.addLine(x=0, pen=pg.mkPen("#64748b", width=1, style=pg.QtCore.Qt.DashLine))
        self.plot_widget.addLine(y=0, pen=pg.mkPen("#64748b", width=1, style=pg.QtCore.Qt.DashLine))

        phi = np.asarray(phi_deg, dtype=float)
        psi = np.asarray(psi_deg, dtype=float)
        reg = np.asarray(regions)

        specs = [
            ("Favoured", f"Favoured ({favoured_pct:.1f}%)", (16, 185, 129, 175), 5.5),
            ("Allowed", f"Allowed ({allowed_pct:.1f}%)", (245, 158, 11, 200), 6.0),
            ("Outlier", f"Outlier ({outlier_pct:.1f}%)", (239, 68, 68, 230), 7.5),
        ]
        for key, lbl, rgba, sz in specs:
            m = reg == key
            sp = pg.ScatterPlotItem(
                x=phi[m] if np.any(m) else [],
                y=psi[m] if np.any(m) else [],
                size=sz,
                pen=pg.mkPen(None),
                brush=pg.mkBrush(*rgba),
                name=lbl,
            )
            self.plot_widget.addItem(sp)

        self._last_spec = {
            "kind": "ramachandran",
            "title": title,
            "x_label": r"$\phi$ ($\degree$)",
            "y_label": r"$\psi$ ($\degree$)",
            "phi": phi,
            "psi": psi,
            "regions": reg,
            "rama_grid": rama_grid,
            "favoured_pct": favoured_pct,
            "allowed_pct": allowed_pct,
            "outlier_pct": outlier_pct,
        }

    def plot_bars(
        self,
        title: str,
        x_label: str,
        y_label: str,
        labels: Sequence[str],
        values: np.ndarray,
    ) -> None:
        self.plot_widget.clear()
        self.legend.clear()
        self._apply_axis_style(title, x_label, y_label)
        self.plot_widget.setAspectLocked(False)
        self.plot_widget.enableAutoRange(axis=pg.ViewBox.XYAxes, enable=True)

        vals = np.asarray(values, dtype=float)
        x = np.arange(len(vals), dtype=float)
        bar = pg.BarGraphItem(x=x, height=vals, width=0.75, brush="#38bdf8", pen="#0284c7")
        self.plot_widget.addItem(bar)

        # Show sparse readable tick labels
        step = max(1, len(labels) // 18)
        ticks = [(i, labels[i]) for i in range(0, len(labels), step)]
        self.plot_widget.getAxis("bottom").setTicks([ticks])
        self.plot_widget.getAxis("left").setTicks(None)
        self.plot_widget.autoRange()

        self._last_spec = {
            "kind": "bars",
            "title": title,
            "x_label": x_label,
            "y_label": y_label,
            "labels": list(labels),
            "values": vals,
        }

    def plot_heatmap(
        self,
        title: str,
        x_label: str,
        y_label: str,
        matrix: np.ndarray,
        x_labels: Optional[Sequence[str]] = None,
        y_labels: Optional[Sequence[str]] = None,
        cmap_name: str = "viridis",
        levels: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.plot_widget.clear()
        self.legend.clear()
        self._apply_axis_style(title, x_label, y_label)
        self.plot_widget.setAspectLocked(False)
        self.plot_widget.enableAutoRange(axis=pg.ViewBox.XYAxes, enable=True)

        arr = np.asarray(matrix, dtype=float)
        # ImageItem expects (width, height) -> transpose (rows=Y, cols=X) -> arr.T
        img = pg.ImageItem(arr.T)
        cmap = pg.colormap.get(cmap_name, source="matplotlib")
        img.setColorMap(cmap)
        if levels is not None:
            img.setLevels(levels)
        self.plot_widget.addItem(img)

        if x_labels:
            step_x = max(1, len(x_labels) // 16)
            self.plot_widget.getAxis("bottom").setTicks([[(i + 0.5, x_labels[i]) for i in range(0, len(x_labels), step_x)]])
        else:
            self.plot_widget.getAxis("bottom").setTicks(None)

        if y_labels:
            step_y = max(1, len(y_labels) // 20)
            self.plot_widget.getAxis("left").setTicks([[(i + 0.5, y_labels[i]) for i in range(0, len(y_labels), step_y)]])
        else:
            self.plot_widget.getAxis("left").setTicks(None)
        self.plot_widget.autoRange()

        self._last_spec = {
            "kind": "heatmap",
            "title": title,
            "x_label": x_label,
            "y_label": y_label,
            "matrix": arr,
            "x_labels": list(x_labels) if x_labels else None,
            "y_labels": list(y_labels) if y_labels else None,
            "cmap_name": cmap_name,
            "levels": levels,
        }

    def export_publication_figure(
        self,
        out_path: str,
        dpi: int = 300,
        font_family: Optional[str] = None,
        font_size: Optional[int] = None,
        figsize: Tuple[float, float] = (6.5, 6.5),
    ) -> None:
        if not self._last_spec:
            raise ValueError("No plot has been generated yet.")

        fam = font_family or self._font_family
        fsize = int(font_size if font_size is not None else self._font_size)
        is_serif = fam.lower() in {"times new roman", "liberation serif", "nimbus roman", "dejavu serif", "serif"}
        rc = {
            "font.family": "serif" if is_serif else "sans-serif",
            "font.serif": [fam, "Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
            "font.sans-serif": [fam, "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "stix" if is_serif else "dejavusans",
            "font.size": fsize,
            "axes.titlesize": fsize + 1,
            "axes.labelsize": fsize,
            "xtick.labelsize": max(7, fsize - 1),
            "ytick.labelsize": max(7, fsize - 1),
            "legend.fontsize": max(7, fsize - 1),
        }

        spec = self._last_spec
        with plt.rc_context(rc):
            fig, ax = plt.subplots(figsize=figsize, dpi=int(dpi))
            kind = spec["kind"]

            if kind == "lines":
                for name, x, y in spec["series"]:  # type: ignore
                    x_arr = np.asarray(x)
                    y_arr = np.asarray(y)
                    if len(x_arr) == 1:
                        ax.plot(x_arr, y_arr, label=name, marker="o", markersize=7, linestyle="-")
                    else:
                        ax.plot(x_arr, y_arr, label=name, linewidth=1.4)
                ax.legend(frameon=False)
                ax.grid(alpha=0.25)
            elif kind == "scatter":
                ax.scatter(spec["x"], spec["y"], s=14, alpha=0.65)  # type: ignore
                if spec.get("x_range"):
                    ax.set_xlim(spec["x_range"])  # type: ignore
                if spec.get("y_range"):
                    ax.set_ylim(spec["y_range"])  # type: ignore
                ax.grid(alpha=0.25)
            elif kind == "ramachandran":
                gx, gy = np.meshgrid(np.arange(-180, 180, 4), np.arange(-180, 180, 4))
                ax.contourf(gx, gy, spec["rama_grid"], levels=[1, 17, 15000], colors=["#dbeafe", "#93c5fd"])  # type: ignore
                ax.contour(gx, gy, spec["rama_grid"], levels=[1, 17], colors=["#60a5fa", "#2563eb"], linewidths=0.8)  # type: ignore
                ax.axhline(0, color="#64748b", lw=0.8, ls="--")
                ax.axvline(0, color="#64748b", lw=0.8, ls="--")
                phi = spec["phi"]  # type: ignore
                psi = spec["psi"]  # type: ignore
                reg = spec["regions"]  # type: ignore
                for key, lbl, col, sz in [
                    ("Favoured", f"Favoured ({spec['favoured_pct']:.1f}%)", "#059669", 10),
                    ("Allowed", f"Allowed ({spec['allowed_pct']:.1f}%)", "#d97706", 14),
                    ("Outlier", f"Outlier ({spec['outlier_pct']:.1f}%)", "#dc2626", 22),
                ]:
                    m = reg == key
                    if np.any(m):
                        ax.scatter(phi[m], psi[m], s=sz, c=col, alpha=0.75, label=lbl, edgecolors="none")
                    else:
                        ax.scatter([], [], s=sz, c=col, label=lbl)
                ax.set_xlim(-180, 180)
                ax.set_ylim(-180, 180)
                ax.set_xticks(range(-180, 181, 60))
                ax.set_yticks(range(-180, 181, 60))
                ax.legend(frameon=True, facecolor="white", framealpha=0.85, loc="upper right")
            elif kind == "bars":
                vals = spec["values"]  # type: ignore
                labels = spec["labels"]  # type: ignore
                ax.bar(np.arange(len(vals)), vals, width=0.8)
                step = max(1, len(labels) // 20)
                idx = np.arange(0, len(labels), step)
                ax.set_xticks(idx)
                ax.set_xticklabels([labels[i] for i in idx], rotation=45, ha="right", fontsize=max(7, fsize - 3))
                ax.grid(axis="y", alpha=0.25)
            elif kind == "heatmap":
                mat = spec["matrix"]  # type: ignore
                kwargs = {"aspect": "auto", "origin": "lower", "cmap": spec.get("cmap_name", "viridis")}
                if spec.get("levels"):
                    kwargs["vmin"], kwargs["vmax"] = spec["levels"]  # type: ignore
                im = ax.imshow(mat, **kwargs)
                fig.colorbar(im, ax=ax)
                x_lbls = spec.get("x_labels")
                y_lbls = spec.get("y_labels")
                if x_lbls:
                    sx = max(1, len(x_lbls) // 16)
                    ix = np.arange(0, len(x_lbls), sx)
                    ax.set_xticks(ix)
                    ax.set_xticklabels([x_lbls[i] for i in ix], rotation=45, ha="right", fontsize=max(7, fsize - 3))
                if y_lbls:
                    sy = max(1, len(y_lbls) // 20)
                    iy = np.arange(0, len(y_lbls), sy)
                    ax.set_yticks(iy)
                    ax.set_yticklabels([y_lbls[i] for i in iy], fontsize=max(7, fsize - 3))

            ax.set_box_aspect(1)
            ax.set_title(str(spec["title"]), fontsize=fsize + 1)
            ax.set_xlabel(str(spec["x_label"]), fontsize=fsize)
            ax.set_ylabel(str(spec["y_label"]), fontsize=fsize)
            fig.tight_layout()
            fig.savefig(out_path, dpi=int(dpi))
            plt.close(fig)
