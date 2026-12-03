"""Interactive NMO velocity picker for CDP gathers (SEG-Y).

Mouse (on the semblance panel)
    left click ........ add pick
    left drag ......... move the pick under the cursor (or pan, if none)
    right click ....... delete nearest pick
    wheel / right drag  zoom

Keys
    Left/Right or PgUp/PgDn  previous / next CDP
    A  auto-pick     C  copy picks from previous picked CDP
    Del  clear picks Ctrl+S  save     Ctrl+O  open SEG-Y
"""
import sys
import os
import json
import argparse

import numpy as np
from PySide6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

import nmo_core as core

pg.setConfigOptions(imageAxisOrder="col-major", antialias=True)

JET = pg.ColorMap(
    [0.0, 0.12, 0.35, 0.5, 0.65, 0.88, 1.0],
    [(0, 0, 128), (0, 0, 255), (0, 255, 255), (128, 255, 128),
     (255, 255, 0), (255, 0, 0), (128, 0, 0)])
GRAY = pg.ColorMap([0.0, 1.0], [(255, 255, 255), (0, 0, 0)])   # +amp = black
GRAB_THRESH = 0.035        # normalized distance for grabbing/deleting a pick
MIN_PICK_DT = 0.02         # s, minimum time spacing between picks


class PickViewBox(pg.ViewBox):
    """ViewBox that turns clicks/drags into pick edits."""

    def __init__(self, picker):
        super().__init__()
        self.picker = picker
        self.setMenuEnabled(False)
        self.invertY(True)
        self._drag_idx = None

    def mouseClickEvent(self, ev):
        p = self.mapSceneToView(ev.scenePos())
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self.picker.add_pick(p.y(), p.x())
            ev.accept()
        elif ev.button() == QtCore.Qt.MouseButton.RightButton:
            self.picker.delete_nearest(p.y(), p.x(), self)
            ev.accept()
        else:
            super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            if ev.isStart():
                p0 = self.mapSceneToView(ev.buttonDownScenePos())
                self._drag_idx = self.picker.nearest_pick(p0.y(), p0.x(), self)
            if self._drag_idx is not None:
                ev.accept()
                p = self.mapSceneToView(ev.scenePos())
                self.picker.move_pick(self._drag_idx, p.y(), p.x())
                if ev.isFinish():
                    self._drag_idx = None
                return
        super().mouseDragEvent(ev, axis)


class VelocityPicker(QtWidgets.QMainWindow):
    def __init__(self, segy_path=None, picks_path=None):
        super().__init__()
        self.setWindowTitle("NMO Velocity Picker")
        self.resize(1500, 850)
        self.gathers, self.dt, self.cdps = {}, 0.004, []
        self.picks = {}                 # cdp -> [[t0, v], ...] sorted by t0
        self.cdp = None
        self.segy_path = None
        self.picks_path = picks_path
        self.spec_cache = {}
        self.t0s = self.vels = None
        self.S = None
        self.dirty = False

        self._build_ui()
        self._recompute_timer = QtCore.QTimer(singleShot=True, interval=250)
        self._recompute_timer.timeout.connect(self._recompute_spectrum)

        if segy_path:
            self.load_segy(segy_path)
        if picks_path and os.path.exists(picks_path):
            self.load_picks(picks_path)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(4, 4, 4, 4)

        bar = QtWidgets.QHBoxLayout()
        lay.addLayout(bar)

        def button(text, slot, tip=""):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            b.clicked.connect(slot)
            bar.addWidget(b)
            return b

        button("Open SEG-Y", self.open_segy_dialog)
        button("◀", lambda: self.step_cdp(-1), "Previous CDP (Left)")
        self.cdp_box = QtWidgets.QComboBox()
        self.cdp_box.setMinimumWidth(90)
        self.cdp_box.currentIndexChanged.connect(self._on_cdp_combo)
        bar.addWidget(self.cdp_box)
        button("▶", lambda: self.step_cdp(+1), "Next CDP (Right)")
        bar.addSpacing(12)
        button("Auto-pick (A)", self.auto_pick)
        button("Copy prev (C)", self.copy_prev)
        button("Clear (Del)", self.clear_picks)
        bar.addSpacing(12)

        bar.addWidget(QtWidgets.QLabel("Stretch mute %"))
        self.stretch_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.stretch_slider.setRange(5, 100)
        self.stretch_slider.setValue(30)
        self.stretch_slider.setFixedWidth(110)
        self.stretch_slider.valueChanged.connect(self._on_stretch)
        bar.addWidget(self.stretch_slider)
        self.stretch_lbl = QtWidgets.QLabel("30")
        self.stretch_lbl.setMinimumWidth(24)
        bar.addWidget(self.stretch_lbl)

        bar.addWidget(QtWidgets.QLabel("Gain"))
        self.gain_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.gain_slider.setRange(5, 100)
        self.gain_slider.setValue(40)
        self.gain_slider.setFixedWidth(90)
        self.gain_slider.valueChanged.connect(self._update_levels)
        bar.addWidget(self.gain_slider)

        def spin(lo, hi, val, step, tip):
            s = QtWidgets.QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setSingleStep(step)
            s.setToolTip(tip)
            s.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            s.valueChanged.connect(self._schedule_recompute)
            return s

        bar.addWidget(QtWidgets.QLabel("V min"))
        self.vmin_spin = spin(500, 8000, 1400, 100, "Minimum scan velocity (m/s)")
        bar.addWidget(self.vmin_spin)
        bar.addWidget(QtWidgets.QLabel("V max"))
        self.vmax_spin = spin(1000, 10000, 4500, 100, "Maximum scan velocity (m/s)")
        bar.addWidget(self.vmax_spin)
        bar.addWidget(QtWidgets.QLabel("dV"))
        self.dv_spin = spin(5, 200, 25, 5, "Velocity increment (m/s)")
        bar.addWidget(self.dv_spin)
        bar.addWidget(QtWidgets.QLabel("Win ms"))
        self.win_spin = spin(8, 200, 48, 4, "Semblance window length (ms)")
        bar.addWidget(self.win_spin)
        bar.addWidget(QtWidgets.QLabel("Semblance"))
        self.method_box = QtWidgets.QComboBox()
        for key, label in core.SEMBLANCE_METHODS.items():
            self.method_box.addItem(label, key)
        self.method_box.setToolTip("Semblance type used for the velocity spectrum and auto-pick")
        self.method_box.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.method_box.currentIndexChanged.connect(self._schedule_recompute)
        bar.addWidget(self.method_box)
        bar.addWidget(QtWidgets.QLabel("Sem max"))
        self.smax_spin = QtWidgets.QDoubleSpinBox()
        self.smax_spin.setRange(0.0, 1.0)
        self.smax_spin.setSingleStep(0.05)
        self.smax_spin.setDecimals(2)
        self.smax_spin.setSpecialValueText("Auto")          # 0 = scale to this spectrum's own maximum
        self.smax_spin.setToolTip("Upper limit of the semblance colour scale (Auto = spectrum maximum). "
                                  "Lower it to bring out weak events; set a fixed value to compare CDPs.")
        self.smax_spin.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.smax_spin.valueChanged.connect(self._update_sem_levels)   # display only: no recompute
        bar.addWidget(self.smax_spin)

        bar.addStretch(1)
        button("Save", self.save_picks, "Ctrl+S")
        button("Load picks", self.load_picks_dialog)
        button("Export field", self.export_field, "Interpolated velocity field")
        self.export_btn = QtWidgets.QPushButton("Export NMO ▾")
        self.export_btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        menu = QtWidgets.QMenu(self)
        menu.addAction("This CDP  ->  SEG-Y", self.export_nmo_current)
        menu.addAction("All CDPs (interpolated velocity field)  ->  SEG-Y + stack", self.export_nmo_all)
        self.export_btn.setMenu(menu)
        bar.addWidget(self.export_btn)

        # --- plots
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw, 1)
        self.sem_vb = PickViewBox(self)
        self.p_raw = self.glw.addPlot(row=0, col=0, title="Raw gather")
        self.p_nmo = self.glw.addPlot(row=0, col=1, title="NMO-corrected")
        self.p_sem = self.glw.addPlot(row=0, col=2, title="Semblance  (click=add, drag=move, right-click=delete)",
                                      viewBox=self.sem_vb)
        self.p_int = self.glw.addPlot(row=0, col=3, title="Interval vel (Dix)")
        for r, c in ((0, 2.2), (1, 2.2), (2, 3.2), (3, 1.2)):
            self.glw.ci.layout.setColumnStretchFactor(r, int(c * 10))
        for p in (self.p_raw, self.p_nmo, self.p_int):
            p.setYLink(self.p_sem)
        for p in (self.p_raw, self.p_nmo, self.p_sem, self.p_int):
            p.showGrid(x=False, y=True, alpha=0.25)
        self.p_raw.getViewBox().invertY(True)
        self.p_nmo.getViewBox().invertY(True)
        self.p_int.getViewBox().invertY(True)
        self.p_raw.setLabel("bottom", "offset (m)")
        self.p_nmo.setLabel("bottom", "offset (m)")
        self.p_sem.setLabel("bottom", "velocity (m/s)")
        self.p_int.setLabel("bottom", "m/s")
        self.p_raw.setLabel("left", "time (s)")
        self.p_nmo.hideAxis("left")
        self.p_int.hideAxis("left")

        self.img_raw = pg.ImageItem(); self.img_raw.setLookupTable(GRAY.getLookupTable(0, 1, 256))
        self.img_nmo = pg.ImageItem(); self.img_nmo.setLookupTable(GRAY.getLookupTable(0, 1, 256))
        self.img_sem = pg.ImageItem(); self.img_sem.setLookupTable(JET.getLookupTable(0, 1, 256))
        self.p_raw.addItem(self.img_raw)
        self.p_nmo.addItem(self.img_nmo)
        self.p_sem.addItem(self.img_sem)
        self.moveout_curve = pg.PlotCurveItem(pen=pg.mkPen((255, 60, 60), width=1.2), connect="finite")
        self.p_raw.addItem(self.moveout_curve)
        self.pick_line = pg.PlotCurveItem(pen=pg.mkPen("w", width=2))
        self.pick_pts = pg.ScatterPlotItem(size=11, pen=pg.mkPen("k", width=1.5))
        self.p_sem.addItem(self.pick_line)
        self.p_sem.addItem(self.pick_pts)
        self.int_curve = pg.PlotCurveItem(pen=pg.mkPen((80, 220, 80), width=2))
        self.p_int.addItem(self.int_curve)
        self.int_bad = pg.ScatterPlotItem(size=11, symbol="x", pen=pg.mkPen("r", width=2))
        self.p_int.addItem(self.int_bad)

        self.status = QtWidgets.QLabel("Open a SEG-Y file to begin.")
        self.status.setStyleSheet("padding:3px; font-family: monospace;")
        lay.addWidget(self.status)
        self.cursor_lbl = QtWidgets.QLabel("")
        self.cursor_lbl.setStyleSheet("padding:0 3px; font-family: monospace; color:#888;")
        lay.addWidget(self.cursor_lbl)
        self._mouse_proxy = pg.SignalProxy(self.p_sem.scene().sigMouseMoved, rateLimit=30,
                                           slot=self._on_mouse_moved)

        # --- shortcuts
        def sc(key, slot):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=slot)
        sc("Left", lambda: self.step_cdp(-1)); sc("PgUp", lambda: self.step_cdp(-1))
        sc("Right", lambda: self.step_cdp(+1)); sc("PgDown", lambda: self.step_cdp(+1))
        sc("A", self.auto_pick); sc("C", self.copy_prev); sc("Del", self.clear_picks)
        sc("Ctrl+S", self.save_picks); sc("Ctrl+O", self.open_segy_dialog)

    # ----------------------------------------------------------- data loading
    def open_segy_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open SEG-Y", "", "SEG-Y (*.sgy *.segy *.SGY);;All (*)")
        if path:
            self.load_segy(path)

    def load_segy(self, path):
        self.status.setText(f"Reading {path} ...")
        QtWidgets.QApplication.processEvents()
        self.gathers, self.dt = core.read_gathers(path)
        self.cdps = sorted(self.gathers)
        self.segy_path = path
        if self.picks_path is None:
            self.picks_path = os.path.splitext(path)[0] + ".picks.json"
        self.picks = {}
        self.spec_cache.clear()
        self.cdp_box.blockSignals(True)
        self.cdp_box.clear()
        for c in self.cdps:
            self.cdp_box.addItem(str(c), c)
        self.cdp_box.blockSignals(False)
        nt = next(iter(self.gathers.values()))[0].shape[1]
        self.tmax = nt * self.dt
        self.p_sem.setYRange(0, self.tmax, padding=0)
        self.p_sem.setXRange(self.vmin_spin.value(), self.vmax_spin.value(), padding=0)
        self.p_int.setXRange(self.vmin_spin.value(), self.vmax_spin.value(), padding=0)
        self.set_cdp(self.cdps[0])

    def set_cdp(self, cdp):
        self.cdp = cdp
        self.cdp_box.blockSignals(True)
        self.cdp_box.setCurrentIndex(self.cdps.index(cdp))
        self.cdp_box.blockSignals(False)
        g, offs = self.gathers[cdp]
        nx, nt = g.shape
        dx = (offs[-1] - offs[0]) / max(nx - 1, 1)
        rect = QtCore.QRectF(offs[0] - dx / 2, 0, offs[-1] - offs[0] + dx, nt * self.dt)
        self.img_raw.setImage(g, autoLevels=False)
        self.img_raw.setRect(rect)
        # setRect scales by the item's current image size, so the item must hold data first
        # (otherwise the very first CDP shown after opening a file renders as a blank panel).
        self.img_nmo.setImage(g, autoLevels=False)
        self.img_nmo.setRect(rect)
        self.p_raw.setXRange(rect.left(), rect.right(), padding=0)
        self.p_nmo.setXRange(rect.left(), rect.right(), padding=0)
        self._update_levels()
        self._compute_spectrum_for_current()
        self.refresh()

    def step_cdp(self, d):
        if self.cdp is None:
            return
        i = self.cdps.index(self.cdp) + d
        if 0 <= i < len(self.cdps):
            self.set_cdp(self.cdps[i])

    def _on_cdp_combo(self, i):
        if i >= 0 and self.cdps:
            self.set_cdp(self.cdps[i])

    # ------------------------------------------------------------- spectrum
    @property
    def method(self):
        return self.method_box.currentData()

    def _spec_key(self):
        return (self.cdp, self.vmin_spin.value(), self.vmax_spin.value(), self.dv_spin.value(),
                self.win_spin.value(), self.stretch_slider.value(), self.method)

    def _compute_spectrum_for_current(self):
        key = self._spec_key()
        self.vels = np.arange(self.vmin_spin.value(), self.vmax_spin.value() + 1e-6, self.dv_spin.value(), dtype=np.float64)
        self.t0s = np.arange(0.1, self.tmax - 0.05, 0.008)
        if key in self.spec_cache:
            self.S = self.spec_cache[key]
        else:
            self.status.setText(f"Computing velocity spectrum ({core.SEMBLANCE_METHODS[self.method]}) ...")
            QtWidgets.QApplication.processEvents()
            g, offs = self.gathers[self.cdp]
            self.S = core.velocity_spectrum(g, offs, self.dt, self.t0s, self.vels, self.method,
                                            window_s=self.win_spin.value() / 1000.0,
                                            stretch=self.stretch_slider.value() / 100.0)
            self.spec_cache[key] = self.S
        dv, dt0 = self.vels[1] - self.vels[0], self.t0s[1] - self.t0s[0]
        self.p_sem.setTitle(f"Semblance: {core.SEMBLANCE_METHODS[self.method]}  "
                            "(click=add, drag=move, right-click=delete)")
        self.img_sem.setImage(self.S.T, autoLevels=False)
        self._update_sem_levels()
        self.img_sem.setRect(QtCore.QRectF(self.vels[0] - dv / 2, self.t0s[0] - dt0 / 2,
                                           self.vels[-1] - self.vels[0] + dv,
                                           self.t0s[-1] - self.t0s[0] + dt0))

    def _update_sem_levels(self, *_):
        if self.S is None:
            return
        hi = self.smax_spin.value() or max(float(self.S.max()), 0.3)    # 0 -> Auto
        self.img_sem.setLevels((0.0, hi))

    def _schedule_recompute(self, *_):
        if self.cdp is not None:
            self._recompute_timer.start()

    def _recompute_spectrum(self):
        self.p_sem.setXRange(self.vmin_spin.value(), self.vmax_spin.value(), padding=0)
        self.p_int.setXRange(self.vmin_spin.value(), self.vmax_spin.value(), padding=0)
        self._compute_spectrum_for_current()
        self.refresh()

    def _on_stretch(self, v):
        self.stretch_lbl.setText(str(v))
        self.refresh(nmo_only=True)          # NMO panel updates instantly
        self._schedule_recompute()           # spectrum follows after a short pause

    def _update_levels(self, *_):
        if self.cdp is None:
            return
        g, _ = self.gathers[self.cdp]
        # clip level from a high percentile of |amplitude|; larger Gain slider -> smaller clip -> stronger display
        clip = float(np.percentile(np.abs(g), 99.9)) * (40.0 / self.gain_slider.value())
        self.img_raw.setLevels((-clip, clip))
        self.img_nmo.setLevels((-clip, clip))

    # ---------------------------------------------------------------- picks
    def cur_picks(self):
        return self.picks.setdefault(self.cdp, [])

    def add_pick(self, t, v):
        if self.cdp is None or not (0.05 < t < self.tmax) or not (self.vels[0] <= v <= self.vels[-1]):
            return
        P = self.cur_picks()
        for p in P:                                   # replace a pick that is too close in time
            if abs(p[0] - t) < MIN_PICK_DT:
                p[0], p[1] = t, v
                break
        else:
            P.append([t, v])
        P.sort()
        self._changed()

    def nearest_pick(self, t, v, vb, thresh=GRAB_THRESH):
        P = self.picks.get(self.cdp, [])
        if not P:
            return None
        (x0, x1), (y0, y1) = vb.viewRange()
        d = [np.hypot((v - pv) / (x1 - x0), (t - pt) / (y1 - y0)) for pt, pv in P]
        i = int(np.argmin(d))
        return i if d[i] < thresh else None

    def delete_nearest(self, t, v, vb):
        i = self.nearest_pick(t, v, vb, thresh=GRAB_THRESH * 2)
        if i is not None:
            del self.cur_picks()[i]
            self._changed()

    def move_pick(self, idx, t, v):
        P = self.cur_picks()
        if idx >= len(P):
            return
        lo = P[idx - 1][0] + MIN_PICK_DT if idx > 0 else 0.05
        hi = P[idx + 1][0] - MIN_PICK_DT if idx < len(P) - 1 else self.tmax - 0.01
        P[idx][0] = float(np.clip(t, lo, hi))
        P[idx][1] = float(np.clip(v, self.vels[0], self.vels[-1]))
        self._changed()

    def clear_picks(self):
        if self.cdp is not None and self.picks.get(self.cdp):
            self.picks[self.cdp] = []
            self._changed()

    def copy_prev(self):
        if self.cdp is None:
            return
        i = self.cdps.index(self.cdp)
        for c in reversed(self.cdps[:i]):
            if self.picks.get(c):
                self.picks[self.cdp] = [list(p) for p in self.picks[c]]
                self._changed()
                return
        self.status.setText("No earlier CDP has picks to copy.")

    def auto_pick(self):
        if self.cdp is None:
            return
        raw = core.pick_peaks(self.S, self.t0s, self.vels, thresh=core.AUTOPICK_THRESH[self.method])
        good = core.dix_qc(raw, vmin=float(self.vels[0]))
        self.picks[self.cdp] = [[float(t), float(v)] for t, v, _ in good]
        self._changed()
        self.status.setText(f"Auto-pick: {len(good)} picks kept, {len(raw) - len(good)} rejected by Dix QC.")

    def _changed(self):
        self.dirty = True
        self.refresh()

    # -------------------------------------------------------------- display
    def refresh(self, nmo_only=False):
        if self.cdp is None:
            return
        g, offs = self.gathers[self.cdp]
        P = self.picks.get(self.cdp, [])
        t = np.array([p[0] for p in P]); v = np.array([p[1] for p in P])
        gc = core.nmo(g, offs, self.dt, t, v, self.stretch_slider.value() / 100.0)
        self.img_nmo.setImage(gc, autoLevels=False)
        if nmo_only:
            return
        # picks on semblance
        self.pick_line.setData(v, t)
        ivs = core.interval_velocities(t, v) if len(t) else []
        bad = [k for k, (_, _, vi) in enumerate(ivs) if not np.isfinite(vi) or vi < 1000]
        brushes = [pg.mkBrush((255, 60, 60) if k in bad else (255, 255, 255)) for k in range(len(t))]
        self.pick_pts.setData(v, t, brush=brushes)
        # moveout overlay on raw gather
        mx, my = core.moveout_curves(t, v, offs)
        self.moveout_curve.setData(mx, my)
        # Dix interval step plot
        xs, ys = [], []
        for ta, tb, vi in ivs:
            if np.isfinite(vi):
                xs += [vi, vi]; ys += [ta, tb]
            else:
                xs += [np.nan, np.nan]; ys += [ta, tb]
        self.int_curve.setData(np.array(xs), np.array(ys), connect="finite")
        self.int_bad.setData([self.vels[0] + 100] * len(bad), [(ivs[k][0] + ivs[k][1]) / 2 for k in bad])
        # status
        n_picked = sum(1 for c in self.cdps if self.picks.get(c))
        msg = f"CDP {self.cdp} ({self.cdps.index(self.cdp) + 1}/{len(self.cdps)})   picks: {len(P)}   CDPs picked: {n_picked}/{len(self.cdps)}"
        if bad:
            tb = ", ".join(f"{ivs[k][0]:.2f}-{ivs[k][1]:.2f}s" for k in bad)
            msg += f"   ⚠ non-physical interval velocity: {tb}"
        if self.dirty:
            msg += "   *unsaved*"
        self.status.setText(msg)

    def _on_mouse_moved(self, args):
        pos = args[0]
        if self.p_sem.sceneBoundingRect().contains(pos):
            p = self.sem_vb.mapSceneToView(pos)
            txt = f"t0 = {p.y():.3f} s   v = {p.x():.0f} m/s"
            if self.S is not None and self.vels is not None:
                i = int(np.clip(round((p.y() - self.t0s[0]) / (self.t0s[1] - self.t0s[0])), 0, len(self.t0s) - 1))
                j = int(np.clip(round((p.x() - self.vels[0]) / (self.vels[1] - self.vels[0])), 0, len(self.vels) - 1))
                txt += f"   semblance = {self.S[i, j]:.2f}"
            self.cursor_lbl.setText(txt)

    # ------------------------------------------------------------------- I/O
    def save_picks(self):
        if self.segy_path is None:
            return
        path = self.picks_path
        data = {"segy": os.path.basename(self.segy_path),
                "picks": {str(c): p for c, p in sorted(self.picks.items()) if p}}
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        txt = os.path.splitext(path)[0] + ".txt"
        with open(txt, "w") as f:
            f.write("# cdp  t0_s  v_nmo_m/s\n")
            for c, p in sorted(self.picks.items()):
                for t, v in p:
                    f.write(f"{c} {t:.4f} {v:.1f}\n")
        self.dirty = False
        self.refresh()
        self.status.setText(self.status.text() + f"   saved -> {os.path.basename(path)}, {os.path.basename(txt)}")

    def load_picks_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load picks", "", "Picks (*.json)")
        if path:
            self.load_picks(path)

    def load_picks(self, path):
        with open(path) as f:
            data = json.load(f)
        self.picks = {int(c): [list(map(float, p)) for p in P] for c, P in data["picks"].items()}
        self.picks_path = path
        self.dirty = False
        self.refresh()

    def export_field(self):
        if not any(self.picks.values()):
            self.status.setText("Nothing to export: no picks yet.")
            return
        tgrid = np.arange(0.0, self.tmax, 0.1)
        field = core.velocity_field(self.picks, np.array(self.cdps, float), tgrid)
        path = os.path.splitext(self.picks_path or "velocity")[0] + ".velfield.txt"
        with open(path, "w") as f:
            f.write("# interpolated NMO velocity field (linear in time, linear across CDPs)\n")
            f.write("# cdp " + " ".join(f"t={t:.1f}" for t in tgrid) + "\n")
            for c, row in zip(self.cdps, field):
                f.write(f"{c} " + " ".join(f"{x:.0f}" for x in row) + "\n")
        self.status.setText(f"Exported velocity field for {len(self.cdps)} CDPs -> {os.path.basename(path)}")

    def _export_base(self):
        return os.path.splitext(self.segy_path)[0]

    def export_nmo_current(self):
        """NMO-correct the CDP on screen with its own picks and write it to SEG-Y."""
        if self.cdp is None or not self.picks.get(self.cdp):
            self.status.setText("Export NMO: pick velocities for this CDP first.")
            return
        dst = f"{self._export_base()}.nmo_cdp{self.cdp}.sgy"
        try:
            info = core.export_nmo(self.segy_path, dst, self.gathers, self.dt, self.picks, [self.cdp],
                                   stretch=self.stretch_slider.value() / 100.0, use_field=False)
        except Exception as e:                       # report in the UI instead of crashing
            self.status.setText(f"Export NMO failed: {e}")
            return
        self.status.setText(f"Exported {info['n_traces']} NMO-corrected traces (CDP {self.cdp}) -> {os.path.basename(dst)}")

    def export_nmo_all(self):
        """NMO-correct every CDP with the interpolated velocity field; also write a stacked section."""
        if not any(self.picks.values()):
            self.status.setText("Export NMO: no picks yet.")
            return
        base = self._export_base()
        dst, stk = f"{base}.nmo.sgy", f"{base}.stack.sgy"
        self.status.setText("Exporting NMO-corrected gathers for all CDPs ...")
        QtWidgets.QApplication.processEvents()
        try:
            info = core.export_nmo(self.segy_path, dst, self.gathers, self.dt, self.picks, self.cdps,
                                   stretch=self.stretch_slider.value() / 100.0, stack_path=stk, use_field=True)
        except Exception as e:
            self.status.setText(f"Export NMO failed: {e}")
            return
        npk = sum(1 for c in self.cdps if self.picks.get(c))
        self.status.setText(f"Exported {info['n_cdps']} CDPs / {info['n_traces']} traces -> {os.path.basename(dst)} "
                            f"and stack -> {os.path.basename(stk)}   (velocity field from {npk} picked CDP(s))")

    def closeEvent(self, ev):
        if self.dirty:
            r = QtWidgets.QMessageBox.question(self, "Unsaved picks", "Save picks before closing?",
                                               QtWidgets.QMessageBox.StandardButton.Yes |
                                               QtWidgets.QMessageBox.StandardButton.No |
                                               QtWidgets.QMessageBox.StandardButton.Cancel)
            if r == QtWidgets.QMessageBox.StandardButton.Cancel:
                ev.ignore(); return
            if r == QtWidgets.QMessageBox.StandardButton.Yes:
                self.save_picks()
        ev.accept()


def main():
    ap = argparse.ArgumentParser(description="Interactive NMO velocity picker")
    ap.add_argument("segy", nargs="?", help="SEG-Y file with CDP-sorted gathers")
    ap.add_argument("--picks", help="picks JSON to load/save")
    a = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    w = VelocityPicker(a.segy, a.picks)
    w.show()
    if not a.segy:
        w.open_segy_dialog()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
