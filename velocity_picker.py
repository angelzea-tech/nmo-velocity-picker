# Copyright 2026 Angel Zea
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Interactive NMO velocity picker for CDP gathers (SEG-Y).

Mouse (on the semblance panel)
    left click ........ add pick
    left drag ......... move the pick under the cursor (or pan, if none)
    right click ....... delete nearest pick
    wheel / right drag  zoom

Keys
    Left/Right or PgUp/PgDn  previous / next CDP
    A  auto-pick     C  copy picks from the NEAREST CDP that has picks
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


def make_rgb_triangle_pixmap(f_r, f_g, f_b, size=106):
    """Render a ternary RGB legend triangle (top=B, bottom-left=R, bottom-right=G)."""
    img = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    img.fill(QtCore.Qt.GlobalColor.transparent)
    xB, yB = size * 0.50, size * 0.16
    xR, yR = size * 0.16, size * 0.80
    xG, yG = size * 0.84, size * 0.80
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    denom = (yG - yB) * (xR - xB) + (xB - xG) * (yR - yB)
    lR = ((yG - yB) * (xx - xB) + (xB - xG) * (yy - yB)) / denom
    lG = ((yB - yR) * (xx - xB) + (xR - xB) * (yy - yB)) / denom
    lB = 1.0 - lR - lG
    inside = (lR >= 0.0) & (lG >= 0.0) & (lB >= 0.0)
    mx = np.maximum(np.maximum(lR, lG), lB)
    mx = np.where(mx > 0.0, mx, 1.0)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(255.0 * lB / mx, 0, 255)
    rgba[..., 1] = np.clip(255.0 * lG / mx, 0, 255)
    rgba[..., 2] = np.clip(255.0 * lR / mx, 0, 255)
    rgba[..., 3] = np.where(inside, 255, 0)
    buf = QtGui.QImage(rgba.data, size, size, 4 * size, QtGui.QImage.Format.Format_ARGB32)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.drawImage(0, 0, buf)
    p.setPen(QtGui.QPen(QtCore.Qt.GlobalColor.white, 1.5))
    p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(xB, yB), QtCore.QPointF(xR, yR), QtCore.QPointF(xG, yG)]))
    p.setFont(QtGui.QFont("Sans", 8, QtGui.QFont.Weight.Bold))
    p.drawText(QtCore.QRectF(0, 0, size, yB - 1), QtCore.Qt.AlignmentFlag.AlignCenter, f"{f_b:g}Hz")
    p.setPen(QtGui.QColor(255, 110, 110))
    p.drawText(QtCore.QRectF(0, yR + 1, size * 0.5, size - yR - 1), QtCore.Qt.AlignmentFlag.AlignCenter, f"{f_r:g}Hz")
    p.setPen(QtGui.QColor(110, 255, 110))
    p.drawText(QtCore.QRectF(size * 0.5, yG + 1, size * 0.5, size - yG - 1), QtCore.Qt.AlignmentFlag.AlignCenter, f"{f_g:g}Hz")
    p.end()
    return QtGui.QPixmap.fromImage(img)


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
    def __init__(self, segy_path=None, picks_path=None, abs_offsets=True):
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
        self._disp_raw = None          # gather as displayed (band-pass and AGC applied if enabled)
        self._filt_cache = {}          # (cdp, (f_low, f_high)) -> band-passed gather
        self._mix_cache = {}           # (cdp, band-pass, interpolation, spatial params) -> spatially filtered gather
        self._ip_cache = {}            # (cdp, band-pass, interpolation params) -> (interpolated gather, offsets)
        self._ip_msgs = {}             # cdp -> why the interpolation could not be applied
        self._cols = None              # image column -> trace index (true-offset display)
        self._rect = None              # image rectangle (offset x time) of the gather panels
        self.n_negative = 0            # negative-offset traces in the file
        self.dirty = False

        self._build_ui()
        self.abs_chk.blockSignals(True)
        self.abs_chk.setChecked(abs_offsets)
        self.abs_chk.blockSignals(False)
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
        bar2 = QtWidgets.QHBoxLayout()          # second row: gather display / processing
        lay.addLayout(bar2)
        bar3 = QtWidgets.QHBoxLayout()          # third row: offset interpolation
        lay.addLayout(bar3)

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
        button("Copy nearest (C)", self.copy_nearest,
               "Copy the picks of the nearest CDP that has picks (by CDP number, before or after; ties go to the lower CDP)")
        button("Clear (Del)", self.clear_picks)
        bar.addSpacing(12)

        self.abs_chk = QtWidgets.QCheckBox("|offset|")
        self.abs_chk.setToolTip("Fold split-spread gathers: use the ABSOLUTE offset and order traces by it. Moveout depends on "
                                "|offset| only, so neighbouring traces then have similar moveout, which is what the spatial "
                                "mean/median filter needs. Untick to see signed offsets.")
        self.abs_chk.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.abs_chk.toggled.connect(self._on_abs_toggled)
        bar2.addWidget(self.abs_chk)
        bar2.addSpacing(12)
        bar2.addWidget(QtWidgets.QLabel("Stretch mute %"))
        self.stretch_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.stretch_slider.setRange(5, 100)
        self.stretch_slider.setValue(30)
        self.stretch_slider.setFixedWidth(110)
        self.stretch_slider.valueChanged.connect(self._on_stretch)
        bar2.addWidget(self.stretch_slider)
        self.stretch_lbl = QtWidgets.QLabel("30")
        self.stretch_lbl.setMinimumWidth(24)
        bar2.addWidget(self.stretch_lbl)

        bar2.addWidget(QtWidgets.QLabel("Gain"))
        self.gain_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.gain_slider.setRange(5, 100)
        self.gain_slider.setValue(40)
        self.gain_slider.setFixedWidth(90)
        self.gain_slider.valueChanged.connect(self._update_levels)
        bar2.addWidget(self.gain_slider)

        self.agc_chk = QtWidgets.QCheckBox("AGC")
        self.agc_chk.setChecked(True)
        self.agc_chk.setToolTip("Automatic gain control on the two gather panels (display only: "
                                "semblance, NMO correction and exports use the unscaled data)")
        self.agc_chk.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.agc_chk.toggled.connect(self._on_agc_changed)
        bar2.addWidget(self.agc_chk)
        self.agc_spin = QtWidgets.QSpinBox()
        self.agc_spin.setRange(20, 5000)
        self.agc_spin.setValue(500)
        self.agc_spin.setSingleStep(50)
        self.agc_spin.setSuffix(" ms")
        self.agc_spin.setToolTip("AGC window length. Shorter = stronger equalisation (and more risk of "
                                 "boosting noise); longer = gentler.")
        self.agc_spin.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.agc_spin.valueChanged.connect(self._on_agc_changed)
        bar2.addWidget(self.agc_spin)
        self.agc_type = QtWidgets.QComboBox()
        for key, label in core.AGC_METHODS.items():
            self.agc_type.addItem(label, key)
        self.agc_type.setToolTip("AGC amplitude measure: RMS (root-mean-square) or Mean |a| (mean absolute amplitude) "
                                 "in the sliding window. Display only.")
        self.agc_type.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.agc_type.currentIndexChanged.connect(self._on_agc_changed)
        bar2.addWidget(self.agc_type)
        bar2.addSpacing(16)

        self.bp_chk = QtWidgets.QCheckBox("Band-pass")
        self.bp_chk.setToolTip("Zero-phase Butterworth band-pass applied to the INPUT gathers: it affects the displayed "
                               "gathers, the velocity spectrum and the NMO panel. Exports stay unfiltered unless you "
                               "tick the option in the Export NMO menu.")
        self.bp_chk.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.bp_chk.toggled.connect(self._apply_filter_change)
        bar2.addWidget(self.bp_chk)

        def hz_spin(val, tip):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(0.0, 500.0)
            s.setDecimals(1)
            s.setSingleStep(1.0)
            s.setValue(val)
            s.setSuffix(" Hz")
            s.setToolTip(tip)
            s.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            s.valueChanged.connect(self._filter_spin_changed)
            return s
        bar2.addWidget(QtWidgets.QLabel("low"))
        self.bp_lo = hz_spin(8.0, "Low cut (-6 dB corner). 0 = no low cut.")
        bar2.addWidget(self.bp_lo)
        bar2.addWidget(QtWidgets.QLabel("high"))
        self.bp_hi = hz_spin(60.0, "High cut (-6 dB corner). Set to the Nyquist frequency for no high cut.")
        bar2.addWidget(self.bp_hi)
        bar2.addSpacing(16)

        bar2.addWidget(QtWidgets.QLabel("Spatial filter"))
        self.sf_box = QtWidgets.QComboBox()
        self.sf_box.addItem("Off", None)
        for key, label in core.SPATIAL_FILTERS.items():
            self.sf_box.addItem(label, key)
        self.sf_box.setToolTip("CDP-offset spatial filter on the INPUT gathers (after the band-pass). Averages or takes the "
                               "median over adjacent CDPs and offsets to suppress random noise. Best on flat (NMO-corrected) "
                               "gathers: it smears dipping or hyperbolic events and flattens AVO trends.")
        self.sf_box.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.sf_box.currentIndexChanged.connect(self._apply_filter_change)
        bar2.addWidget(self.sf_box)

        def n_spin(val, hi, tip):
            s = QtWidgets.QSpinBox()
            s.setRange(1, hi)
            s.setSingleStep(2)                               # odd window sizes only
            s.setValue(val)
            s.setToolTip(tip)
            s.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            s.valueChanged.connect(self._sf_spin_changed)
            return s
        bar2.addWidget(QtWidgets.QLabel("CDPs"))
        self.sf_ncdp = n_spin(3, 15, "Number of adjacent CDPs in the window (odd). 1 = no CDP averaging.")
        bar2.addWidget(self.sf_ncdp)
        bar2.addWidget(QtWidgets.QLabel("offsets"))
        self.sf_noff = n_spin(3, 21, "Offset window in median trace spacings (odd): half-width = (n-1)/2 x the median spacing. "
                                     "Neighbouring CDPs rarely share exact offsets, so 1 only matches identical offsets.")
        bar2.addWidget(self.sf_noff)
        bar2.addStretch(1)

        bar3.addWidget(QtWidgets.QLabel("Offset interpolation"))
        self.ip_box = QtWidgets.QComboBox()
        self.ip_box.addItem("Off", None)
        for key, label in core.INTERPOLATORS.items():
            self.ip_box.addItem(label, key)
        self.ip_box.setToolTip("Fill in missing traces / regularise the offsets of the INPUT gathers (after the band-pass, before the "
                               "spatial filter). MWNI handles irregular offsets directly. Spitz f-x prediction needs the traces on a "
                               "regular lattice WITH consecutive traces, and says why when it cannot run. Works best on NMO-corrected "
                               "(flat) gathers: steep or hyperbolic events are spatially aliased at sparse spacing.")
        self.ip_box.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.ip_box.currentIndexChanged.connect(self._apply_filter_change)
        bar3.addWidget(self.ip_box)

        def ip_spin(cls, lo, hi, val, tip, **kw):
            s = cls()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setToolTip(tip)
            s.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            for k, v in kw.items():
                getattr(s, k)(v)
            s.valueChanged.connect(self._ip_spin_changed)
            return s
        bar3.addWidget(QtWidgets.QLabel("grid"))
        self.ip_dx = ip_spin(QtWidgets.QSpinBox, 1, 1000, 50, "MWNI: output offset spacing (m). Every CDP lands on multiples of it, "
                             "inside its own offset range (no extrapolation). Spitz ignores it (it uses the data's own lattice, halved).",
                             setSuffix=" m")
        bar3.addWidget(self.ip_dx)
        bar3.addWidget(QtWidgets.QLabel("f max"))
        self.ip_fmax = ip_spin(QtWidgets.QSpinBox, 5, 250, 60, "Highest frequency that is interpolated. Above it the output is zero, "
                               "so keep it at or above the band-pass high cut.", setSuffix=" Hz")
        bar3.addWidget(self.ip_fmax)
        bar3.addWidget(QtWidgets.QLabel("dip limit"))
        self.ip_vmin = ip_spin(QtWidgets.QSpinBox, 0, 200000, 0, "MWNI: lowest apparent velocity allowed in the model (dip fan). "
                               "none = no limit. For NMO-corrected, nearly flat gathers 30000-100000 gave the best hold-out results on "
                               "real data; do NOT use a tight limit on uncorrected (hyperbolic) gathers, it would flatten the events.",
                               setSpecialValueText="none", setSingleStep=1000, setSuffix=" m/s")
        bar3.addWidget(self.ip_vmin)
        bar3.addWidget(QtWidgets.QLabel("damping"))
        self.ip_mu = ip_spin(QtWidgets.QDoubleSpinBox, 0.001, 10.0, 1.0, "MWNI damping relative to the model energy. Higher suppresses noise "
                             "(1 reduces it; 1e-3 amplified it 1.7x in tests); lower it for very clean data.", setDecimals=3, setSingleStep=0.1)
        bar3.addWidget(self.ip_mu)
        bar3.addStretch(1)
        self._filter_timer = QtCore.QTimer(singleShot=True, interval=200)     # debounce typing / arrow clicks
        self._filter_timer.timeout.connect(self._apply_filter_change)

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
        self.method_box.currentIndexChanged.connect(self._on_method_changed)
        bar.addWidget(self.method_box)

        self._rgb_widgets = []
        for ch, val, color, tip in (
            ("R", 10.0, "#e04040", "Low main frequency mapped to Red (Hz)"),
            ("G", 15.0, "#30a030", "Mid main frequency mapped to Green (Hz)"),
            ("B", 20.0, "#4070e0", "High main frequency mapped to Blue (Hz)"),
        ):
            lbl = QtWidgets.QLabel(ch)
            lbl.setStyleSheet(f"color:{color}; font-weight:bold;")
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(0.5, 500.0)
            s.setDecimals(1)
            s.setSingleStep(1.0)
            s.setValue(val)
            s.setSuffix(" Hz")
            s.setToolTip(tip)
            s.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            s.valueChanged.connect(self._rgb_spin_changed)
            bar.addWidget(lbl)
            bar.addWidget(s)
            self._rgb_widgets.extend((lbl, s))
            setattr(self, f"rgb_{ch.lower()}", s)
        self.rgb_env_chk = QtWidgets.QCheckBox("Envelope")
        self.rgb_env_chk.setToolTip("Use demeaned analytic envelope semblance per RGB frequency band (phase-insensitive)")
        self.rgb_env_chk.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.rgb_env_chk.toggled.connect(self._rgb_spin_changed)
        bar.addWidget(self.rgb_env_chk)
        self._rgb_widgets.append(self.rgb_env_chk)
        for w in self._rgb_widgets:
            w.setVisible(False)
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
        menu.addSeparator()
        self.export_filtered_act = menu.addAction("Include the input filters (band-pass, spatial) in exported gathers")
        self.export_filtered_act.setCheckable(True)
        self.export_filtered_act.setChecked(False)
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
        self._sem_lut = JET.getLookupTable(0, 1, 256)
        self.img_sem = pg.ImageItem(); self.img_sem.setLookupTable(self._sem_lut)
        self._rgb_legend = QtWidgets.QGraphicsPixmapItem()
        self._rgb_legend.setParentItem(self.sem_vb)
        self._rgb_legend.setZValue(100)
        self._rgb_legend.setVisible(False)
        self.sem_vb.sigResized.connect(self._place_rgb_legend)
        # thousands of samples are squeezed into a few hundred screen pixels: average them (anti-aliased)
        # instead of dropping samples, otherwise aliasing makes the data look noisier than it is
        self.img_raw.setAutoDownsample(True)
        self.img_nmo.setAutoDownsample(True)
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
        sc("A", self.auto_pick); sc("C", self.copy_nearest); sc("Del", self.clear_picks)
        sc("Ctrl+S", self.save_picks); sc("Ctrl+O", self.open_segy_dialog)

    # ----------------------------------------------------------- data loading
    def open_segy_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open SEG-Y", "", "SEG-Y (*.sgy *.segy *.SGY);;All (*)")
        if path:
            self.load_segy(path)

    def load_segy(self, path):
        self.status.setText(f"Reading {path} ...")
        QtWidgets.QApplication.processEvents()
        self.segy_path = path
        self._read_gathers(path)
        if self.picks_path is None:
            self.picks_path = os.path.splitext(path)[0] + ".picks.json"
        self.picks = {}
        self.spec_cache.clear()
        self._filt_cache.clear()
        self._mix_cache.clear()
        self._ip_cache.clear()
        self._ip_msgs.clear()
        nyq = 0.5 / self.dt
        for s in (self.bp_lo, self.bp_hi):
            s.blockSignals(True); s.setMaximum(nyq); s.blockSignals(False)
        self.bp_hi.blockSignals(True); self.bp_hi.setValue(min(self.bp_hi.value(), nyq)); self.bp_hi.blockSignals(False)
        rgb_max = max(1.0, nyq - 0.5)
        for s in (self.rgb_r, self.rgb_g, self.rgb_b):
            s.blockSignals(True); s.setMaximum(rgb_max); s.setValue(min(s.value(), rgb_max)); s.blockSignals(False)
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

    def _read_gathers(self, path):
        """(Re)read the gathers with the current |offset| setting."""
        self.gathers, self.dt = core.read_gathers(path, abs_offsets=self.abs_chk.isChecked())
        self.cdps = sorted(self.gathers)
        self.n_negative = core.negative_offset_count(path)

    def _on_abs_toggled(self, *_):
        if self.segy_path is None:
            return
        self._read_gathers(self.segy_path)
        self.spec_cache.clear()
        self._filt_cache.clear()
        self._mix_cache.clear()
        self._ip_cache.clear()
        self._ip_msgs.clear()
        self.set_cdp(self.cdp if self.cdp in self.gathers else self.cdps[0])      # picks are kept

    def set_cdp(self, cdp):
        self.cdp = cdp
        self.cdp_box.blockSignals(True)
        self.cdp_box.setCurrentIndex(self.cdps.index(cdp))
        self.cdp_box.blockSignals(False)
        self._place_gather_images(reset_view=True)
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

    def _is_rgb(self):
        return self.method in ("rgb", "rgb_gauss")

    def rgb_freqs(self):
        return (self.rgb_r.value(), self.rgb_g.value(), self.rgb_b.value())

    def _on_method_changed(self, *_):
        is_rgb = self._is_rgb()
        for w in self._rgb_widgets:
            w.setVisible(is_rgb)
        self._update_rgb_legend()
        self._schedule_recompute()

    def _rgb_spin_changed(self, *_):
        if self._is_rgb():
            self._update_rgb_legend()
            self._schedule_recompute()

    def _update_rgb_legend(self):
        is_rgb = self._is_rgb()
        self._rgb_legend.setVisible(is_rgb)
        if is_rgb:
            self._rgb_legend.setPixmap(make_rgb_triangle_pixmap(*self.rgb_freqs()))
            self._place_rgb_legend()

    def _place_rgb_legend(self, *_):
        if not self._rgb_legend.isVisible():
            return
        r = self.sem_vb.boundingRect()
        pm = self._rgb_legend.pixmap()
        self._rgb_legend.setPos(max(0.0, r.right() - pm.width() - 8),
                                max(0.0, r.bottom() - pm.height() - 8))

    def _spec_key(self):
        return (self.cdp, self.vmin_spin.value(), self.vmax_spin.value(), self.dv_spin.value(),
                self.win_spin.value(), self.stretch_slider.value(), self.method,
                (self.rgb_freqs(), self.rgb_env_chk.isChecked()) if self._is_rgb() else None,
                self.filter_params(), self.interp_params(), self.spatial_params())

    def _compute_spectrum_for_current(self):
        key = self._spec_key()
        self.vels = np.arange(self.vmin_spin.value(), self.vmax_spin.value() + 1e-6, self.dv_spin.value(), dtype=np.float64)
        self.t0s = np.arange(0.1, self.tmax - 0.05, 0.008)
        if key in self.spec_cache:
            self.S = self.spec_cache[key]
        else:
            self.status.setText(f"Computing velocity spectrum ({core.SEMBLANCE_METHODS[self.method]}) ...")
            QtWidgets.QApplication.processEvents()
            g, offs = self.gather(self.cdp)
            self.S = core.velocity_spectrum(
                g, offs, self.dt, self.t0s, self.vels, self.method,
                window_s=self.win_spin.value() / 1000.0,
                stretch=self.stretch_slider.value() / 100.0,
                rgb_freqs=self.rgb_freqs(),
                rgb_envelope=self.rgb_env_chk.isChecked(),
            )
            self.spec_cache[key] = self.S
        dv, dt0 = self.vels[1] - self.vels[0], self.t0s[1] - self.t0s[0]
        if self.S.ndim == 3:
            self.img_sem.setLookupTable(None)
            self.img_sem.setImage(np.transpose(self.S, (1, 0, 2)), autoLevels=False)
            fr, fg, fb = self.rgb_freqs()
            extra = f" [R={fr:g}, G={fg:g}, B={fb:g} Hz]"
        else:
            self.img_sem.setLookupTable(self._sem_lut)
            self.img_sem.setImage(self.S.T, autoLevels=False)
            extra = ""
        self._update_rgb_legend()
        self.p_sem.setTitle(f"Semblance: {core.SEMBLANCE_METHODS[self.method]}{extra}  "
                            "(click=add, drag=move, right-click=delete)")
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

    # ---------------------------------------------------------------- band-pass
    def filter_params(self):
        """(f_low, f_high) in Hz if the band-pass is on and valid, else None."""
        if not self.bp_chk.isChecked():
            return None
        lo, hi = self.bp_lo.value(), self.bp_hi.value()
        nyq = 0.5 / self.dt
        if (hi > 0 and lo >= hi) or lo >= nyq:
            return None
        if lo <= 0 and hi >= nyq:
            return None
        return (lo, hi)

    def spatial_params(self):
        """(method, n_cdp, n_off) if a spatial filter is selected and does anything, else None."""
        method = self.sf_box.currentData()
        nc, no = self.sf_ncdp.value(), self.sf_noff.value()
        if method is None or (nc == 1 and no == 1):
            return None
        return (method, nc, no)

    def _bp_gather(self, cdp):
        """(gather, offsets) after the band-pass only (cached)."""
        g, offs = self.gathers[cdp]
        p = self.filter_params()
        if p is None:
            return g, offs
        key = (cdp, p)
        if key not in self._filt_cache:
            self._filt_cache[key] = core.bandpass(g, self.dt, p[0], p[1])
        return self._filt_cache[key], offs

    def interp_params(self):
        """(method, dx, fmax, vmin or None, mu) if offset interpolation is selected, else None."""
        method = self.ip_box.currentData()
        if method is None:
            return None
        return (method, float(self.ip_dx.value()), float(self.ip_fmax.value()),
                float(self.ip_vmin.value()) or None, float(self.ip_mu.value()))

    def _ip_gather(self, cdp):
        """(gather, offsets) after band-pass and offset interpolation (cached). If the chosen method cannot run on this
        geometry the gather is returned unchanged and the reason is kept in self._ip_msgs[cdp]."""
        g, offs = self._bp_gather(cdp)
        ip = self.interp_params()
        if ip is None:
            return g, offs
        key = (cdp, self.filter_params(), ip)
        if key not in self._ip_cache:
            method, dx, fmax, vmin, mu = ip
            self.status.setText(f"Interpolating CDP {cdp} ({core.INTERPOLATORS[method]}) ...")
            QtWidgets.QApplication.processEvents()
            try:
                kw = dict(mu=mu, vmin=vmin) if method == "mwni" else {}
                self._ip_cache[key] = core.interpolate_gather(g, offs, self.dt, method, dx=dx, fmax=fmax, **kw)
                self._ip_msgs.pop(cdp, None)
            except ValueError as e:
                self._ip_cache[key] = (g, offs)
                self._ip_msgs[cdp] = str(e)
        return self._ip_cache[key]

    def gather(self, cdp):
        """(gather, offsets) used for display, spectrum and NMO: input filters applied if enabled (cached).
        Order: band-pass (per trace) -> offset interpolation -> CDP-offset spatial filter -> (AGC, display only)."""
        g, offs = self._ip_gather(cdp)
        sp = self.spatial_params()
        if sp is None:
            return g, offs
        key = (cdp, self.filter_params(), self.interp_params(), sp)
        if key not in self._mix_cache:
            method, nc, no = sp
            block = {c: self._ip_gather(c) for c in core.neighbor_cdps(self.cdps, cdp, nc)}
            self._mix_cache[key] = core.spatial_filter(block, cdp, method, nc, no)
        return self._mix_cache[key], offs

    def _ip_spin_changed(self, *_):
        if self.interp_params() is not None:
            self._filter_timer.start()

    def _filter_spin_changed(self, *_):
        if self.bp_chk.isChecked():
            self._filter_timer.start()

    def _sf_spin_changed(self, *_):
        for s in (self.sf_ncdp, self.sf_noff):             # window sizes must be odd: bump an even entry up by one
            if s.value() % 2 == 0:
                s.blockSignals(True)
                s.setValue(min(s.value() + 1, s.maximum()))
                s.blockSignals(False)
        if self.spatial_params() is not None:
            self._filter_timer.start()

    def _apply_filter_change(self, *_):
        self._filt_cache.clear()
        self._mix_cache.clear()
        self._ip_cache.clear()
        self._ip_msgs.clear()
        if self.cdp is None:
            return
        self._refresh_gather_display()                 # gathers update at once
        self.refresh()                                 # status bar shows the active input filters
        self._schedule_recompute()                     # the spectrum follows after a short pause

    def _input_filter_note(self):
        """Status-bar text listing the active input filters (and why one is not applied)."""
        parts = []
        if self.abs_chk.isChecked() and self.n_negative:
            parts.append("offsets folded to |offset|")
        if self.bp_chk.isChecked():
            p = self.filter_params()
            parts.append(f"band-pass {p[0]:g}-{p[1]:g} Hz" if p else
                         f"band-pass not applied: low cut must be below the high cut and below Nyquist ({0.5 / self.dt:.0f} Hz)")
        ip = self.interp_params()
        if ip:
            gi, oi = self._ip_gather(self.cdp)
            if self._ip_msgs.get(self.cdp):
                parts.append(f"{core.INTERPOLATORS[ip[0]]} NOT applied: {self._ip_msgs[self.cdp]}")
            else:
                n_in = len(self.gathers[self.cdp][1])
                txt = f"{core.INTERPOLATORS[ip[0]]}: {n_in} -> {len(oi)} traces"
                if ip[0] == "mwni":
                    txt += f" on a {ip[1]:g} m grid" + (f", dip limit {ip[3]:g} m/s" if ip[3] else "")
                parts.append(txt + f", f <= {ip[2]:g} Hz")
        sp = self.spatial_params()
        if sp:
            hw = core.window_half_width({self.cdp: self.gather(self.cdp)}, self.cdp, sp[2])
            txt = f"{sp[0]} {sp[1]} CDP x {sp[2]} offsets (+-{hw:.0f} m)"
            used = core.neighbor_cdps(self.cdps, self.cdp, sp[1])
            if len(self.cdps) == 1 and sp[1] > 1:
                txt += ", only one CDP in this file so no CDP averaging"
            elif sp[1] > 1:
                txt += f", CDPs {used[0]}..{used[-1]} ({len(used)} used)"
            parts.append(txt)
        return f"   [input filters: {'; '.join(parts)}]" if parts else ""

    def _filter_desc(self):
        """Short description of the active input filters for export messages, or None."""
        parts = []
        p = self.filter_params()
        if p:
            parts.append(f"band-pass {p[0]:g}-{p[1]:g} Hz")
        sp = self.spatial_params()
        if sp:
            parts.append(f"{sp[0]} {sp[1]}x{sp[2]}")
        return " + ".join(parts) or None

    def _interp_export_blocked(self):
        """Interpolated traces have no source trace headers, so exporting them is not supported."""
        if self.export_filtered_act.isChecked() and self.interp_params() is not None:
            self.status.setText("Export NMO: interpolated gathers cannot be exported (the new traces have no source headers). "
                                "Untick 'Include the input filters in exported gathers' to export the original traces, or turn "
                                "offset interpolation off.")
            return True
        return False

    def _export_gathers(self):
        """Gathers written by the NMO export: unfiltered unless the menu option is ticked."""
        desc = self._filter_desc()
        if self.export_filtered_act.isChecked() and desc is not None:
            return {c: self.gather(c) for c in self.cdps}, desc
        return self.gathers, None

    def _display(self, g):
        """Gather as shown on screen: AGC applied if enabled. Display only."""
        if self.agc_chk.isChecked():
            return core.agc(g, self.dt, self.agc_spin.value() / 1000.0, method=self.agc_type.currentData())
        return g

    def _on_agc_changed(self, *_):
        if self.cdp is None:
            return
        self._refresh_gather_display()

    def _place_gather_images(self, reset_view):
        """(Re)draw both gather panels from the current input-filtered gather (AGC if enabled).

        The display geometry (which image column shows which trace, and the image rectangle) is recomputed every
        time, because offset interpolation changes the number and positions of the traces. Traces are drawn at
        their TRUE offsets with a width reaching half way to their neighbours, so irregular geometry lines up with
        the moveout curves."""
        g, offs = self.gather(self.cdp)
        nt = g.shape[1]
        cols, x_left, step = core.display_columns(offs)
        rect = QtCore.QRectF(x_left, 0, len(cols) * step, nt * self.dt)
        moved = self._rect is None or rect != self._rect
        self._cols, self._rect = cols, rect
        self._disp_raw = self._display(g)
        self.img_raw.setImage(self._disp_raw[cols], autoLevels=False)
        self.img_raw.setRect(rect)
        # setRect scales by the item's current image size, so the item must hold data first
        # (otherwise the very first CDP shown after opening a file renders as a blank panel).
        self.img_nmo.setImage(self._disp_raw[cols], autoLevels=False)
        self.img_nmo.setRect(rect)
        if reset_view or moved:
            self.p_raw.setXRange(rect.left(), rect.right(), padding=0)
            self.p_nmo.setXRange(rect.left(), rect.right(), padding=0)

    def _refresh_gather_display(self):
        """Re-render both gather panels after a change of AGC, filters or interpolation."""
        self._place_gather_images(reset_view=False)
        self._update_levels()
        self.refresh(nmo_only=True)

    def _update_levels(self, *_):
        if self.cdp is None:
            return
        # clip level from a high percentile of the DISPLAYED |amplitude| (after AGC if on);
        # larger Gain slider -> smaller clip -> stronger display
        clip = float(np.percentile(np.abs(self._disp_raw), 99.9)) * (40.0 / self.gain_slider.value())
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

    def copy_nearest(self):
        """Copy the picks of the nearest other CDP that has picks into the current CDP (replacing its picks).

        'Nearest' is by CDP number, in either direction; a tie goes to the lower CDP number."""
        if self.cdp is None:
            return
        cands = [c for c in self.cdps if c != self.cdp and self.picks.get(c)]
        if not cands:
            self.status.setText("No other CDP has picks to copy.")
            return
        src = min(cands, key=lambda c: (abs(c - self.cdp), c))
        replaced = len(self.picks.get(self.cdp, []))
        self.picks[self.cdp] = [list(p) for p in self.picks[src]]
        self._changed()
        d = abs(src - self.cdp)
        self.status.setText(self.status.text() + f"   copied {len(self.picks[self.cdp])} picks from CDP {src} "
                            f"({d} CDP{'s' if d != 1 else ''} away" + (f"; replaced {replaced} existing" if replaced else "") + ")")

    def copy_prev(self):
        """Deprecated name kept for scripts: now identical to copy_nearest."""
        self.copy_nearest()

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
        g, offs = self.gather(self.cdp)
        P = self.picks.get(self.cdp, [])
        t = np.array([p[0] for p in P]); v = np.array([p[1] for p in P])
        gc = core.nmo(g, offs, self.dt, t, v, self.stretch_slider.value() / 100.0)
        self.img_nmo.setImage(self._display(gc)[self._cols], autoLevels=False)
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
        msg += self._input_filter_note()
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
                if self.S.ndim == 3:
                    r, g, b = self.S[i, j]
                    txt += f"   RGB = ({r:.2f}, {g:.2f}, {b:.2f})"
                else:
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

    @staticmethod
    def _filter_note(desc):
        return f"   [{desc} applied]" if desc else "   [unfiltered data]"

    def _export_base(self):
        return os.path.splitext(self.segy_path)[0]

    def export_nmo_current(self):
        """NMO-correct the CDP on screen with its own picks and write it to SEG-Y."""
        if self.cdp is None or not self.picks.get(self.cdp):
            self.status.setText("Export NMO: pick velocities for this CDP first.")
            return
        if self._interp_export_blocked():
            return
        dst = f"{self._export_base()}.nmo_cdp{self.cdp}.sgy"
        try:
            gath, fp = self._export_gathers()
            info = core.export_nmo(self.segy_path, dst, gath, self.dt, self.picks, [self.cdp],
                                   stretch=self.stretch_slider.value() / 100.0, use_field=False,
                                   abs_offsets=self.abs_chk.isChecked())
        except Exception as e:                       # report in the UI instead of crashing
            self.status.setText(f"Export NMO failed: {e}")
            return
        self.status.setText(f"Exported {info['n_traces']} NMO-corrected traces (CDP {self.cdp}) -> {os.path.basename(dst)}"
                            + self._filter_note(fp))

    def export_nmo_all(self):
        """NMO-correct every CDP with the interpolated velocity field; also write a stacked section."""
        if not any(self.picks.values()):
            self.status.setText("Export NMO: no picks yet.")
            return
        if self._interp_export_blocked():
            return
        base = self._export_base()
        dst, stk = f"{base}.nmo.sgy", f"{base}.stack.sgy"
        self.status.setText("Exporting NMO-corrected gathers for all CDPs ...")
        QtWidgets.QApplication.processEvents()
        try:
            gath, fp = self._export_gathers()
            info = core.export_nmo(self.segy_path, dst, gath, self.dt, self.picks, self.cdps,
                                   stretch=self.stretch_slider.value() / 100.0, stack_path=stk, use_field=True,
                                   abs_offsets=self.abs_chk.isChecked())
        except Exception as e:
            self.status.setText(f"Export NMO failed: {e}")
            return
        npk = sum(1 for c in self.cdps if self.picks.get(c))
        self.status.setText(f"Exported {info['n_cdps']} CDPs / {info['n_traces']} traces -> {os.path.basename(dst)} "
                            f"and stack -> {os.path.basename(stk)}   (velocity field from {npk} picked CDP(s))" + self._filter_note(fp))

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
    ap.add_argument("--signed-offsets", action="store_true",
                    help="start with signed offsets (default folds split-spread gathers to |offset|)")
    a = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    w = VelocityPicker(a.segy, a.picks, abs_offsets=not a.signed_offsets)
    w.show()
    if not a.segy:
        w.open_segy_dialog()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
