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

import os, sys, json
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from PySide6 import QtWidgets, QtCore, QtGui, QtTest
import velocity_picker as vp

if not os.path.exists("cmpb.sgy"):
    print("SKIP: cmpb.sgy not present (private test data)")
    sys.exit(0)

app = QtWidgets.QApplication([])
w = vp.VelocityPicker("cmpb.sgy"); w.show(); app.processEvents()
L, NB, NM = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier
R = QtCore.Qt.MouseButton.RightButton
def pos(t, v): return w.glw.mapFromScene(w.sem_vb.mapViewToScene(QtCore.QPointF(v, t)))
def send(kind, p, btn, btns):
    QtWidgets.QApplication.sendEvent(w.glw.viewport(), QtGui.QMouseEvent(kind, QtCore.QPointF(p), QtCore.QPointF(p), btn, btns, NM)); app.processEvents()
def click(t, v, b=L): QtTest.QTest.mouseClick(w.glw.viewport(), b, NM, pos(t, v)); app.processEvents()
def drag(t0, v0, t1, v1, n=8):
    send(QtCore.QEvent.Type.MouseButtonPress, pos(t0, v0), L, L)
    for f in np.linspace(0, 1, n + 1)[1:]:
        QtTest.QTest.qWait(15); send(QtCore.QEvent.Type.MouseMove, pos(t0 + f*(t1-t0), v0 + f*(v1-v0)), NB, L)
    send(QtCore.QEvent.Type.MouseButtonRelease, pos(t1, v1), L, NB)
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

check(f"loaded 1 CDP, {w.gathers[1][0].shape[0]} traces x {w.gathers[1][0].shape[1]} samples, dt={w.dt*1000:.0f} ms",
      w.cdps == [1] and w.gathers[1][0].shape == (141, 1001) and abs(w.dt - 0.004) < 1e-9)
check(f"semblance peak is strong ({w.S.max():.2f})", w.S.max() > 0.9)

# manual picking on 4 visibly strong events using the semblance maxima
manual = [(0.41, 2025), (1.30, 2125), (2.86, 2375), (3.33, 2375)]
for t, v in manual: click(t + 0.01, v + 60)                    # slightly off on purpose
P = w.picks[1]; check(f"4 clicks -> 4 picks ({len(P)})", len(P) == 4)
# snap each to local maximum of semblance by dragging (like a user would)
for k, (t, v) in enumerate(manual):
    tk, vk = w.picks[1][k]; drag(tk, vk, t, v)
err = [abs(p[1] - manual[k][1]) for k, p in enumerate(w.picks[1])]
check(f"drags land on semblance peaks (max err {max(err):.0f} m/s)", max(err) < 25)
click(*w.picks[1][3], b=R); check("right-click deletes", len(w.picks[1]) == 3)

# auto-pick, flatness before/after, save/export
w.auto_pick(); n = len(w.picks[1]); check(f"auto-pick: {n} picks", n >= 12)
import nmo_core as core
g, offs = w.gathers[1]
t = np.array([p[0] for p in w.picks[1]]); v = np.array([p[1] for p in w.picks[1]])
gc = core.nmo(g, offs, w.dt, t, v, 0.3)
def stack_energy(a): return (a.sum(0)**2).sum() / (a.shape[0] * (a**2).sum())
check(f"NMO stack coherence raw {stack_energy(g):.3f} -> corrected {stack_energy(gc):.3f}", stack_energy(gc) > 3 * stack_energy(g))
w.save_picks(); d = json.load(open("cmpb.picks.json")); check("picks saved", len(d["picks"]["1"]) == n)
w.export_field(); rows = [l for l in open("cmpb.picks.velfield.txt") if not l.startswith("#")]; check("velocity field exported", len(rows) == 1)
w.stretch_slider.setValue(50); w._recompute_spectrum(); check("stretch/spectrum recompute OK", True)
w.stretch_slider.setValue(30); w._recompute_spectrum()
w.grab().save("cmpb_picker.png")
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.exit(0 if ok else 1)
