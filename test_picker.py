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

for f in ("test.picks.json", "test.picks.txt", "test.picks.velfield.txt"):
    if os.path.exists(f): os.remove(f)
app = QtWidgets.QApplication([])
w = vp.VelocityPicker("synthetic_cdp.sgy", picks_path="test.picks.json")
w.show()
w.set_cdp(1012)
app.processEvents()
truth = np.load("truth.npz")
T = truth["truth"][12]                      # CDP 1012 true (t0, v) per event


def to_widget_pos(t, v):
    """data coords on the semblance panel -> pixel position in the GraphicsLayoutWidget viewport"""
    scene = w.sem_vb.mapViewToScene(QtCore.QPointF(v, t))
    return w.glw.mapFromScene(scene)


def click(t, v, button=QtCore.Qt.MouseButton.LeftButton):
    QtTest.QTest.mouseClick(w.glw.viewport(), button, QtCore.Qt.KeyboardModifier.NoModifier, to_widget_pos(t, v))
    app.processEvents()


L, NB, NM = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier
def _send(kind, p, btn, btns):
    QtWidgets.QApplication.sendEvent(w.glw.viewport(), QtGui.QMouseEvent(kind, QtCore.QPointF(p), QtCore.QPointF(p), btn, btns, NM))
    app.processEvents()

def drag(t0, v0, t1, v1, steps=8):
    """Realistic drag: press, several moves with the button held, release."""
    _send(QtCore.QEvent.Type.MouseButtonPress, to_widget_pos(t0, v0), L, L)
    for f in np.linspace(0, 1, steps + 1)[1:]:
        QtTest.QTest.qWait(15)
        _send(QtCore.QEvent.Type.MouseMove, to_widget_pos(t0 + f * (t1 - t0), v0 + f * (v1 - v0)), NB, L)
    _send(QtCore.QEvent.Type.MouseButtonRelease, to_widget_pos(t1, v1), L, NB)


ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name)

# 1. click to add picks near each true event (deliberately offset a little)
rng = np.random.default_rng(0)
for t0, v in T:
    click(t0 + rng.normal(0, 0.004), v * (1 + rng.normal(0, 0.03)))
P = w.picks[1012]
check(f"7 clicks -> 7 picks (got {len(P)})", len(P) == 7)

# 2. drag the 3rd pick onto the true velocity
t_i, v_i = P[2]
before = abs(v_i - T[2][1])
drag(t_i, v_i, T[2][0], T[2][1])
after = abs(w.picks[1012][2][1] - T[2][1])
check(f"drag moves pick onto truth (error {before:.0f} -> {after:.1f} m/s)", after < 5)

# 3. right-click deletes the nearest pick
n0 = len(w.picks[1012])
t_d, v_d = w.picks[1012][-1]
click(t_d, v_d, QtCore.Qt.MouseButton.RightButton)
check(f"right-click deletes (picks {n0} -> {len(w.picks[1012])})", len(w.picks[1012]) == n0 - 1)
click(T[-1][0], T[-1][1])                                    # put it back
check("re-add last pick", len(w.picks[1012]) == 7)

# 4. clicks on the multiple (1.6 s / 1800 m/s) should flag a non-physical interval velocity
click(1.60, 1800)
msg = w.status.text()
check("multiple pick triggers Dix warning", "non-physical" in msg)
click(1.60, 1800, QtCore.Qt.MouseButton.RightButton)          # remove it again
check("warning cleared after delete", "non-physical" not in w.status.text())

# 5. drag every (noisy) pick onto the true velocity, then measure flatness
for k in range(len(w.picks[1012])):
    tk, vk = w.picks[1012][k]
    drag(tk, vk, T[k][0], T[k][1])
errs = [abs(p[1] - T[k][1]) for k, p in enumerate(w.picks[1012])]
check(f"all 7 picks dragged onto truth (max error {max(errs):.1f} m/s; sub-5px moves are ignored by design)", max(errs) < 10)

import nmo_core as core
g, offs = w.gathers[1012]
P = w.picks[1012]
t = np.array([p[0] for p in P]); v = np.array([p[1] for p in P])
gc = core.nmo(g, offs, w.dt, t, v, 0.3)
gc_flat = core.nmo(g, offs, w.dt, T[:, 0], T[:, 1], 0.3)
def coherence(a):   # stack energy / sum of trace energy over event windows
    num = tot = 0
    for t0, _ in T[1:]:
        i = int(t0 / w.dt); sl = a[:, i-6:i+7]
        num += (sl.sum(0) ** 2).sum(); tot += (sl ** 2).sum() * a.shape[0]
    return num / tot
c_p, c_t, c_raw = coherence(gc), coherence(gc_flat), coherence(g)
check(f"NMO with manual picks flattens events (coherence raw {c_raw:.2f} -> picked {c_p:.2f}, true-velocity ceiling {c_t:.2f})", c_p > 0.8 * c_t and c_p > 3 * c_raw)

# 6. auto-pick, copy-prev, next CDP, save/load, export
w.auto_pick()
check(f"auto-pick gives >=6 picks (got {len(w.picks[1012])})", len(w.picks[1012]) >= 6)
w.step_cdp(+1)
check("next CDP is 1013", w.cdp == 1013)
w.copy_prev()
check("copy previous picks", len(w.picks[1013]) == len(w.picks[1012]))
w.set_cdp(1000); w.auto_pick(); w.set_cdp(1024); w.auto_pick()
w.save_picks()
d = json.load(open("test.picks.json"))
check(f"save writes JSON ({len(d['picks'])} CDPs)", len(d["picks"]) == 4)
w.picks = {}; w.load_picks("test.picks.json")
check("load restores picks", len(w.picks) == 4)
w.export_field()
rows = [l for l in open("test.picks.velfield.txt") if not l.startswith("#")]
check(f"velocity field exported for all CDPs ({len(rows)})", len(rows) == 25)

# 7. stretch mute slider recomputes without error
w.stretch_slider.setValue(60); app.processEvents(); w._recompute_spectrum(); w.stretch_slider.setValue(30); w._recompute_spectrum()
check("stretch change OK", True)

# screenshot: clean picks on the middle CDP using true-ish auto picks
w.set_cdp(1012); w.auto_pick(); app.processEvents()
w.grab().save("picker_screenshot.png")
print("\nALL PASSED" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
