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

import os, sys, glob
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np, segyio
from PySide6 import QtWidgets
import nmo_core as core
import velocity_picker as vp

for f in glob.glob("exp.*") + glob.glob("exp_*"): os.remove(f)
import shutil; shutil.copy("synthetic_cdp.sgy", "exp.sgy")          # work on a copy so outputs land beside it
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

app = QtWidgets.QApplication([])
w = vp.VelocityPicker("exp.sgy", picks_path="exp.picks.json"); w.show(); app.processEvents()
T = np.load("truth.npz")["truth"]; cdps = list(np.load("truth.npz")["cdps"])

# 0. nothing picked yet -> friendly message, no files
w.export_nmo_current(); check("no picks: current-CDP export refuses with a message", "pick velocities" in w.status.text())
w.export_nmo_all();     check("no picks: all-CDP export refuses with a message", "no picks" in w.status.text())
check("no files written when refusing", not glob.glob("exp.nmo*") and not os.path.exists("exp.stack.sgy"))
try: core.export_nmo("exp.sgy", "x.sgy", w.gathers, w.dt, {}, [1000], use_field=False); check("core raises without picks", False)
except ValueError: check("core raises ValueError without picks", True)

# 1. pick three CDPs (auto), export this CDP
for c in (1000, 1012, 1024):
    w.set_cdp(c); w.auto_pick()
w.set_cdp(1012); w.export_nmo_current()
f1 = "exp.nmo_cdp1012.sgy"
check(f"current-CDP export wrote {f1}", os.path.exists(f1) and "Exported 31" in w.status.text())
Gx, dtx = core.read_gathers(f1); gx, ox = Gx[1012]
g, offs = w.gathers[1012]; P = w.picks[1012]
ref = core.nmo(g, offs, w.dt, np.arange(g.shape[1]) * w.dt,
               np.interp(np.arange(g.shape[1]) * w.dt, [p[0] for p in P], [p[1] for p in P]), 0.3)
check(f"data identical to independent core.nmo (max diff {np.abs(gx - ref).max():.2e})", np.abs(gx - ref).max() < 1e-6)
check("offsets and sample interval preserved", np.array_equal(ox, offs) and abs(dtx - w.dt) < 1e-12)
with segyio.open(f1, ignore_geometry=True) as f, segyio.open("exp.sgy", ignore_geometry=True) as s:
    sel = np.where(s.attributes(segyio.TraceField.CDP)[:] == 1012)[0]
    same = all(f.header[k][segyio.TraceField.offset] == s.header[int(i)][segyio.TraceField.offset] and
               f.header[k][segyio.TraceField.CDP] == 1012 for k, i in enumerate(sel))
    check("trace headers (CDP, offset) copied from the source", same and f.tracecount == 31)
    check("text header carried over", f.text[0] == s.text[0])

# 2. export all CDPs with the interpolated field + stack
w.export_nmo_all()
check("all-CDP export message", "25 CDPs / 775 traces" in w.status.text() and "3 picked" in w.status.text())
with segyio.open("exp.nmo.sgy", ignore_geometry=True) as f, segyio.open("exp.sgy", ignore_geometry=True) as s:
    check("all traces written, same CDP/offset order as source",
          f.tracecount == s.tracecount and np.array_equal(f.attributes(segyio.TraceField.CDP)[:], s.attributes(segyio.TraceField.CDP)[:])
          and np.array_equal(f.attributes(segyio.TraceField.offset)[:], s.attributes(segyio.TraceField.offset)[:]))
Ga, _ = core.read_gathers("exp.nmo.sgy")
check("picked CDP in the all-CDP file equals its own-pick export (field reproduces picks)",
      np.abs(Ga[1012][0] - gx).max() < 1e-5)

# 3. CDPs that were NEVER picked: are they flat?
def coherence(a, Tt):
    num = tot = 0
    for t0, _ in Tt[1:]:
        i = int(t0 / w.dt); sl = a[:, i-6:i+7]; num += (sl.sum(0) ** 2).sum(); tot += (sl ** 2).sum() * a.shape[0]
    return num / tot
for c in (1006, 1018):
    ci = cdps.index(c); raw = w.gathers[c][0]; cor = Ga[c][0]
    ceil = coherence(core.nmo(raw, w.gathers[c][1], w.dt, T[ci][:, 0], T[ci][:, 1], 0.3), T[ci])
    cr, cc = coherence(raw, T[ci]), coherence(cor, T[ci])
    check(f"unpicked CDP {c}: coherence raw {cr:.2f} -> exported {cc:.2f} (true-velocity ceiling {ceil:.2f})", cc > 4 * cr and cc > 0.8 * ceil)

# 4. stack file
with segyio.open("exp.stack.sgy", ignore_geometry=True) as f:
    sc = f.attributes(segyio.TraceField.CDP)[:]; st = f.trace.raw[:]
check(f"stack: 25 traces, CDP {sc[0]}..{sc[-1]}", len(sc) == 25 and sc[0] == 1000 and sc[-1] == 1024)
ci = cdps.index(1012); i = int(2.2 / w.dt)
Q = slice(600, 680)                                   # 2.40-2.72 s: no events (reflectors at 2.2 and 2.8 s)
ev = np.abs(st[ci][i-4:i+5]).max(); noise = np.std(st[ci][Q])
check(f"stack shows the 2.2 s event well above the noise (peak {ev:.2f} vs noise rms {noise:.3f})", ev > 8 * noise)
raw_ev = np.abs(w.gathers[1012][0][10][i-4:i+5]).max(); raw_noise = np.std(w.gathers[1012][0][10][Q])
check(f"stack S/N improves on a single raw trace ({ev/noise:.0f}x vs {raw_ev/raw_noise:.0f}x)", ev / noise > 2 * raw_ev / raw_noise)

# 5. real gather
w.dirty = False; w.close()
if os.path.exists("cmpb.sgy"):
    for f in glob.glob("expc.*"): os.remove(f)
    shutil.copy("cmpb.sgy", "expc.sgy")
    w2 = vp.VelocityPicker("expc.sgy", picks_path="expc.picks.json"); w2.show(); app.processEvents()
    w2.auto_pick(); w2.export_nmo_current()
    Gc, _ = core.read_gathers("expc.nmo_cdp1.sgy")
    gc0 = w2.gathers[1][0]
    def se(a): return (a.sum(0) ** 2).sum() / (a.shape[0] * (a ** 2).sum())
    check(f"cmpb export: 141 traces, stack coherence {se(gc0):.3f} -> {se(Gc[1][0]):.3f}", Gc[1][0].shape == (141, 1001) and se(Gc[1][0]) > 3 * se(gc0))
    w2.dirty = False; w2.close()
else:
    print("      (cmpb.sgy not present: real-gather export check skipped)")
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)   # skip Qt/pyqtgraph interpreter-shutdown teardown
