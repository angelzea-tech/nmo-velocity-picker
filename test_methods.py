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

import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
import nmo_core as core

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

G, dt = core.read_gathers("synthetic_cdp.sgy")
T = np.load("truth.npz")["truth"]; cdps = np.load("truth.npz")["cdps"]
g, offs = G[1012]; Tt = T[12]
nt = g.shape[1]; t = np.arange(nt) * dt
t0s = np.arange(0.2, 3.9, 0.008); vels = np.arange(1400., 4500., 25.)

# --- 1. user functions, as added
nmo_true = core.nmo_correct_gather(g.astype(float), t, offs, 3000.0, 0.45)
i = int(2.2 / dt); win = nmo_true[:, i-4:i+5]
coh = (win.sum(0) ** 2).sum() / (win.shape[0] * (win ** 2).sum())
check(f"nmo_correct_gather flattens the 2.2 s event at its true velocity (coherence {coh:.2f})", coh > 0.6)
S_vt = core.compute_semblance(g.astype(float), t, offs, vels, 13, use_envelope=False, stretch_mute=0.3)
check(f"compute_semblance returns (n_vel, n_samples) = {S_vt.shape}", S_vt.shape == (len(vels), nt))

# --- 2. dispatcher shape / validity / errors
core.velocity_spectrum(g, offs, dt, t0s[:2], vels[:2], "classic")
spec = {}
for m in core.SEMBLANCE_METHODS:
    spec[m] = core.velocity_spectrum(g, offs, dt, t0s, vels, m)
    check(f"{m}: shape {spec[m].shape}, finite, in [0,1]", spec[m].shape == (len(t0s), len(vels))
          and np.isfinite(spec[m]).all() and spec[m].min() >= -1e-9 and spec[m].max() <= 1.0 + 1e-6)
try:
    core.velocity_spectrum(g, offs, dt, t0s, vels, "nope"); check("unknown method raises", False)
except ValueError as e:
    check("unknown method raises ValueError", "nope" in str(e))

# --- 3. all methods agree on where a strong deep event sits
for t0, v in Tt[3:]:
    i = int(round((t0 - t0s[0]) / 0.008)); peaks = {m: vels[np.argmax(spec[m][i])] for m in spec}
    check(f"t0={t0:.2f}s true {v:.0f}: " + ", ".join(f"{m} {p:.0f}" for m, p in peaks.items()),
          all(abs(p - v) <= 50 for p in peaks.values()))

# --- 4. resampling from every-sample to the t0 grid is exact on sample times
tt = np.arange(100, 900, 25) * dt                      # exact sample times
Sd = core.velocity_spectrum(g, offs, dt, tt, vels, "amplitude", window_s=13 * dt, stretch=0.3)
check("dispatcher == direct compute_semblance on sample times (amplitude)",
      np.allclose(Sd, S_vt[:, np.round(tt / dt).astype(int)].T, atol=1e-9))

# --- 5. auto-pick per method with default thresholds
for m in core.SEMBLANCE_METHODS:
    good = core.dix_qc(core.pick_peaks(spec[m], t0s, vels, thresh=core.AUTOPICK_THRESH[m]))
    hit = sum(any(abs(p[0] - t0) < 0.04 and abs(p[1] - v) / v < 0.03 for p in good) for t0, v in Tt)
    check(f"{m}: auto-pick recovers {hit}/7 events within 3 %", hit >= 6)

# --- 6. GUI: method selector
from PySide6 import QtWidgets
import velocity_picker as vp
app = QtWidgets.QApplication([])
w = vp.VelocityPicker("synthetic_cdp.sgy", picks_path="meth.picks.json"); w.show(); w.set_cdp(1012); app.processEvents()
check("combo lists all methods", [w.method_box.itemData(k) for k in range(w.method_box.count())] == list(core.SEMBLANCE_METHODS))
Ss = {}
for k, m in enumerate(core.SEMBLANCE_METHODS):
    w.method_box.setCurrentIndex(k); w._recompute_timer.stop(); w._recompute_spectrum(); app.processEvents()
    Ss[m] = w.S.copy()
    w.auto_pick(); P = w.picks[1012]
    hit = sum(any(abs(p[0] - t0) < 0.04 and abs(p[1] - v) / v < 0.03 for p in P) for t0, v in Tt)
    check(f"GUI [{m}] title updated, {len(P)} picks, {hit}/7 correct", core.SEMBLANCE_METHODS[m] in w.p_sem.titleLabel.text and hit >= 6)
check("spectra differ between methods (GUI really recomputes)", not np.allclose(Ss["classic"], Ss["amplitude"]) and not np.allclose(Ss["amplitude"], Ss["envelope"]))
check("cache holds one entry per method", len({k for k in w.spec_cache if k[0] == 1012 and k[1:5] == (1400, 4500, 25, 48)}) == 3)
w.dirty = False; w.close()

# --- 7. timing on the large 141-trace real gather
if os.path.exists("cmpb.sgy"):
    Gc, dtc = core.read_gathers("cmpb.sgy"); gc, oc = Gc[1]
    t0c = np.arange(0.1, 3.95, 0.008); vc = np.arange(1400., 4500., 25.)
    for m in core.SEMBLANCE_METHODS:
        tm = time.time(); Sc = core.velocity_spectrum(gc, oc, dtc, t0c, vc, m); el = time.time() - tm
        print(f"      cmpb (141 traces, {len(vc)} velocities) [{m}]: {el:.1f} s, max {Sc.max():.2f}")
        ok &= el < 120
else:
    print("      (cmpb.sgy not present: large-gather timing skipped)")
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.exit(0 if ok else 1)
