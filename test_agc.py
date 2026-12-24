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

import os, sys, subprocess, glob
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
import nmo_core as core

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

# ---------------------------------------------------------------- core function
dt, nt, nx = 0.002, 2601, 12
t = np.arange(nt) * dt
rng = np.random.default_rng(1)
decay = 25 * np.exp(-t / 0.7) + 0.3                         # ~80x amplitude loss with time, like the real gather
g = (rng.standard_normal((nx, nt)) * decay).astype(np.float32)
g[:, :10] = 0; g[:, -50:] = 0                              # dead zones at top and bottom
g[5] = 0                                                   # a completely dead trace
g_copy = g.copy()
a = core.agc(g, dt, 0.5)

def bin_rms(x): return np.array([np.sqrt(np.mean(x[:, int(p/dt):int((p+0.5)/dt)] ** 2)) for p in np.arange(0.2, 4.7, 0.5)])
before, after = bin_rms(g), bin_rms(a)
check(f"raw amplitude falls {before.max()/before.min():.0f}x across the record", before.max() / before.min() > 30)
check(f"after AGC the rms is level within {after.max()/after.min():.2f}x", after.max() / after.min() < 1.5)
check("input array not modified", np.array_equal(g, g_copy))
check("shape and float32 dtype preserved", a.shape == g.shape and a.dtype == np.float32)
nz = g != 0
check("polarity preserved (positive scaling only)", np.all(np.sign(a[nz]) == np.sign(g[nz])))
check("finite everywhere; dead zones and dead trace stay exactly zero",
      np.isfinite(a).all() and (a[:, :10] == 0).all() and (a[:, -50:] == 0).all() and (a[5] == 0).all())
check("scale invariant: agc(10*g) == agc(g)", np.allclose(core.agc(10 * g, dt, 0.5), a, rtol=1e-4, atol=1e-6))
with np.errstate(all="raise"):                              # any NaN/overflow/invalid would raise here
    try:
        outs = [core.agc(g, dt, w_) for w_ in (0.001, 0.02, 0.5, 60.0)]
        check("no floating-point errors for window 1 ms ... 60 s", all(np.isfinite(o).all() for o in outs))
    except FloatingPointError as e:
        check(f"no floating-point errors ({e})", False)
def two_zone(strong, weak):
    x = np.zeros((2, 3000), np.float32)
    x[:, 100:200] = strong * rng.standard_normal((2, 100)); x[:, 400:2900] = weak * rng.standard_normal((2, 2500))
    with np.errstate(all="raise"):
        return core.agc(x, 0.002, 0.2)[:, 1000:2800]
w1 = two_zone(300, 0.1)                                     # 70 dB range: inside the gain cap, must be fully equalised
check(f"70 dB range (300 then 0.1): weak zone rescaled to rms {np.sqrt((w1**2).mean()):.2f}", 0.5 < np.sqrt((w1 ** 2).mean()) < 2.0)
w2 = two_zone(1e4, 1e-3)                                    # 140 dB range: beyond the 60 dB gain cap
check(f"140 dB range: gain is capped (weak zone rms {np.sqrt((w2**2).mean()):.4f} < 0.01), nothing blows up", np.isfinite(w2).all() and np.sqrt((w2 ** 2).mean()) < 0.01)
a_long, a_short = core.agc(g, dt, 2.0), core.agc(g, dt, 0.1)
check("shorter window equalises harder than a longer one", bin_rms(a_short).max() / bin_rms(a_short).min() <= bin_rms(a_long).max() / bin_rms(a_long).min())
c, tt = rng.standard_normal((3, 500)).astype(np.float32), None
check("works on 1-D and int input", core.agc(c[0], 0.004, 0.2).shape == (500,) and core.agc(np.arange(20).reshape(2, 10), 0.004, 0.02).dtype == np.float32)

# ---------------------------------------------------------------- GUI
from PySide6 import QtWidgets
import velocity_picker as vp
G, dts = core.read_gathers("synthetic_cdp.sgy")
arr = np.stack([G[c][0].T * (25 * np.exp(-t[:1000] / 0.4) + 0.05)[:, None] for c in (1000, 1001, 1002)], axis=2)   # (nt, nx, 3) decaying
np.save("agc_decayed.npy", arr.astype(np.float32))
subprocess.run([sys.executable, "npy_to_segy.py", "agc_decayed.npy", "agc_decayed.sgy", "--dt-ms", "4", "--dx", "100", "--x0", "100", "--cdp-first", "1000"], check=True, capture_output=True)

app = QtWidgets.QApplication([])
w = vp.VelocityPicker("agc_decayed.sgy", picks_path="agc_decayed.picks.json"); w.show(); w.set_cdp(1000); app.processEvents()
gr, offs = w.gathers[1000]
shown = lambda: np.asarray(w.img_raw.image)                  # (nx, nt) as drawn
def rms_ratio(x): 
    r = np.array([np.sqrt(np.mean(x[:, int(p/dts):int((p+0.5)/dts)] ** 2)) for p in np.arange(0.2, 3.4, 0.5)]); return r.max() / r.min()
check("AGC is on by default", w.agc_chk.isChecked() and w.agc_spin.value() == 500)
check(f"displayed raw panel equals core.agc of the data", np.allclose(shown(), core.agc(gr, dts, 0.5)))
check(f"displayed rms level within {rms_ratio(shown()):.2f}x (raw data: {rms_ratio(gr):.0f}x)", rms_ratio(shown()) < 2 and rms_ratio(gr) > 10)
lv_on = tuple(w.img_raw.getLevels())

S_before = w.S.copy(); w.auto_pick(); picks_before = [list(p) for p in w.picks[1000]]
w.agc_chk.setChecked(False); app.processEvents()
check("AGC off: panel shows the unscaled data exactly", np.array_equal(shown(), gr))
check("levels follow the displayed data", tuple(w.img_raw.getLevels()) != lv_on)
check("spectrum identical with AGC on/off (display only)", np.array_equal(S_before, w.S))
check("picks identical with AGC on/off", picks_before == [list(p) for p in w.picks[1000]])
P = w.picks[1000]; tp = np.array([p[0] for p in P]); vp_ = np.array([p[1] for p in P])
gc = core.nmo(gr, offs, w.dt, tp, vp_, 0.3)
check("AGC off: NMO panel shows plain NMO output", np.allclose(np.asarray(w.img_nmo.image), gc))
w.agc_chk.setChecked(True); app.processEvents()
check("AGC on: NMO panel shows AGC applied AFTER NMO", np.allclose(np.asarray(w.img_nmo.image), core.agc(gc, w.dt, 0.5)))
w.agc_spin.setValue(200); app.processEvents()
check("window spinbox changes the display (200 ms)", np.allclose(shown(), core.agc(gr, dts, 0.2)) and not np.allclose(shown(), core.agc(gr, dts, 0.5)))
w.set_cdp(1001); app.processEvents()
check("AGC setting persists when changing CDP", np.allclose(np.asarray(w.img_raw.image), core.agc(w.gathers[1001][0], dts, 0.2)))

# exports never contain AGC
w.set_cdp(1000)
for state in (True, False):
    w.agc_chk.setChecked(state); w.export_nmo_current()
    Gx, _ = core.read_gathers("agc_decayed.nmo_cdp1000.sgy"); (gx, _o) = Gx[1000]
    ref = core.nmo(gr, offs, w.dt, np.arange(gr.shape[1]) * w.dt, np.interp(np.arange(gr.shape[1]) * w.dt, tp, vp_), 0.3)
    check(f"export with AGC {'on ' if state else 'off'} equals plain NMO output (no AGC baked in)", np.abs(gx - ref).max() < 1e-4 * max(1.0, np.abs(ref).max()))
w.dirty = False
for f in glob.glob("agc_decayed*"): os.remove(f)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
