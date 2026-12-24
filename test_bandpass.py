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

import os, sys, glob, subprocess
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
import nmo_core as core

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

dt = 0.002; nyq = 0.5 / dt
t = np.arange(4000) * dt
def gain_db(f, lo, hi, order=4):                           # steady-state gain of a tone, edges excluded
    x = np.sin(2 * np.pi * f * t); y = core.bandpass(x, dt, lo, hi, order=order)
    return 20 * np.log10(np.sqrt((y[600:-600] ** 2).mean() / (x[600:-600] ** 2).mean()) + 1e-30)

# ------------------------------------------------------------ frequency response
check(f"pass band: 30 Hz gain {gain_db(30, 10, 60):+.3f} dB (10-60 Hz)", abs(gain_db(30, 10, 60)) < 0.1)
check(f"corners at -6 dB (zero-phase): 10 Hz {gain_db(10, 10, 60):.2f} dB, 60 Hz {gain_db(60, 10, 60):.2f} dB",
      abs(gain_db(10, 10, 60) + 6.02) < 0.3 and abs(gain_db(60, 10, 60) + 6.02) < 0.3)
check(f"rejection: 3 Hz {gain_db(3, 10, 60):.0f} dB, 120 Hz {gain_db(120, 10, 60):.0f} dB", gain_db(3, 10, 60) < -50 and gain_db(120, 10, 60) < -60)
check("higher order is steeper", gain_db(5, 10, 60, order=6) < gain_db(5, 10, 60, order=2) - 20)
check(f"high-pass only (f_high=None): 3 Hz {gain_db(3, 10, None):.0f} dB, 100 Hz {gain_db(100, 10, None):+.2f} dB",
      gain_db(3, 10, None) < -50 and abs(gain_db(100, 10, None)) < 0.1)
check(f"low-pass only (f_low=0): 30 Hz {gain_db(30, 0, 60):+.2f} dB, 150 Hz {gain_db(150, 0, 60):.0f} dB",
      abs(gain_db(30, 0, 60)) < 0.1 and gain_db(150, 0, 60) < -60)
check("high cut at/above Nyquist behaves as high-pass", abs(gain_db(100, 10, nyq) - gain_db(100, 10, None)) < 1e-6)
x0 = np.random.default_rng(3).standard_normal((3, 500)).astype(np.float32)
check("both corners open returns an identical copy", np.array_equal(core.bandpass(x0, dt, 0, None), x0) and core.bandpass(x0, dt, 0, None) is not x0)

# ------------------------------------------------------------ zero phase
tt = np.arange(-200, 201) * dt
a = (np.pi * 30 * tt) ** 2; ricker = ((1 - 2 * a) * np.exp(-a)).astype(np.float32)
tr = np.zeros(1500, np.float32); tr[700:701 + 400] = ricker; c0 = 700 + 200
yb = core.bandpass(tr, dt, 8, 80)
xc = np.correlate(yb, tr, mode="full"); lag = int(np.argmax(xc)) - (len(tr) - 1)
check(f"zero phase: wavelet peak stays at sample {int(np.argmax(np.abs(yb)))} (was {c0}); cross-correlation lag {lag}", lag == 0 and abs(int(np.argmax(yb)) - c0) <= 0)

# ------------------------------------------------------------ errors, dtypes, shapes
for args, label in (((60, 10), "low >= high"), ((nyq + 5, None), "low above Nyquist"), ((None, -5), "negative high cut")):
    try: core.bandpass(x0, dt, *args); check(f"raises on {label}", False)
    except ValueError: check(f"raises ValueError on {label}", True)
x_copy = x0.copy(); y = core.bandpass(x0, dt, 10, 60)
check("input not modified, float32 in -> float32 out, shape kept", np.array_equal(x0, x_copy) and y.dtype == np.float32 and y.shape == x0.shape)
check("int input works and gives float32", core.bandpass(np.arange(600).reshape(2, 300) % 7, dt, 10, 60).dtype == np.float32)
check("1-D and 3-D input work", core.bandpass(x0[0], dt, 10, 60).shape == (500,) and core.bandpass(np.stack([x0, x0]), dt, 10, 60).shape == (2, 3, 500))
r = np.random.default_rng(4); u, v = r.standard_normal((2, 800)), r.standard_normal((2, 800))
check("linear (keep_zeros off)", np.allclose(core.bandpass(u + 2 * v, dt, 10, 60, keep_zeros=False),
                                              core.bandpass(u, dt, 10, 60, keep_zeros=False) + 2 * core.bandpass(v, dt, 10, 60, keep_zeros=False)))

# ------------------------------------------------------------ mutes / dead zones
m = np.zeros((2, 1500), np.float32); m[:, 300:800] = 5 * r.standard_normal((2, 500)); m[:, 400] = 0.0     # isolated exact zero inside data
yk, yn = core.bandpass(m, dt, 8, 60), core.bandpass(m, dt, 8, 60, keep_zeros=False)
check("mute zone stays EXACTLY zero (no ringing into it)", (yk[:, :300] == 0).all() and (yk[:, 800:] == 0).all())
check(f"...whereas without the guard the ringing leaks in (max {np.abs(yn[:, 200:300]).max():.3f})", np.abs(yn[:, 200:300]).max() > 1e-3)
check("an isolated zero sample inside real data is NOT forced to zero", (yk[:, 400] != 0).all())
d = core.agc(yk, dt, 0.5)
check("band-pass then AGC: muted zones stay zero, nothing blows up", np.isfinite(d).all() and (d[:, :300] == 0).all() and (d[:, 800:] == 0).all())

# ------------------------------------------------------------ does it help? synthetic gather + ground roll
import make_gathers as mg
G, dts = core.read_gathers("synthetic_cdp.sgy"); T = np.load("truth.npz")["truth"]; cdps = list(np.load("truth.npz")["cdps"])
c = 1012; g, offs = G[c]; Tt = T[cdps.index(c)]; nt = g.shape[1]; tg = np.arange(nt) * dts
def ricker_t(tau, f): a = (np.pi * f * tau) ** 2; return (1 - 2 * a) * np.exp(-a)
gr = np.zeros_like(g, dtype=np.float64)
for i, x in enumerate(offs):                                # linear, slow (700 m/s), low-frequency (6 Hz), strong: ground roll
    gr[i] = 6.0 * ricker_t(tg - (0.15 + abs(x) / 700.0), 6.0)
dirty = (g + gr).astype(np.float32)
clean_events = (lambda mgn: (setattr(mg, "NOISE", 0.0), mg.make_gather(cdps.index(c))[0])[1])(mg)          # noise-free primaries
filt_gr = core.bandpass(gr.astype(np.float32), dts, 12, 70)
# predicted energy transfer from the filter's own response: zero-phase run => amplitude response |H|^2, energy |H|^4
from scipy.signal import butter, sosfreqz
x1 = gr[0]; X = np.fft.rfft(x1); fr = np.fft.rfftfreq(len(x1), dts)
_, H = sosfreqz(butter(4, [12, 70], btype="bandpass", fs=1 / dts, output="sos"), worN=fr, fs=1 / dts)
pred = np.sum(np.abs(X) ** 2 * np.abs(H) ** 4) / np.sum(np.abs(X) ** 2)
meas = np.sum(filt_gr[0].astype(float) ** 2) / np.sum(x1 ** 2)
check(f"ground roll energy reduction matches the filter response (predicted {10*np.log10(pred):.1f} dB, measured {10*np.log10(meas):.1f} dB)",
      abs(10 * np.log10(meas) - 10 * np.log10(pred)) < 0.5)
check(f"ground roll amplitude cut {20*np.log10(np.abs(gr).max()/np.abs(filt_gr).max()):.0f} dB (a 6 Hz Ricker overlaps the 12 Hz corner, so it is not removed entirely)",
      np.abs(filt_gr).max() < 0.1 * np.abs(gr).max())
fe = core.bandpass(clean_events, dts, 8, 80)
cc = np.corrcoef(fe.ravel(), clean_events.ravel())[0, 1]
check(f"30 Hz primaries preserved by 8-80 Hz (correlation {cc:.3f}, no time shift)", cc > 0.97)

t0s = np.arange(0.2, 3.9, 0.008); vels = np.arange(1400., 4500., 25.)
core.velocity_spectrum(g, offs, dts, t0s[:2], vels[:2], "classic")
def detected(gather):
    S = core.velocity_spectrum(gather, offs, dts, t0s, vels, "classic")
    good = core.dix_qc(core.pick_peaks(S, t0s, vels, thresh=core.AUTOPICK_THRESH["classic"]))
    hit = sum(any(abs(p[0] - t0) < 0.04 and abs(p[1] - v) / v < 0.03 for p in good) for t0, v in Tt)
    return hit, len(good) - hit
(h_raw, s_raw), (h_flt, s_flt) = detected(dirty), detected(core.bandpass(dirty, dts, 12, 70))
print(f"      auto-pick on gather + ground roll: unfiltered {h_raw}/7 events ({s_raw} spurious) -> band-passed {h_flt}/7 ({s_flt} spurious)")
check("band-pass does not hurt auto-pick on contaminated data and recovers >= 6/7 events", h_flt >= 6 and h_flt >= h_raw and s_flt <= s_raw + 1)

# ------------------------------------------------------------ GUI
from PySide6 import QtWidgets
import velocity_picker as vp
for f in glob.glob("bpm_*"): os.remove(f)
# a gather file with a first-break-style dome mute (zeros) like real data
arr = np.stack([G[cc_][0].T.copy() for cc_ in (1000, 1001)], axis=2)                    # (nt, nx, 2)
tt_ = np.arange(arr.shape[0])[:, None] * dts; xx = offs[None, :]
arr[tt_ < 0.1 + xx / 3500.0, :] = 0.0
np.save("bpm_muted.npy", arr.astype(np.float32))
subprocess.run([sys.executable, "npy_to_segy.py", "bpm_muted.npy", "bpm_muted.sgy", "--dt-ms", "4", "--dx", "100", "--x0", "100", "--cdp-first", "1000"], check=True, capture_output=True)

app = QtWidgets.QApplication([])
w = vp.VelocityPicker("bpm_muted.sgy", picks_path="bpm_muted.picks.json"); w.show(); w.set_cdp(1000); app.processEvents()
shown = lambda: np.asarray(w.img_raw.image)
raw, o = w.gathers[1000]
check("default: band-pass off, gather() returns the raw data untouched", (not w.bp_chk.isChecked()) and w.gather(1000)[0] is raw)
check(f"Nyquist limits set from the file's sample interval ({w.bp_hi.maximum():.0f} Hz)", abs(w.bp_hi.maximum() - 0.5 / w.dt) < 1e-9)
S_off = w.S.copy(); n_cache_off = len(w.spec_cache)
w.agc_chk.setChecked(False)
w.bp_lo.setValue(10.0); w.bp_hi.setValue(60.0); w.bp_chk.setChecked(True); app.processEvents()
ref = core.bandpass(raw, w.dt, 10, 60)
check("enabled: panel shows the band-passed gather", np.allclose(shown(), ref))
w._recompute_timer.stop(); w._recompute_spectrum(); app.processEvents()
check("velocity spectrum is computed from the FILTERED data (differs, matches core)", not np.allclose(w.S, S_off) and np.allclose(w.S, core.velocity_spectrum(ref, o, w.dt, w.t0s, w.vels, "classic", 0.048, 0.30)))
check("spectrum cache is keyed by the filter (separate entries)", len(w.spec_cache) > n_cache_off)
check("mute zone of the displayed filtered gather is exactly zero", (shown()[raw == 0][:5000] == 0).all() and (raw == 0).sum() > 100)
w.agc_chk.setChecked(True); app.processEvents()
check("AGC is applied AFTER the filter (display = agc(bandpass(data)))", np.allclose(shown(), core.agc(ref, w.dt, 0.5)))
w.agc_chk.setChecked(False); app.processEvents()
w.auto_pick(); picks = [list(p) for p in w.picks[1000]]
P = w.picks[1000]; tp = np.array([p[0] for p in P]); vp_ = np.array([p[1] for p in P])
check("NMO panel is built from the filtered gather", np.allclose(np.asarray(w.img_nmo.image), core.nmo(ref, o, w.dt, tp, vp_, 0.3)))

w.bp_lo.setValue(20.0); w._filter_timer.stop(); w._apply_filter_change(); app.processEvents()
check("changing a corner re-filters the display", np.allclose(shown(), core.bandpass(raw, w.dt, 20, 60)))
w.bp_lo.setValue(70.0); w._filter_timer.stop(); w._apply_filter_change(); app.processEvents()
check("invalid band (low >= high): warning shown, data left unfiltered", "not applied" in w.status.text() and np.array_equal(shown(), raw))
w.bp_lo.setValue(0.0); w.bp_hi.setValue(w.bp_hi.maximum()); w._filter_timer.stop(); w._apply_filter_change()
check("both corners fully open -> no filtering", w.filter_params() is None)
w.bp_lo.setValue(10.0); w.bp_hi.setValue(60.0); w._filter_timer.stop(); w._apply_filter_change(); app.processEvents()
check("toggling the filter never changes the picks", picks == [list(p) for p in w.picks[1000]])
w.bp_chk.setChecked(False); app.processEvents(); w._recompute_timer.stop(); w._recompute_spectrum()
check("switching it off restores the original spectrum exactly", np.array_equal(w.S, S_off) and np.array_equal(shown(), raw))

# exports
w.bp_chk.setChecked(True); app.processEvents()
tg2 = np.arange(raw.shape[1]) * w.dt; vint = np.interp(tg2, tp, vp_)
def exported(): Gx, _ = core.read_gathers("bpm_muted.nmo_cdp1000.sgy"); return Gx[1000][0]
w.export_nmo_current()
check("export defaults to UNFILTERED data even while the filter is on", np.allclose(exported(), core.nmo(raw, o, w.dt, tg2, vint, 0.3), atol=1e-5) and "[unfiltered data]" in w.status.text())
w.export_filtered_act.setChecked(True); w.export_nmo_current()
check("with the menu option ticked, the export contains the filtered data", np.allclose(exported(), core.nmo(ref, o, w.dt, tg2, vint, 0.3), atol=1e-5) and "band-pass 10-60 Hz applied" in w.status.text())
w.bp_chk.setChecked(False); w.export_nmo_current()
check("option ticked but filter off -> unfiltered export", np.allclose(exported(), core.nmo(raw, o, w.dt, tg2, vint, 0.3), atol=1e-5) and "[unfiltered data]" in w.status.text())

w.dirty = False
for f in glob.glob("bpm_*"): os.remove(f)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
