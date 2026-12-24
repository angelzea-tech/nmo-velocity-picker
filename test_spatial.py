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

import os, sys, glob, subprocess, warnings
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from scipy.ndimage import uniform_filter, median_filter
import nmo_core as core

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- vs scipy on a regular grid
ncdp, nx, nt = 9, 11, 40
arr = rng.standard_normal((ncdp, nx, nt)); offs = 100 + 50 * np.arange(nx, dtype=float)
G = {1000 + c: (arr[c].astype(np.float32), offs) for c in range(ncdp)}
for name, ref in (("mean", uniform_filter(arr, size=(3, 3, 1))), ("median", median_filter(arr, size=(3, 3, 1)))):
    out = np.stack([core.spatial_filter(G, 1000 + c, name, 3, 3) for c in range(ncdp)])
    check(f"{name} 3x3 equals scipy on a regular grid (interior, max diff {np.abs(out[1:-1,1:-1]-ref[1:-1,1:-1]).max():.1e})",
          np.abs(out[1:-1, 1:-1] - ref[1:-1, 1:-1]).max() < 1e-5)
for name in core.SPATIAL_FILTERS:
    out5 = np.stack([core.spatial_filter(G, 1000 + c, name, 5, 3) for c in range(ncdp)])
    ref5 = (uniform_filter if name == "mean" else median_filter)(arr, size=(5, 3, 1))
    check(f"{name} 5x3 (5 CDPs) equals scipy in the interior", np.abs(out5[2:-2, 1:-1] - ref5[2:-2, 1:-1]).max() < 1e-5)

# ---------------------------------------------------------------- API behaviour
g0 = G[1004][0]; g0c = g0.copy()
check("window 1x1 returns the input unchanged (a copy)", all(np.array_equal(core.spatial_filter(G, 1004, m, 1, 1), g0) and core.spatial_filter(G, 1004, m, 1, 1) is not g0 for m in core.SPATIAL_FILTERS))
o = core.spatial_filter(G, 1004, "mean", 3, 3)
check("input not modified; shape and float32 dtype kept", np.array_equal(g0, g0c) and o.shape == g0.shape and o.dtype == np.float32)
check("works on a single-CDP dictionary (offset-only smoothing)", core.spatial_filter({7: (g0, offs)}, 7, "mean", 3, 3).shape == g0.shape)
for bad, label in ((lambda: core.spatial_filter(G, 1004, "nope", 3, 3), "unknown method"), (lambda: core.spatial_filter(G, 1004, "mean", 0, 3), "window 0")):
    try: bad(); check(f"raises ValueError on {label}", False)
    except ValueError: check(f"raises ValueError on {label}", True)
try: core.spatial_filter(G, 5555, "mean", 3, 3); check("raises KeyError for a missing CDP", False)
except KeyError: check("raises KeyError for a missing CDP", True)

# ---------------------------------------------------------------- brute-force reference on awkward geometry
def reference(gathers, cdp, method, n_cdp, n_off):
    """Slow and independent: loops over traces, explicit distance test, zero-aware statistic."""
    cdps = sorted(gathers); i = cdps.index(cdp); k = (n_cdp - 1) // 2
    block = cdps[max(0, i - k): i + k + 1]
    g, o = gathers[cdp]
    sp = np.median([d for d in np.diff(np.sort(o)) if d > 0]); hw = (n_off - 1) / 2 * sp
    out = np.zeros(g.shape)
    for ti in range(len(o)):
        members = []
        for c in block:
            gc, oc = gathers[c]
            for tj in range(len(oc)):
                if c == cdp and n_off == 1: take = (tj == ti)
                else: take = abs(oc[tj] - o[ti]) <= hw * 1.001 + 1e-6
                if take: members.append(gc[tj].astype(np.float64))
        M = np.array(members)
        for s in range(g.shape[1]):
            v = M[:, s][M[:, s] != 0]
            out[ti, s] = 0.0 if len(v) == 0 else (v.mean() if method == "mean" else np.median(v))
    return out
rs = np.random.default_rng(5)
irr = {  # three CDPs with DIFFERENT irregular offset grids, duplicate offsets, and a missing CDP number (281)
    280: (rs.standard_normal((9, 30)).astype(np.float32), np.array([-1713, -1663, -1562, -913, -163, -163, 138, 888, 1937], float)),
    282: (rs.standard_normal((8, 30)).astype(np.float32), np.array([-1663, -1612, -1512, -113, -113, 38, 1087, 1987], float)),
    283: (rs.standard_normal((10, 30)).astype(np.float32), np.array([-2037, -1638, -1488, -888, -88, -88, 63, 813, 1412, 2012], float))}
irr[282][0][2, 10:20] = 0.0; irr[280][0][4, :12] = 0.0; irr[283][0][5, 5:25] = 0.0          # mutes
for method in core.SPATIAL_FILTERS:
    for (nc, no) in ((3, 3), (3, 5), (1, 3), (3, 1), (2, 3)):
        want = reference(irr, 282, method, nc, no)
        got = core.spatial_filter(irr, 282, method, nc, no, keep_zeros=False)
        check(f"irregular offsets / different grids / gap in CDP numbers: {method} {nc}x{no} equals the brute-force reference (max diff {np.abs(got-want).max():.1e})",
              np.abs(got - want).max() < 1e-5)

# ---------------------------------------------------------------- statistics
big = {c: (rng.standard_normal((11, 600)).astype(np.float64), 100 + 50 * np.arange(11, dtype=float)) for c in range(9)}
m_out = np.stack([core.mean_filter_cdp_offset(big, c, 3, 3) for c in range(1, 8)])[:, 1:-1]
d_out = np.stack([core.median_filter_cdp_offset(big, c, 3, 3) for c in range(1, 8)])[:, 1:-1]
rm, rd = m_out.std(), d_out.std()
check(f"mean 3x3 (9 traces) cuts white noise to {rm:.3f} of its level (theory 1/3)", abs(rm - 1 / 3) < 0.02)
check(f"median is less efficient on Gaussian noise: {rd:.3f} vs mean {rm:.3f} (ratio {rd/rm:.2f}, theory about 1.25)", 1.1 < rd / rm < 1.45)
clean = np.sin(2 * np.pi * 0.02 * np.arange(600))[None, None, :] * np.ones((9, 11, 1))
spk = clean + 0.05 * rng.standard_normal(clean.shape); hit = rng.random(clean.shape) < 0.02; spk[hit] += 100 * rng.choice([-1, 1], hit.sum())
S = {c: (spk[c].copy(), 100 + 50 * np.arange(11, dtype=float)) for c in range(9)}
em = np.sqrt(np.mean([(core.mean_filter_cdp_offset(S, c, 3, 3) - clean[c]) ** 2 for c in range(1, 8)]))
ed = np.sqrt(np.mean([(core.median_filter_cdp_offset(S, c, 3, 3) - clean[c]) ** 2 for c in range(1, 8)]))
check(f"spikes (2 % of samples, 100x amplitude): median error {ed:.3f} vs mean error {em:.3f}", ed < 0.2 * em)
flat = {c: (np.tile(np.sin(2 * np.pi * 0.03 * np.arange(300)), (11, 1)) + 0.0, 100 + 50 * np.arange(11, dtype=float)) for c in range(9)}
check("a flat coherent event keeps its exact amplitude (mean and median, including the edges)",
      all(np.allclose(core.spatial_filter(flat, c, m, 3, 3), flat[c][0], atol=1e-9) for c in range(9) for m in core.SPATIAL_FILTERS))

# ---------------------------------------------------------------- mutes / zeros
mt = {c: (np.full((9, 120), 5.0), 100 + 50 * np.arange(9, dtype=float)) for c in range(5)}
for c in range(5):                                          # mute time grows with offset, zeros above it
    for i in range(9): mt[c][0][i, : 10 + 8 * i] = 0.0
for m in core.SPATIAL_FILTERS:
    o = core.spatial_filter(mt, 2, m, 3, 3)
    live = mt[2][0] != 0
    check(f"{m}: amplitude beside a mute is NOT diluted (all live samples stay 5.0)", np.allclose(o[live], 5.0))
    runs_zero = (mt[2][0] == 0)
    check(f"{m}: the centre trace's own mute zone stays exactly zero (no leakage)", (o[runs_zero] == 0).all())
naive = np.mean([mt[c][0][i] for c in (1, 2, 3) for i in (3, 4, 5)], axis=0)
check("(a naive mean that counts zeros as data would dilute them: min naive value %.2f < 5)" % naive[naive > 0].min(), naive[naive > 0].min() < 5.0)
alln = {1: (np.zeros((3, 20)), np.array([0., 100., 200.])), 2: (np.zeros((3, 20)), np.array([0., 100., 200.]))}
with warnings.catch_warnings():
    warnings.simplefilter("error")                          # any RuntimeWarning (all-NaN slice) would raise
    try: r = core.median_filter_cdp_offset(alln, 1, 3, 3); check("all-muted neighbourhood: median returns zeros with no warnings", (r == 0).all())
    except Warning as e: check(f"no warnings on all-muted data ({e})", False)

# ---------------------------------------------------------------- the caveat, quantified: smearing of moveout
import make_gathers as mg
mg.NOISE = 0.0
Gs, dts = core.read_gathers("synthetic_cdp.sgy"); T = np.load("truth.npz")["truth"]
ci = 12; clean_g = mg.make_gather(ci)[0].astype(np.float64); offs_s = np.arange(100, 3200, 100.0)
tg = np.arange(clean_g.shape[1]) * dts
flat_g = core.nmo(clean_g, offs_s, dts, T[ci][:, 0], T[ci][:, 1], stretch=5.0)            # NMO-corrected with the true velocities
def retain(gather):
    f = core.mean_filter_cdp_offset({1: (gather, offs_s)}, 1, 1, 7)                       # 7 traces along offset
    r = []
    for t0, _ in T[ci][3:]:
        i = int(t0 / dts); a, b = gather[:, i-6:i+7], f[:, i-6:i+7]; r.append(np.sqrt((b ** 2).sum() / (a ** 2).sum()))
    return float(np.mean(r))
r_flat, r_hyp = retain(flat_g), retain(clean_g)
print(f"      energy retained after a 7-trace offset mean: NMO-corrected (flat) {r_flat:.3f}, uncorrected (hyperbolic) {r_hyp:.3f}")
check("smoothing keeps flat events (>95 %) and smears uncorrected hyperbolic ones (clearly less)", r_flat > 0.95 and r_hyp < r_flat - 0.1)

# ---------------------------------------------------------------- GUI
from PySide6 import QtWidgets
import velocity_picker as vp
for f in glob.glob("spt_*"): os.remove(f)
import shutil; shutil.copy("synthetic_cdp.sgy", "spt_synth.sgy")          # work on a copy so exports land beside it and get cleaned up
app = QtWidgets.QApplication([])
w = vp.VelocityPicker("spt_synth.sgy", picks_path="spt_synth.picks.json"); w.show(); w.set_cdp(1010); app.processEvents()
raw = w.gathers; c0 = 1010
check("default: spatial filter off, gather() returns the raw data untouched", w.sf_box.currentData() is None and w.spatial_params() is None and w.gather(c0)[0] is raw[c0][0])
check("combo lists Off, Mean and Median", [w.sf_box.itemData(k) for k in range(w.sf_box.count())] == [None, "mean", "median"])
S_off = w.S.copy(); picks_before = [list(p) for p in (w.auto_pick() or w.picks[c0])]
w.agc_chk.setChecked(False)
for idx, name in ((1, "mean"), (2, "median")):
    w.sf_box.setCurrentIndex(idx); w._filter_timer.stop(); app.processEvents()
    block = {c: raw[c] for c in (1009, 1010, 1011)}
    ref = core.spatial_filter(block, c0, name, 3, 3)
    check(f"{name} 3x3: gather() and the displayed panel equal the core filter over CDPs 1009-1011", np.allclose(w.gather(c0)[0], ref) and np.allclose(np.asarray(w.img_raw.image), ref))
    w._recompute_timer.stop(); w._recompute_spectrum()
    check(f"{name}: velocity spectrum is computed from the filtered data", np.allclose(w.S, core.velocity_spectrum(ref, raw[c0][1], w.dt, w.t0s, w.vels, "classic", 0.048, 0.30)) and not np.allclose(w.S, S_off))
    check(f"{name}: status bar names the filter and the offset reach", "input filters" in w.status.text() and f"{name} 3 CDP x 3 offsets" in w.status.text() and "+-100 m" in w.status.text())
check("toggling filters never changes the picks", picks_before == [list(p) for p in w.picks[c0]])
w.sf_ncdp.setValue(4); check(f"an even CDP count is bumped to the next odd number ({w.sf_ncdp.value()})", w.sf_ncdp.value() == 5)
w.sf_noff.setValue(6);  check(f"an even offset count is bumped to the next odd number ({w.sf_noff.value()})", w.sf_noff.value() == 7)
w.sf_ncdp.setValue(1); w.sf_noff.setValue(1); check("window 1x1 means no filtering", w.spatial_params() is None)
w.sf_ncdp.setValue(3); w.sf_noff.setValue(3)
w.sf_box.setCurrentIndex(0); w._filter_timer.stop(); w._recompute_timer.stop(); w._recompute_spectrum(); app.processEvents()
check("back to Off restores the original spectrum and the raw display exactly", np.array_equal(w.S, S_off) and np.array_equal(np.asarray(w.img_raw.image), raw[c0][0]))

# order with the band-pass: band-pass first, then the spatial filter
w.bp_lo.setValue(10.0); w.bp_hi.setValue(60.0); w.bp_chk.setChecked(True); w.sf_box.setCurrentIndex(1); w._filter_timer.stop(); app.processEvents()
blk = {c: (core.bandpass(raw[c][0], w.dt, 10, 60), raw[c][1]) for c in (1009, 1010, 1011)}
check("with both on: band-pass is applied first, then the spatial filter", np.allclose(w.gather(c0)[0], core.mean_filter_cdp_offset(blk, c0, 3, 3), atol=1e-6))

# edges of the line: only the available neighbours are used
w.set_cdp(1000); app.processEvents()
edge_ref = core.mean_filter_cdp_offset({c: blk_ for c, blk_ in ((1000, (core.bandpass(raw[1000][0], w.dt, 10, 60), raw[1000][1])), (1001, (core.bandpass(raw[1001][0], w.dt, 10, 60), raw[1001][1])))}, 1000, 3, 3)
check("first CDP of the line: uses CDPs 1000-1001 only, no crash", np.allclose(w.gather(1000)[0], edge_ref, atol=1e-6))
w.set_cdp(c0)

# exports
w.bp_chk.setChecked(False); w.sf_box.setCurrentIndex(1); w._filter_timer.stop(); app.processEvents()
P = w.picks[c0]; tp = np.array([p[0] for p in P]); vv = np.array([p[1] for p in P])
tg2 = np.arange(raw[c0][0].shape[1]) * w.dt; vint = np.interp(tg2, tp, vv)
def exported(): Gx, _ = core.read_gathers("spt_synth.nmo_cdp1010.sgy"); return Gx[c0][0]
w.export_nmo_current()
check("export is UNFILTERED by default even with a spatial filter on", np.allclose(exported(), core.nmo(raw[c0][0], raw[c0][1], w.dt, tg2, vint, 0.3), atol=1e-5) and "[unfiltered data]" in w.status.text())
w.export_filtered_act.setChecked(True); w.export_nmo_current()
want = core.nmo(core.mean_filter_cdp_offset({c: raw[c] for c in (1009, 1010, 1011)}, c0, 3, 3), raw[c0][1], w.dt, tg2, vint, 0.3)
check("with the option ticked the export contains the spatially filtered data", np.allclose(exported(), want, atol=1e-5) and "mean 3x3 applied" in w.status.text())

# a file with ONE CDP: offset-only smoothing and a clear note
w.dirty = False
G1, _ = core.read_gathers("synthetic_cdp.sgy")
np.save("spt_one.npy", G1[1010][0].T[:, :, None].astype(np.float32))
subprocess.run([sys.executable, "npy_to_segy.py", "spt_one.npy", "spt_one.sgy", "--dt-ms", "4", "--dx", "100", "--x0", "100", "--cdp-first", "1010"], check=True, capture_output=True)
w1 = vp.VelocityPicker("spt_one.sgy", picks_path="spt_one.picks.json"); w1.show(); app.processEvents()
w1.agc_chk.setChecked(False); w1.sf_box.setCurrentIndex(2); w1._filter_timer.stop(); app.processEvents()
r1 = core.median_filter_cdp_offset({1010: G1[1010]}, 1010, 3, 3)
check("single-CDP file: smooths across offsets only and says so", np.allclose(w1.gather(1010)[0], r1) and "only one CDP" in w1.status.text())
w1.dirty = False
for f in glob.glob("spt_*"): os.remove(f)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
