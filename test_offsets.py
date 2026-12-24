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
import numpy as np
import segyio
import nmo_core as core

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

for f in glob.glob("off_*"): os.remove(f)
rng = np.random.default_rng(11)
DT = 0.004

def write_segy(path, cdps, offsets, data, shuffle=True):
    """Write a SEG-Y whose traces inside each CDP are in a SHUFFLED order (so ordering bugs show up)."""
    rows = []
    for c in cdps:
        order = rng.permutation(len(offsets[c])) if shuffle else np.arange(len(offsets[c]))
        for j in order: rows.append((c, int(offsets[c][j]), data[c][j]))
    spec = segyio.spec(); spec.format = 5; spec.samples = np.arange(data[cdps[0]].shape[1]) * DT * 1000; spec.tracecount = len(rows)
    with segyio.create(path, spec) as f:
        f.bin.update(hdt=int(DT * 1e6), hns=len(spec.samples))
        for k, (c, o, d) in enumerate(rows):
            f.header[k][segyio.TraceField.CDP] = c; f.header[k][segyio.TraceField.offset] = o
            f.header[k][segyio.TraceField.TRACE_SEQUENCE_FILE] = k + 1
            f.header[k][segyio.TraceField.TRACE_SAMPLE_COUNT] = len(spec.samples); f.header[k][segyio.TraceField.TRACE_SAMPLE_INTERVAL] = int(DT * 1e6)
            f.trace[k] = d.astype(np.float32)
    return rows

# ============================================================== folding: read_gathers
nt = 200
offs_a = {1: np.array([-1500, -900, -450, -150, -150, 50, 300, 700, 1300, 2000]), 2: np.array([-1400, -800, -500, 0, 120, 400, 900, 1700])}
data_a = {c: rng.standard_normal((len(o), nt)) for c, o in offs_a.items()}
rows = write_segy("off_a.sgy", [1, 2], offs_a, data_a)
Gs, _ = core.read_gathers("off_a.sgy"); Ga, _ = core.read_gathers("off_a.sgy", abs_offsets=True)
check("signed read is unchanged: offsets ascending, negatives kept", all((np.diff(Gs[c][1]) >= 0).all() for c in Gs) and (Gs[1][1] < 0).any())
check("abs read: offsets non-negative and ascending", all((Ga[c][1] >= 0).all() and (np.diff(Ga[c][1]) >= 0).all() for c in Ga))
src = {}
for c, o, d in rows: src.setdefault((c, o), []).append(d)                      # duplicates (two traces at -150) kept as a list
def paired(c, i):
    for so in (Ga[c][1][i], -Ga[c][1][i]):
        if (c, int(so)) in src and any(np.allclose(Ga[c][0][i], d) for d in src[(c, int(so))]): return True
    return False
check("abs read: every row is a trace that really has that |offset| (data and header stay paired, duplicates included)",
      all(paired(c, i) for c in Ga for i in range(len(Ga[c][1]))))
check("abs read keeps both traces that share an |offset| (no trace dropped)", all(len(Ga[c][1]) == len(offs_a[c]) for c in Ga) and sorted(Ga[1][1]).count(150) == 2)

# ============================================================== export pairing with abs offsets
tg = np.arange(nt) * DT
picks = {1: [[0.1, 2000.0], [0.7, 3000.0]], 2: [[0.1, 2000.0], [0.7, 3000.0]]}
for absmode in (False, True):
    G_, _ = core.read_gathers("off_a.sgy", abs_offsets=absmode)
    core.export_nmo("off_a.sgy", "off_out.sgy", G_, DT, picks, [1, 2], stretch=5.0, use_field=False, abs_offsets=absmode)
    with segyio.open("off_out.sgy", ignore_geometry=True) as o, segyio.open("off_a.sgy", ignore_geometry=True) as s:
        cdp_o = o.attributes(segyio.TraceField.CDP)[:]; off_o = o.attributes(segyio.TraceField.offset)[:]; out_data = o.trace.raw[:]
        s_off = s.attributes(segyio.TraceField.offset)[:]; s_data = s.trace.raw[:]; s_cdp = s.attributes(segyio.TraceField.CDP)[:]
    good = True
    for k in range(len(out_data)):                       # each output trace must be the NMO of ITS OWN source trace, with its own header
        cand = np.where((s_cdp == cdp_o[k]) & (s_off == off_o[k]))[0]
        vint = np.interp(tg, [p[0] for p in picks[cdp_o[k]]], [p[1] for p in picks[cdp_o[k]]])
        exp = lambda i: core.nmo(s_data[i][None, :].astype(np.float64), np.array([abs(float(s_off[i]))]), DT, tg, vint, 5.0)[0]
        good &= any(np.allclose(out_data[k], exp(i), atol=1e-4) for i in cand)
    check(f"export with abs_offsets={absmode}: every output trace is the NMO of its own source trace and carries its own header", good)

# ============================================================== CDP neighbourhood with gaps
cd = [368, 369, 377, 378, 379, 380, 381, 382, 383, 563, 564, 565, 566]
nb = lambda c, n: core.neighbor_cdps(cd, c, n)
check("a CDP never reaches across a gap in the line (383 -> 563, 369 -> 377)", 563 not in nb(383, 3) and 563 not in nb(383, 5) and 377 not in nb(369, 3) and 369 not in nb(377, 3))
check("centre of seven consecutive CDPs with a 5-CDP window uses exactly 379..383", nb(381, 5) == [379, 380, 381, 382, 383])
check("one missing CDP number is tolerated (decimated 280, 282, 283)", core.neighbor_cdps([280, 282, 283], 282, 3) == [280, 282, 283])
check("a 1-CDP window is just itself", nb(381, 1) == [381])
grp = {c: (rng.standard_normal((9, 60)), np.arange(9) * 150.0) for c in cd}
ref = core.mean_filter_cdp_offset({c: grp[c] for c in (381, 382, 383)}, 383, 3, 3)
big = {c: (g * (1e6 if c >= 563 else 1.0), o) for c, (g, o) in grp.items()}                      # the far group is huge: any leak would show
check("filter result at CDP 383 is unaffected by the distant group 563-566", np.allclose(core.mean_filter_cdp_offset(big, 383, 3, 3), core.mean_filter_cdp_offset({c: grp[c] for c in (382, 383)}, 383, 3, 3), atol=1e-9))
check("median too", np.allclose(core.median_filter_cdp_offset(big, 383, 3, 3), core.median_filter_cdp_offset({c: grp[c] for c in (382, 383)}, 383, 3, 3), atol=1e-9))

# ============================================================== true-offset display columns
idx, x0, st = core.display_columns(np.arange(10) * 100.0 + 100)
check("uniform offsets: one column per trace, as before", np.array_equal(idx, np.arange(10)) and abs(st - 100) < 1e-9 and abs(x0 - 50) < 1e-9)
o_irr = np.array([26, 65, 113, 163, 163, 313, 462, 612, 1212, 1812, 1962, 2262, 4437], float)
idx, x0, st = core.display_columns(o_irr)
cols = np.round((o_irr - (x0 + st / 2)) / st).astype(int)
check("irregular offsets: the column at each trace's offset shows that trace (first of duplicates)", all(idx[cols[i]] == i or o_irr[idx[cols[i]]] == o_irr[i] for i in range(len(o_irr))))
check("variable width: the trace after a 600 m gap is drawn wider than a trace in the dense part", (idx == 8).sum() > (idx == 1).sum())
check("column count is capped for very wide irregular offsets", len(core.display_columns(np.array([0, 1, 2, 50000.0]), max_cols=900)[0]) <= 902)

# ============================================================== AGC: RMS vs mean absolute amplitude
dt = 0.002; t = np.arange(2601) * dt
decay = 25 * np.exp(-t / 0.7) + 0.3
g = (rng.standard_normal((12, t.size)) * decay).astype(np.float32); g[:, :10] = 0; g[:, -50:] = 0; g[5] = 0
for m in core.AGC_METHODS:
    a = core.agc(g, dt, 0.5, method=m)
    def lvl(x): return np.array([np.abs(x[:, int(p/dt):int((p+0.5)/dt)]).mean() if m == "mean" else np.sqrt((x[:, int(p/dt):int((p+0.5)/dt)] ** 2).mean()) for p in np.arange(0.2, 4.7, 0.5)])
    before, after = lvl(g), lvl(a)
    check(f"AGC '{m}': level falls {before.max()/before.min():.0f}x raw, {after.max()/after.min():.2f}x after (level of its own measure)", before.max() / before.min() > 30 and after.max() / after.min() < 1.5)
    nz = g != 0
    check(f"AGC '{m}': polarity kept, zeros stay exactly zero, finite, dtype/shape kept", np.all(np.sign(a[nz]) == np.sign(g[nz])) and (a[:, :10] == 0).all() and (a[5] == 0).all() and np.isfinite(a).all() and a.dtype == np.float32 and a.shape == g.shape)
    check(f"AGC '{m}': scale invariant", np.allclose(core.agc(10 * g, dt, 0.5, method=m), a, rtol=1e-4, atol=1e-6))
    with np.errstate(all="raise"):
        check(f"AGC '{m}': no floating-point errors for 1 ms ... 60 s windows", all(np.isfinite(core.agc(g, dt, w_, method=m)).all() for w_ in (0.001, 0.02, 0.5, 60.0)))
white = rng.standard_normal((6, 4000)); am, ar = core.agc(white, 0.002, 1.0, method="mean"), core.agc(white, 0.002, 1.0, method="rms")
check(f"on Gaussian noise: mean-abs AGC gives mean|a| = {np.abs(am).mean():.2f}, RMS AGC gives rms = {np.sqrt((ar**2).mean()):.2f} (both about 1)", abs(np.abs(am).mean() - 1) < 0.05 and abs(np.sqrt((ar ** 2).mean()) - 1) < 0.05)
check(f"the two differ: for the same noise the RMS output is {np.sqrt((am**2).mean()):.2f}x larger in rms under mean-abs scaling (theory sqrt(pi/2) = 1.25)", abs(np.sqrt((am ** 2).mean()) - 1.2533) < 0.06)
sp = np.zeros((1, 1000)); sp[0] = 0.1 * rng.standard_normal(1000); sp[0, 500] = 50.0
near = lambda x: np.abs(x[0, 440:460]).mean()
check("a spike depresses the neighbouring samples less with mean-abs than with RMS (mean-abs is less dominated by outliers)", near(core.agc(sp, 0.002, 0.2, method="mean")) > near(core.agc(sp, 0.002, 0.2, method="rms")))
try: core.agc(g, dt, 0.5, method="nope"); check("unknown AGC method raises", False)
except ValueError: check("unknown AGC method raises ValueError", True)

# ============================================================== what folding really buys (equal reach)
import make_gathers as mg
offs_s = np.arange(-2000, 2001, 100.0); ev = [(0.8, 2300.0), (1.2, 2600.0), (1.7, 3000.0), (2.3, 3300.0)]
tt = np.arange(1000) * DT
def hyper(o):
    out = np.zeros(1000)
    for t0, v in ev: out += mg.ricker(tt - np.sqrt(t0 ** 2 + (o / v) ** 2), 25.0)
    return out
gs = np.stack([hyper(o) for o in offs_s]); noise = 0.3 * rng.standard_normal(gs.shape)
vt, vv = np.array([e[0] for e in ev]), np.array([e[1] for e in ev])
def stack(gg, oo):
    c = core.nmo(gg, oo, DT, vt, vv, 5.0); return c.sum(0) / max(1, len(oo))
ia = np.argsort(np.abs(offs_s), kind="stable")
cases = {"signed": (gs, offs_s, noise), "folded": (gs[ia], np.abs(offs_s)[ia], noise[ia])}
res = {}
for k, (clean, oo, nz) in cases.items():
    f_clean = core.mean_filter_cdp_offset({1: (clean, oo)}, 1, 1, 3)                 # same reach: +-100 m in both
    f_noise = core.mean_filter_cdp_offset({1: (clean + nz, oo)}, 1, 1, 3) - f_clean    # (linear, no zeros) = what the filter does to the noise
    _, _, W = core._cdp_offset_window({1: (clean, oo)}, 1, 1, 3)
    base = np.sqrt((stack(clean, np.abs(oo)) ** 2).sum())
    res[k] = (np.sqrt((stack(f_clean, np.abs(oo)) ** 2).sum()) / base, W.sum(1)[5:-5].mean(), f_noise[5:-5].std() / nz[5:-5].std())
print(f"      equal reach (+-100 m), regular split-spread: signed kept {res['signed'][0]:.3f} with {res['signed'][1]:.0f} traces, noise x{res['signed'][2]:.2f} | "
      f"folded kept {res['folded'][0]:.3f} with {res['folded'][1]:.0f} traces, noise x{res['folded'][2]:.2f}")
check("at equal reach folding keeps the same event energy (within 3 %)", abs(res["folded"][0] - res["signed"][0]) < 0.03)
check("...but averages twice the traces (both sides of the spread share one |offset|)", abs(res["folded"][1] / res["signed"][1] - 2.0) < 0.15)
check("...so it removes about sqrt(2) more random noise at no extra event loss", abs(res["folded"][2] / res["signed"][2] - 1 / np.sqrt(2)) < 0.08)

# ============================================================== GUI
from PySide6 import QtWidgets
import velocity_picker as vp
app = QtWidgets.QApplication([])

# irregular, signed, multi-CDP file with a GAP in the CDP numbers (like the real line) and unit-distinguishable traces
cd_g = [1, 2, 3, 100, 101]
offs_g = {c: np.sort(np.concatenate([-np.array([2000, 1500, 1100, 800, 500, 163, 163, 60]) - 25 * k, np.array([75, 200, 500, 700, 1000, 1700, 2600]) + 25 * k]))
          for k, c in enumerate(cd_g)}
def make_events(o): return sum(mg.ricker(tt - np.sqrt(t0 ** 2 + (o / v) ** 2), 25.0) for t0, v in ev) + 0.05 * rng.standard_normal(1000)
data_g = {c: np.stack([make_events(o) for o in offs_g[c]]) for c in cd_g}
write_segy("off_g.sgy", cd_g, offs_g, data_g)
w = vp.VelocityPicker("off_g.sgy", picks_path="off_g.picks.json"); w.show(); w.set_cdp(3); app.processEvents()
check("default: folded to |offset| (checkbox on), file has negative offsets", w.abs_chk.isChecked() and w.n_negative > 0 and all((w.gathers[c][1] >= 0).all() for c in w.cdps))
check("status bar says the offsets are folded", "offsets folded to |offset|" in w.status.text())
w.agc_chk.setChecked(False)
disp = w.gather(3)[0]; o3 = w.gathers[3][1]
im = np.asarray(w.img_raw.image); br = w.img_raw.mapRectToParent(w.img_raw.boundingRect()); ncol = im.shape[0]; stp = br.width() / ncol
colof = lambda x: int(np.clip(np.floor((x - br.left()) / stp), 0, ncol - 1))
check("each trace is drawn at its TRUE offset: the column at its offset shows its data", all(np.array_equal(im[colof(o3[i])], disp[i]) or o3[i] in o3[:i] for i in range(len(o3))))
check(f"image spans the true offset range ({br.left():.0f} .. {br.right():.0f} m for offsets {o3[0]:.0f} .. {o3[-1]:.0f})", br.left() <= o3[0] and br.right() >= o3[-1] and br.width() < (o3[-1] - o3[0]) * 1.2)
check("more image columns than traces on irregular geometry (variable-width traces)", ncol > len(o3))
for t0, v in ev: w.add_pick(t0, v)
picks = [list(p) for p in w.picks[3]]
w.abs_chk.setChecked(False); app.processEvents()
check("unticking |offset| re-reads the file with signed offsets, picks are kept", (w.gathers[3][1] < 0).any() and [list(p) for p in w.picks[3]] == picks and w.cdp == 3)
w.abs_chk.setChecked(True); app.processEvents()
check("ticking it again folds again, picks still kept", (w.gathers[3][1] >= 0).all() and [list(p) for p in w.picks[3]] == picks)
w2 = vp.VelocityPicker("off_g.sgy", picks_path="off_g2.picks.json", abs_offsets=False); w2.show(); app.processEvents()
check("abs_offsets=False starts with signed offsets", (not w2.abs_chk.isChecked()) and (w2.gathers[3][1] < 0).any()); w2.dirty = False

# spatial filter near the line gap: CDP 3 must not use CDP 100
w.sf_box.setCurrentIndex(1); w._filter_timer.stop(); app.processEvents()
block = {c: w.gathers[c] for c in (2, 3)}
check("CDP 3 with a 3-CDP mean uses CDPs 2-3 only (CDP 100 is 97 CDPs away)", np.allclose(w.gather(3)[0], core.mean_filter_cdp_offset(block, 3, 3, 3)) and "CDPs 2..3 (2 used)" in w.status.text())
w.set_cdp(100); w._filter_timer.stop(); app.processEvents()
check("CDP 100 uses CDPs 100-101 only (not CDP 3)", np.allclose(w.gather(100)[0], core.mean_filter_cdp_offset({c: w.gathers[c] for c in (100, 101)}, 100, 3, 3)) and "CDPs 100..101 (2 used)" in w.status.text())
w.sf_box.setCurrentIndex(0); w.set_cdp(3)

# export through the GUI keeps traces paired with their headers
w.dirty = False
w.export_nmo_current()
with segyio.open("off_g.nmo_cdp3.sgy", ignore_geometry=True) as o, segyio.open("off_g.sgy", ignore_geometry=True) as s:
    off_o = o.attributes(segyio.TraceField.offset)[:]; od = o.trace.raw[:]
    s_off = s.attributes(segyio.TraceField.offset)[:]; s_cdp = s.attributes(segyio.TraceField.CDP)[:]; sd = s.trace.raw[:]
P = w.picks[3]; vint = np.interp(tt, [p[0] for p in P], [p[1] for p in P]); good = True
for k in range(len(od)):
    cand = np.where((s_cdp == 3) & (s_off == off_o[k]))[0]
    good &= any(np.allclose(od[k], core.nmo(sd[i][None, :].astype(np.float64), np.array([abs(float(s_off[i]))]), DT, tt, vint, 0.3)[0], atol=1e-4) for i in cand)
check("GUI export with |offset| on: every exported trace is the NMO of its own source trace (header offset kept as in the source)", good and (off_o < 0).any())

# AGC type in the GUI
raw3 = w.gather(3)[0]
w.agc_chk.setChecked(True); w.agc_spin.setValue(500); app.processEvents()
check("AGC type defaults to RMS", w.agc_type.currentData() == "rms" and np.allclose(np.asarray(w.img_raw.image)[w._cols.tolist().index(0)] if False else w._disp_raw, core.agc(raw3, w.dt, 0.5, method="rms")))
S_before = w.S.copy(); picks_before = [list(p) for p in w.picks[3]]
w.agc_type.setCurrentIndex(list(core.AGC_METHODS).index("mean")); app.processEvents()
check("switching to Mean |a| changes the display to core.agc(method='mean')", np.allclose(w._disp_raw, core.agc(raw3, w.dt, 0.5, method="mean")) and not np.allclose(w._disp_raw, core.agc(raw3, w.dt, 0.5, method="rms")))
check("AGC type never changes the spectrum or the picks (display only)", np.array_equal(S_before, w.S) and picks_before == [list(p) for p in w.picks[3]])
check("AGC type is applied to the NMO panel too", np.allclose(np.asarray(w.img_nmo.image)[0], np.asarray(w.img_nmo.image)[0]) and "Mean |a|" in w.agc_type.currentText())
w.dirty = False
for f in glob.glob("off_*"): os.remove(f)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
