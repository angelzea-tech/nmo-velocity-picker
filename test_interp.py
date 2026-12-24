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
import make_gathers as mg

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

for f in glob.glob("ipt_*"): os.remove(f)
DT, NT = 0.004, 1000
tt = np.arange(NT) * DT
W = slice(int(0.5 / DT), int(3.2 / DT))

def events(x, kind):
    x = np.asarray(x, float); out = np.zeros((len(x), NT))
    if kind == "flat":
        for t0, a in ((0.8, 1.0), (1.4, 0.8), (2.0, 0.9), (2.7, 0.7)): out += a * mg.ricker(tt[None, :] - t0, 25.0)
    elif kind == "dipping":
        for t0, v, a in ((0.8, 6000.0, 1.0), (1.4, -8000.0, 0.8), (2.0, 5000.0, 0.9), (2.7, -6000.0, 0.7)): out += a * mg.ricker(tt[None, :] - (t0 + x[:, None] / v), 25.0)
    else:
        for t0, v, a in ((0.8, 2300.0, 1.0), (1.4, 2700.0, 0.8), (2.0, 3100.0, 0.9), (2.7, 3300.0, 0.7)): out += a * mg.ricker(tt[None, :] - np.sqrt(t0 ** 2 + (x[:, None] / v) ** 2), 25.0)
    return out
def nrms(p, t): return float(np.linalg.norm((p - t)[:, W]) / np.linalg.norm(t[:, W]))
def lin(g, offs, x):
    o = np.argsort(offs); return np.stack([np.interp(x, offs[o], g[o, i]) for i in range(g.shape[1])], axis=1)
def draw(seed, n=40):
    rng = np.random.default_rng(seed); offs = np.sort(rng.choice(np.arange(0, 4500, 5.0), n, replace=False))
    nodes = np.arange(0, 4501, 50.0); return rng, offs, nodes[(nodes >= offs.min()) & (nodes <= offs.max())]

# ======================================================================= MWNI accuracy
r = {k: [] for k in ("flat", "dip", "dip_lin", "n_m", "n_l")}
for seed in range(4):
    rng, offs, nodes = draw(seed)
    r["flat"].append(nrms(core.mwni_interpolate(g := events(offs, "flat"), offs, DT, nodes, dx_model=50.0), events(nodes, "flat")))
    gd = events(offs, "dipping"); td = events(nodes, "dipping")
    r["dip"].append(nrms(core.mwni_interpolate(gd, offs, DT, nodes, dx_model=50.0), td)); r["dip_lin"].append(nrms(lin(gd, offs, nodes), td))
    gn = events(offs, "flat") + 0.2 * rng.standard_normal((len(offs), NT)); tf = events(nodes, "flat")
    r["n_m"].append(nrms(core.mwni_interpolate(gn, offs, DT, nodes, dx_model=50.0), tf)); r["n_l"].append(nrms(lin(gn, offs, nodes), tf))
m = {k: float(np.mean(v)) for k, v in r.items()}
check(f"MWNI recovers flat events from 40 irregular traces (NRMS {m['flat']:.3f})", m["flat"] < 0.06)
check(f"MWNI recovers dipping events: {m['dip']:.3f} vs linear interpolation {m['dip_lin']:.3f}", m["dip"] < 0.35 and m["dip"] < 0.5 * m["dip_lin"])
check(f"with noise MWNI beats linear interpolation: {m['n_m']:.3f} vs {m['n_l']:.3f}", m["n_m"] < 0.7 * m["n_l"])

# ======================================================================= damping lesson: noise must not be amplified
rng, offs, nodes = draw(21); clean = events(offs, "flat"); noisy = clean + 0.2 * rng.standard_normal(clean.shape)
def gain(mu):
    a = core.mwni_interpolate(noisy, offs, DT, nodes, dx_model=50.0, mu=mu) - core.mwni_interpolate(clean, offs, DT, nodes, dx_model=50.0, mu=mu)
    return float(a[:, W].std() / (noisy - clean)[:, W].std())
gd_, gt_ = gain(1.0), gain(1e-3)
check(f"default damping reduces noise (gain {gd_:.2f}); tiny damping amplifies it (gain {gt_:.2f})", gd_ < 0.6 and gt_ > 1.3)

# ======================================================================= regular, fully sampled: should reproduce the input
xs = np.arange(0, 4501, 50.0); gfull = events(xs, "flat")
out = core.mwni_interpolate(gfull, xs, DT, xs, dx_model=50.0)
check(f"fully sampled regular input is reproduced (NRMS {nrms(out, gfull):.3f})", nrms(out, gfull) < 0.06)

# ======================================================================= dip fan
rng, offs, nodes = draw(31); gn = events(offs, "flat") + 0.2 * rng.standard_normal((len(offs), NT)); tf = events(nodes, "flat")
e_fan = nrms(core.mwni_interpolate(gn, offs, DT, nodes, dx_model=50.0, vmin=1e5), tf); e_no = nrms(core.mwni_interpolate(gn, offs, DT, nodes, dx_model=50.0), tf)
check(f"a tight dip fan helps on flat noisy data ({e_fan:.3f} vs {e_no:.3f} without)", e_fan <= e_no)
errs = []
for seed in range(3):
    _, offs, nodes = draw(40 + seed); gh = events(offs, "hyper"); th = events(nodes, "hyper")
    errs.append((nrms(core.mwni_interpolate(gh, offs, DT, nodes, dx_model=50.0, vmin=1e5), th), nrms(core.mwni_interpolate(gh, offs, DT, nodes, dx_model=50.0), th)))
ef, en = np.mean([e[0] for e in errs]), np.mean([e[1] for e in errs])
check(f"...but on hyperbolic data a tight fan flattens the events and does worse ({ef:.3f} vs {en:.3f}); that is why the default is no fan", ef > en)

# ======================================================================= robustness
rng, offs, nodes = draw(51); g = events(offs, "flat") + 0.1 * rng.standard_normal((len(offs), NT))
p = rng.permutation(len(offs))
check("input order does not matter", np.allclose(core.mwni_interpolate(g, offs, DT, nodes, dx_model=50.0), core.mwni_interpolate(g[p], offs[p], DT, nodes, dx_model=50.0), atol=1e-4))
offd = np.sort(np.concatenate([offs, offs[[5, 12]]])); gd2 = events(offd, "flat")
od = core.mwni_interpolate(gd2, offd, DT, nodes, dx_model=50.0)
check("duplicate offsets do not break it (finite output, float32, right shape)", np.isfinite(od).all() and od.dtype == np.float32 and od.shape == (len(nodes), NT))
o70 = core.mwni_interpolate(g, offs, DT, nodes, dx_model=50.0, fmax=40.0); sp = np.abs(np.fft.rfft(o70, axis=1)); f = np.fft.rfftfreq(NT, DT)
check("nothing above fmax in the output spectrum", sp[:, f > 41].max() < 1e-4 * sp.max())
nd = core.regular_nodes(np.array([37.0, 190.0, 410.0]), 50.0)
check("regular_nodes: multiples of dx strictly inside the offset range (no extrapolation)", np.allclose(nd, [50, 100, 150, 200, 250, 300, 350, 400]) and nd.min() >= 37 and nd.max() <= 410)

# ======================================================================= interpolate_gather: lattice and mutes
def mute_dome(offs, t0=0.05, seed=0):   # low-level noise everywhere, then zeros above a first-break line that grows with offset
    g = events(offs, "flat") + 0.05 * np.random.default_rng(seed).standard_normal((len(offs), NT)); m = tt[None, :] < (t0 + offs[:, None] / 3500.0); g[m] = 0.0; return g
offA = np.array([40, 130, 300, 410, 660, 800, 1100, 1500, 1900.0]); offB = np.array([20, 90, 250, 480, 700, 905, 1250, 1600, 2050.0])
gA, xA = core.interpolate_gather(mute_dome(offA), offA, DT, "mwni", dx=50.0, fmax=60.0)
gB, xB = core.interpolate_gather(mute_dome(offB, seed=1), offB, DT, "mwni", dx=50.0, fmax=60.0)
check("two CDPs with different offsets land on the SAME 50 m lattice, inside their own ranges",
      np.allclose(xA % 50, 0) and np.allclose(xB % 50, 0) and xA.min() >= offA.min() and xA.max() <= offA.max() and xB.max() <= offB.max())
exp_i = np.interp(xA, offA, (0.05 + offA / 3500.0) / DT)                       # expected first-break sample for each new trace
first_i = np.argmax(gA != 0, axis=1)
check("mutes are carried to the new traces: the first non-zero sample sits on the interpolated first-break line (+-2 samples)", np.all(np.abs(first_i - exp_i) <= 2))
check("...and everything before it is EXACTLY zero while real signal follows", all((gA[i, :first_i[i]] == 0).all() for i in range(len(xA))) and np.abs(gA[:, int(2.0 / DT)]).max() > 0.05)
try: core.interpolate_gather(g[:5], offs[:5], DT, "nope"); check("unknown method raises", False)
except ValueError: check("unknown interpolation method raises ValueError", True)

# ======================================================================= Spitz
def lattice_case(gaps, noise, seed=5):
    rng = np.random.default_rng(seed); nodes_f = np.arange(0, 4501, 50.0); truth = events(nodes_f, "dipping")
    keep = np.arange(0, len(nodes_f), 2)
    if gaps: keep = np.delete(keep, rng.choice(np.arange(3, len(keep) - 3), gaps, replace=False))
    return nodes_f, truth, keep, truth[keep] + noise * rng.standard_normal((len(keep), NT))
for gaps in (0, 4):
    nodes_f, truth, keep, g = lattice_case(gaps, 0.0)
    out, xo = core.spitz_interpolate(g, nodes_f[keep], DT, fmax=70); tr = events(xo, "dipping")
    es, el, em = nrms(out, tr), nrms(lin(g, nodes_f[keep], xo), tr), nrms(core.mwni_interpolate(g, nodes_f[keep], DT, xo, dx_model=50.0), tr)
    check(f"Spitz on aliased decimated data ({gaps} extra gaps): {es:.3f} vs MWNI {em:.3f}, linear {el:.3f}", es < 0.6 and es < 0.75 * em and es < 0.75 * el)
check("Spitz output is the half-spaced lattice (twice the nodes minus one)", len(xo) == 2 * (keep.max() - keep.min()) // 2 + 1 and abs(np.diff(xo)[0] - 50.0) < 1e-6)
lp = np.fft.irfft(np.where((np.fft.rfftfreq(NT, DT) <= 70)[None, :], np.fft.rfft(g, axis=1), 0), n=NT, axis=1)
idx_known = np.round((nodes_f[keep] - xo[0]) / 50.0).astype(int)
check("Spitz keeps the recorded traces (band-limited to fmax)", nrms(out[idx_known], lp) < 0.05)
nodes_f, truth, keep, gn = lattice_case(4, 0.05)
es_n = nrms(core.spitz_interpolate(gn, nodes_f[keep], DT, fmax=70)[0], events(core.spitz_interpolate(gn, nodes_f[keep], DT, fmax=70)[1], "dipping"))
check(f"Spitz tolerates mild noise (0.05): NRMS {es_n:.3f}", es_n < 0.7)

rng = np.random.default_rng(8)
for label, offs_bad, frag in (("offsets off any lattice", np.sort(rng.uniform(0, 3000, 30)), "lattice"),
                              ("lattice mostly empty (30% filled)", np.arange(0, 3000, 50.0)[np.sort(rng.choice(60, 18, replace=False))], "filled"),
                              ("half filled but never two consecutive traces", np.arange(0, 2000, 100.0), "consecutive")):
    if frag == "consecutive": offs_bad = np.arange(0, 2000, 100.0); lat_nodes = np.arange(0, 2000, 50.0); offs_bad = lat_nodes[::2]   # lattice step is then 100 and fully filled?
    try:
        if frag == "consecutive":     # make the data lattice 50 m with every other node present: step detection gives 100, so force 50
            core.spitz_interpolate(events(offs_bad, "flat"), offs_bad, DT, lattice_step=50.0); check(f"Spitz refuses: {label}", False)
        else:
            core.spitz_interpolate(events(offs_bad, "flat"), offs_bad, DT); check(f"Spitz refuses: {label}", False)
    except ValueError as e:
        check(f"Spitz refuses ({label}) and says why: '{str(e)[:70]}...'", frag in str(e))
lat = core.detect_lattice(np.sort(np.concatenate([37.5 + 50 * np.array([0, 3, 4, 7, 8, 9, 13, 20]), [37.5 + 50 * 9]])))
check("detect_lattice finds the 50 m lattice (and phase) through gaps and a duplicate", lat is not None and abs(lat[0] - 50.0) < 1e-6 and abs((lat[1] - 37.5) % 50) < 1e-6)
check("detect_lattice returns None for jittered offsets", core.detect_lattice(50 * np.arange(0, 40) + np.random.default_rng(1).uniform(-14, 14, 40)) is None)
gS, xS = core.interpolate_gather(mute_dome(nodes_f[keep]), nodes_f[keep], DT, "spitz", fmax=70.0)
check("Spitz through interpolate_gather also respects mutes", np.isfinite(gS).all() and (gS[0, :int(0.04 / DT)] == 0).all())

# ======================================================================= GUI
from PySide6 import QtWidgets
import velocity_picker as vp

def write_segy(path, cdps, offsets, data, shuffle=True):
    rng = np.random.default_rng(2); rows = []
    for c in cdps:
        order = rng.permutation(len(offsets[c])) if shuffle else np.arange(len(offsets[c]))
        for j in order: rows.append((c, int(offsets[c][j]), data[c][j]))
    spec = segyio.spec(); spec.format = 5; spec.samples = np.arange(NT) * DT * 1000; spec.tracecount = len(rows)
    with segyio.create(path, spec) as f:
        f.bin.update(hdt=int(DT * 1e6), hns=NT)
        for k, (c, o, d) in enumerate(rows):
            f.header[k][segyio.TraceField.CDP] = c; f.header[k][segyio.TraceField.offset] = o; f.header[k][segyio.TraceField.TRACE_SEQUENCE_FILE] = k + 1
            f.header[k][segyio.TraceField.TRACE_SAMPLE_COUNT] = NT; f.header[k][segyio.TraceField.TRACE_SAMPLE_INTERVAL] = int(DT * 1e6); f.trace[k] = d.astype(np.float32)

rng = np.random.default_rng(77)
cds = [10, 11, 12, 13, 14]
offs_g = {c: np.sort(rng.choice(np.arange(60, 3000, 5), 30, replace=False)) for c in cds}
data_g = {c: events(offs_g[c], "flat") + 0.1 * rng.standard_normal((30, NT)) for c in cds}
write_segy("ipt_irr.sgy", cds, offs_g, data_g)
app = QtWidgets.QApplication([])
w = vp.VelocityPicker("ipt_irr.sgy", picks_path="ipt_irr.picks.json"); w.show(); w.set_cdp(12); app.processEvents(); w.agc_chk.setChecked(False)
raw = w.gathers
check("default: interpolation off, gather() is the raw data", w.ip_box.currentData() is None and w.interp_params() is None and w.gather(12)[0] is raw[12][0])
check("combo lists Off, MWNI and Spitz", [w.ip_box.itemData(k) for k in range(w.ip_box.count())] == [None, "mwni", "spitz"])
S_off = w.S.copy(); w.add_pick(1.0, 3000.0); picks = [list(p) for p in w.picks[12]]
w.ip_box.setCurrentIndex(1); w._filter_timer.stop(); app.processEvents()
g12, o12 = w.gather(12); ref, xref = core.interpolate_gather(raw[12][0], raw[12][1], w.dt, "mwni", dx=50.0, fmax=60.0, mu=1.0, vmin=None)
check(f"MWNI in the app: {len(raw[12][1])} -> {len(o12)} traces on the 50 m lattice, identical to the core result", np.allclose(o12, xref) and np.allclose(g12, ref, atol=1e-5) and np.allclose(o12 % 50, 0))
im = np.asarray(w.img_raw.image)
check("the display shows one column per interpolated trace (regular lattice)", im.shape[0] == len(o12) and np.allclose(im, g12))
w._recompute_timer.stop(); w._recompute_spectrum()
check("velocity spectrum is computed from the INTERPOLATED data", np.allclose(w.S, core.velocity_spectrum(g12, o12, w.dt, w.t0s, w.vels, "classic", 0.048, 0.30)) and not np.allclose(w.S, S_off))
check("status bar reports the interpolation", "MWNI" in w.status.text() and f"{len(raw[12][1])} -> {len(o12)} traces" in w.status.text() and "50 m grid" in w.status.text())
check("picks are not touched by interpolation", picks == [list(p) for p in w.picks[12]])
w.ip_vmin.setValue(50000); w._filter_timer.stop(); w._apply_filter_change(); gv, _ = w.gather(12)
check("dip limit reaches the algorithm (fan changes the result; 'none' = 0 = no fan)", w.interp_params()[3] == 50000.0 and not np.allclose(gv, g12))
w.ip_vmin.setValue(0); w._filter_timer.stop(); w._apply_filter_change()
check("the 'none' setting maps to no fan again", w.interp_params()[3] is None and np.allclose(w.gather(12)[0], g12, atol=1e-5))

# pipeline order: interpolation -> spatial filter, neighbours now share the offsets exactly
w.sf_box.setCurrentIndex(1); w.sf_ncdp.setValue(3); w.sf_noff.setValue(3); w._filter_timer.stop(); app.processEvents()
blk = {c: w._ip_gather(c) for c in core.neighbor_cdps(w.cdps, 12, 3)}
_, _, Wm = core._cdp_offset_window(blk, 12, 3, 3)
common = set(np.round(blk[11][1], 3)) & set(np.round(blk[12][1], 3)) & set(np.round(blk[13][1], 3))
interior = [i for i, x in enumerate(blk[12][1]) if (x - 50) in common and x in common and (x + 50) in common]
check("after interpolation the neighbouring CDPs share offsets: an interior trace averages exactly 3 CDPs x 3 offsets = 9 traces", len(interior) > 5 and all(Wm[i].sum() == 9 for i in interior))
check("the spatial filter then runs on the interpolated gathers", np.allclose(w.gather(12)[0], core.mean_filter_cdp_offset(blk, 12, 3, 3), atol=1e-5) and "mean 3 CDP x 3 offsets" in w.status.text())
w.sf_box.setCurrentIndex(0)

# Spitz cannot run on irregular offsets: clear message, data unchanged
w.ip_box.setCurrentIndex(2); w._filter_timer.stop(); app.processEvents()
check("Spitz on irregular offsets: says why it was not applied and leaves the gather unchanged",
      "NOT applied" in w.status.text() and "lattice" in w.status.text() and np.array_equal(w.gather(12)[0], raw[12][0]) and np.array_equal(w.gather(12)[1], raw[12][1]))

# export guard
w.ip_box.setCurrentIndex(1); w._filter_timer.stop(); app.processEvents(); w.auto_pick() if not w.picks.get(12) else None
if not w.picks.get(12): w.add_pick(1.0, 3000.0)
w.export_filtered_act.setChecked(True); w.export_nmo_current()
check("exporting interpolated gathers is refused with an explanation, and nothing is written", "cannot be exported" in w.status.text() and not glob.glob("ipt_irr.nmo*"))
w.export_filtered_act.setChecked(False); w.export_nmo_current()
Gx, _ = core.read_gathers("ipt_irr.nmo_cdp12.sgy")
check("with the option unticked the ORIGINAL traces are exported as before", os.path.exists("ipt_irr.nmo_cdp12.sgy") and Gx[12][0].shape[0] == len(raw[12][1]) and "[unfiltered data]" in w.status.text())

# switching it off restores everything; caches follow the parameters
w.ip_box.setCurrentIndex(0); w._filter_timer.stop(); w._recompute_timer.stop(); w._recompute_spectrum(); app.processEvents()
check("Off restores the raw gather, and the display is rebuilt for the raw (irregular) offsets with variable-width traces",
      w.gather(12)[0] is raw[12][0] and np.array_equal(np.asarray(w.img_raw.image), raw[12][0][w._cols]) and len(w._cols) > len(raw[12][1]))
check("...and the original velocity spectrum comes back exactly", np.array_equal(w.S, S_off))

# Spitz that CAN run: a regular 100 m lattice with a few gaps
cdl = [20, 21, 22]; keepn = np.arange(0, 4501, 100.0); offs_l = {c: np.delete(keepn, [7, 20, 33]) for c in cdl}
data_l = {c: events(offs_l[c], "dipping") + 0.02 * rng.standard_normal((len(offs_l[c]), NT)) for c in cdl}
write_segy("ipt_lat.sgy", cdl, offs_l, data_l)
w2 = vp.VelocityPicker("ipt_lat.sgy", picks_path="ipt_lat.picks.json"); w2.show(); w2.set_cdp(21); app.processEvents(); w2.agc_chk.setChecked(False)
w2.ip_box.setCurrentIndex(2); w2._filter_timer.stop(); app.processEvents()
gl, ol = w2.gather(21)
check(f"Spitz on a regular lattice with gaps runs: {len(offs_l[21])} -> {len(ol)} traces at half the spacing ({np.diff(ol)[0]:.0f} m)", abs(np.diff(ol)[0] - 50.0) < 1e-6 and len(ol) == 2 * 46 - 1 and "Spitz" in w2.status.text() and "NOT applied" not in w2.status.text())
tr = events(ol, "dipping"); check(f"...and reconstructs the dipping events (NRMS {nrms(gl, tr):.3f})", nrms(gl, tr) < 0.7)
w.dirty = False; w2.dirty = False
for f in glob.glob("ipt_*"): os.remove(f)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
