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

"""Core NMO / velocity-analysis routines (no GUI, no plotting)."""
import warnings

import numpy as np
import numba as nb
import segyio
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d, binary_opening, gaussian_filter
from scipy.signal import hilbert, butter, sosfiltfilt
import pywt

def _cdp_order(cdp, off, abs_offsets=False):
    """{cdp: trace indices} ordered by offset (signed, or by |offset| when abs_offsets).

    Stable, so duplicate offsets keep file order. read_gathers and the SEG-Y export both use this one
    function, which is what keeps exported traces paired with their own headers.
    """
    key = np.abs(off) if abs_offsets else off
    out = {}
    for c in np.unique(cdp):
        idx = np.where(cdp == c)[0]
        out[int(c)] = idx[np.argsort(key[idx], kind="stable")]
    return out


def read_gathers(path, abs_offsets=False):
    """Return ({cdp: (gather[nx, nt], offsets[nx])}, dt_seconds).

    abs_offsets=True folds a split-spread gather: offsets become |offset| and traces are ordered by it, so
    traces that are neighbours in the array have similar moveout (moveout depends on |offset| only).
    """
    with segyio.open(path, ignore_geometry=True) as f:
        dt = segyio.tools.dt(f) / 1e6
        cdp = f.attributes(segyio.TraceField.CDP)[:]
        off = f.attributes(segyio.TraceField.offset)[:]
        data = f.trace.raw[:]
    out = {}
    for c, idx in _cdp_order(cdp, off, abs_offsets).items():
        o = off[idx].astype(np.float64)
        out[c] = (np.ascontiguousarray(data[idx], dtype=np.float32), np.abs(o) if abs_offsets else o)
    return out, dt


@nb.njit(parallel=True, cache=True)
def semblance(g, offs, dt, t0s, vels, win, stretch):
    """Velocity spectrum S[t0, v] with linear interpolation and stretch mute."""
    nx, nt = g.shape
    S = np.zeros((len(t0s), len(vels)))
    for j in nb.prange(len(vels)):
        v = vels[j]
        for i in range(len(t0s)):
            t0 = t0s[i]
            nvalid = 0
            for ix in range(nx):
                t = np.sqrt(t0 * t0 + (offs[ix] / v) ** 2)
                if (t - t0) / max(t0, 1e-3) <= stretch:
                    nvalid += 1
            if nvalid < 3:
                continue
            num = 0.0
            den = 0.0
            for k in range(-win, win + 1):
                s = 0.0
                e = 0.0
                for ix in range(nx):
                    t = np.sqrt(t0 * t0 + (offs[ix] / v) ** 2)
                    if (t - t0) / max(t0, 1e-3) > stretch:
                        continue
                    fs = t / dt + k
                    i0 = int(np.floor(fs))
                    if i0 < 0 or i0 + 1 >= nt:
                        continue
                    w = fs - i0
                    a = g[ix, i0] * (1 - w) + g[ix, i0 + 1] * w
                    s += a
                    e += a * a
                num += s * s
                den += e
            S[i, j] = num / (nvalid * den + 1e-12)
    return S


@nb.njit(parallel=True, cache=True)
def _semblance_and_amp(g, offs, dt, t0s, vels, win, stretch):
    """Velocity spectrum S[t0, v] and RMS NMO-stacked amplitude A[t0, v] per (t0, v)."""
    nx, nt = g.shape
    S = np.zeros((len(t0s), len(vels)))
    A = np.zeros((len(t0s), len(vels)))
    for j in nb.prange(len(vels)):
        v = vels[j]
        for i in range(len(t0s)):
            t0 = t0s[i]
            nvalid = 0
            for ix in range(nx):
                t = np.sqrt(t0 * t0 + (offs[ix] / v) ** 2)
                if (t - t0) / max(t0, 1e-3) <= stretch:
                    nvalid += 1
            if nvalid < 3:
                continue
            num = 0.0
            den = 0.0
            for k in range(-win, win + 1):
                s = 0.0
                e = 0.0
                for ix in range(nx):
                    t = np.sqrt(t0 * t0 + (offs[ix] / v) ** 2)
                    if (t - t0) / max(t0, 1e-3) > stretch:
                        continue
                    fs = t / dt + k
                    i0 = int(np.floor(fs))
                    if i0 < 0 or i0 + 1 >= nt:
                        continue
                    w = fs - i0
                    a = g[ix, i0] * (1 - w) + g[ix, i0 + 1] * w
                    s += a
                    e += a * a
                num += s * s
                den += e
            S[i, j] = num / (nvalid * den + 1e-12)
            A[i, j] = np.sqrt(num / ((2 * win + 1) * nvalid * nvalid + 1e-12))
    return S, A

@nb.njit(parallel=True, cache=True)
def _abc_semblance_nb(gather, time_axis, offsets, v_trials, half_win, stretch):
    """Numba-accelerated Modified Gram-Schmidt solver for 3-term ABC semblance."""
    nt, nx = gather.shape
    nv = len(v_trials)
    dt = time_axis[1] - time_axis[0]
    out = np.zeros((nt, nv), dtype=np.float64)
    if nt < 2 * half_win + 1 or nx < 3:
        return out

    use_stretch = stretch >= 0.0
    for v_idx in nb.prange(nv):
        v = v_trials[v_idx]
        nmo_s = np.zeros((nt, nx), dtype=np.float64)
        s2_s = np.zeros((nt, nx), dtype=np.float64)
        c2_s = np.zeros((nt, nx), dtype=np.float64)
        val_s = np.zeros((nt, nx), dtype=np.uint8)

        for i in range(nt):
            t0 = time_axis[i]
            for j in range(nx):
                x = offsets[j]
                t = np.sqrt(t0 * t0 + (x * x) / (v * v))
                if use_stretch and (t - t0) / max(t0, 1e-3) > stretch:
                    continue
                idx = int(t / dt)
                if idx < nt:
                    st = x / (v * t) if t > 0.0 else 0.0
                    if st > 0.766:
                        st = 0.766
                    elif st < -0.766:
                        st = -0.766
                    s2 = st * st
                    t2 = s2 / (1.0 - s2) if s2 < 1.0 else 0.0
                    nmo_s[i, j] = gather[idx, j]
                    s2_s[i, j] = s2
                    c2_s[i, j] = s2 * t2
                    val_s[i, j] = 1

        for i in range(half_win, nt - half_win):
            ws = i - half_win
            we = i + half_win + 1

            M = 0
            sum_s = 0.0
            sum_c = 0.0
            sum_d = 0.0
            ed = 0.0
            for ti in range(ws, we):
                for j in range(nx):
                    if use_stretch and val_s[ti, j] == 0:
                        continue
                    M += 1
                    d = nmo_s[ti, j]
                    sum_s += s2_s[ti, j]
                    sum_c += c2_s[ti, j]
                    sum_d += d
                    ed += d * d
            if M < 3 or ed <= 1e-12:
                continue

            inv_sqrt_M = 1.0 / np.sqrt(float(M))
            ms = sum_s / M
            mc = sum_c / M
            p0 = sum_d * inv_sqrt_M

            n1_sq = 0.0
            sc = 0.0
            d1 = 0.0
            for ti in range(ws, we):
                for j in range(nx):
                    if use_stretch and val_s[ti, j] == 0:
                        continue
                    v1 = s2_s[ti, j] - ms
                    v2 = c2_s[ti, j] - mc
                    n1_sq += v1 * v1
                    sc += v1 * v2
                    d1 += v1 * nmo_s[ti, j]

            e_pred = p0 * p0
            proj_12 = 0.0
            inv_n1 = 0.0
            if n1_sq > 1e-24 * M:
                inv_n1 = 1.0 / np.sqrt(n1_sq)
                p1 = d1 * inv_n1
                e_pred += p1 * p1
                proj_12 = sc * inv_n1

            n2_sq = 0.0
            d2 = 0.0
            for ti in range(ws, we):
                for j in range(nx):
                    if use_stretch and val_s[ti, j] == 0:
                        continue
                    v1 = s2_s[ti, j] - ms
                    v2p = (c2_s[ti, j] - mc) - proj_12 * (v1 * inv_n1)
                    n2_sq += v2p * v2p
                    d2 += v2p * nmo_s[ti, j]

            if n2_sq > 1e-24 * M:
                p2 = d2 / np.sqrt(n2_sq)
                e_pred += p2 * p2

            val = e_pred / ed
            if val < 0.0:
                val = 0.0
            elif val > 1.0:
                val = 1.0
            out[i, v_idx] = val

    return out


def compute_abc_semblance_panel(
    gather,
    time_axis,
    offsets,
    v_min=1500,
    v_max=4000,
    dv=25,
    win_len=0.030,
    velocities=None,
    stretch=None,
):
    """
    Computes a Three-Term (ABC) Semblance velocity scanning panel.
    Dynamically models the complete Aki-Richards parameter profile
    (A + B*sin^2(theta) + C*sin^2(theta)*tan^2(theta)) internally for every trial velocity.

    gather : (n_samples, n_offsets) array
    """
    g = np.asarray(gather, dtype=np.float64)
    time_axis = np.asarray(time_axis, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    dt = time_axis[1] - time_axis[0]
    half_win = max(1, int((win_len / 2.0) / dt))
    v_trials = (
        np.arange(v_min, v_max + dv, dv, dtype=np.float64)
        if velocities is None
        else np.asarray(velocities, dtype=np.float64)
    )
    scale = float(np.sqrt(np.mean(g * g)))
    if scale == 0.0:
        return np.zeros((len(time_axis), len(v_trials)), dtype=np.float64), v_trials
    g_norm = np.ascontiguousarray(g / scale)
    st = -1.0 if stretch is None else float(stretch)
    abc_panel = _abc_semblance_nb(g_norm, time_axis, offsets, v_trials, half_win, st)
    return abc_panel, v_trials

def pick_peaks(S, t0s, vels, thresh=0.35, tmin=0.25, min_sep=0.15):
    """Greedy peak picking of a velocity spectrum -> [(t0, v, semblance)].

    For RGB spectra (n_t0, n_vel, 3), collapses the 3 bands via RMS before picking.
    """
    S_scan = np.sqrt(np.mean(S * S, axis=-1)) if S.ndim == 3 else S
    cand = []
    for i in range(1, len(t0s) - 1):
        if t0s[i] < tmin:
            continue
        j = int(np.argmax(S_scan[i]))
        if S_scan[i, j] >= thresh and S_scan[i, j] >= S_scan[i - 1, j] and S_scan[i, j] >= S_scan[i + 1, j]:
            cand.append((S_scan[i, j], t0s[i], vels[j]))
    cand.sort(reverse=True)
    picks = []
    for s, t, v in cand:
        if all(abs(t - pt) > min_sep for pt, _, _ in picks):
            picks.append((t, v, s))
    return sorted(picks)


def pick_peaks1(S, t0s, vels, thresh=0.35, tmin=0.25, min_sep=0.15):
    """Greedy peak picking of a velocity spectrum -> [(t0, v, semblance)]."""
    cand = []
    for i in range(1, len(t0s) - 1):
        if t0s[i] < tmin:
            continue
        j = int(np.argmax(S[i]))
        if S[i, j] >= thresh and S[i, j] >= S[i - 1, j] and S[i, j] >= S[i + 1, j]:
            cand.append((S[i, j], t0s[i], vels[j]))
    cand.sort(reverse=True)
    picks = []
    for s, t, v in cand:
        if all(abs(t - pt) > min_sep for pt, _, _ in picks):
            picks.append((t, v, s))
    return sorted(picks)


def interval_velocities(t, v):
    """Dix interval velocities. Returns list of (t_top, t_bot, vint or nan)."""
    out = []
    for k in range(len(t)):
        if k == 0:
            out.append((0.0, t[0], v[0]))
            continue
        num = v[k] ** 2 * t[k] - v[k - 1] ** 2 * t[k - 1]
        dt = t[k] - t[k - 1]
        vi = np.sqrt(num / dt) if (num > 0 and dt > 0) else np.nan
        out.append((t[k - 1], t[k], vi))
    return out


def dix_qc(picks, vmin=1400.0):
    """Drop picks whose Dix interval velocity is imaginary or too low."""
    good = []
    for t, v, s in picks:
        if not good:
            good.append((t, v, s))
            continue
        tp, vp, _ = good[-1]
        num = v**2 * t - vp**2 * tp
        if num > 0 and np.sqrt(num / (t - tp)) >= vmin:
            good.append((t, v, s))
    return good


def nmo(g, offs, dt, t_pick, v_pick, stretch=0.3):
    """NMO-correct a gather with v(t0) interpolated linearly from picks."""
    nx, nt = g.shape
    if len(t_pick) == 0:
        return g.copy()
    t0 = np.arange(nt) * dt
    v = np.interp(t0, t_pick, v_pick)          # constant outside the pick range
    out = np.zeros_like(g)
    for ix in range(nx):
        t = np.sqrt(t0**2 + (offs[ix] / v) ** 2)
        ok = (t - t0) / np.maximum(t0, 1e-3) <= stretch
        out[ix] = np.where(ok, np.interp(t, t0, g[ix], right=0.0), 0.0)
    return out


AGC_METHODS = {"rms": "RMS", "mean": "Mean |a|"}


def agc(g, dt, window_s=0.5, floor=1e-3, method="rms"):
    """Automatic gain control for DISPLAY ONLY (do not feed the result to semblance, NMO or exports).

    Each sample is divided by a sliding-window amplitude measure of its own trace (centred window of
    `window_s` seconds), so weak late events become visible next to strong early ones:
      method="rms"  : the root-mean-square amplitude in the window (default). Emphasises strong events.
      method="mean" : the MEAN ABSOLUTE amplitude, mean(|a|), in the window. Less dominated by isolated large
                      values; for Gaussian noise it is about 0.8 x the RMS. (A signed mean would be ~0.)
    Scaling is positive, so polarity and waveform shape are preserved. `floor` (a fraction of the trace's
    overall level) stops dead or zeroed zones from being amplified, which caps the gain at 1/floor (60 dB);
    all-zero samples stay exactly zero.
    g : (..., n_samples) array, time on the last axis.   Returns an array of the same shape and dtype.
    """
    if method not in AGC_METHODS:
        raise ValueError(f"unknown AGC method {method!r}; choose from {list(AGC_METHODS)}")
    a = np.asarray(g)
    x = a.astype(np.float64)
    n = min(max(3, int(round(window_s / dt))), x.shape[-1])
    # running-sum filters can return tiny NEGATIVE values from rounding right after very strong samples;
    # clamp before use (a NaN here would silently leave those samples unscaled)
    if method == "rms":
        level = np.sqrt(np.maximum(uniform_filter1d(x * x, size=n, axis=-1, mode="nearest"), 0.0))
        overall = np.sqrt((x * x).mean(axis=-1, keepdims=True))
    else:
        level = np.maximum(uniform_filter1d(np.abs(x), size=n, axis=-1, mode="nearest"), 0.0)
        overall = np.abs(x).mean(axis=-1, keepdims=True)
    den = np.maximum(level, floor * overall)
    den = np.where(den > 0, den, 1.0)                    # an all-zero trace stays zero
    return (x / den).astype(a.dtype if a.dtype.kind == "f" else np.float32)


def bandpass(g, dt, f_low, f_high, order=4, keep_zeros=True, min_zero_run=8):
    """Zero-phase Butterworth band-pass along the last (time) axis.

    f_low / f_high : corner frequencies in Hz. f_low <= 0 (or None) gives a low-pass only;
                     f_high >= Nyquist (or None) gives a high-pass only; both open returns a copy.
    order : Butterworth order. The filter is run forward and backward (zero phase, so events do not
            shift in time), which squares the response: the corner frequencies are at -6 dB and the
            roll-off is roughly 12*order dB per octave or steeper (measured, order 4: -70 dB one octave
            above a 60 Hz high cut).
    keep_zeros : samples inside runs of >= min_zero_run exact zeros in the input (mutes, dead zones)
            stay exactly zero, so filter ringing does not leak into muted areas.
    Returns an array of the same shape and dtype (float32 for non-float input).
    """
    a = np.asarray(g)
    out_dtype = a.dtype if a.dtype.kind == "f" else np.float32
    x = a.astype(np.float64)
    nyq = 0.5 / dt
    lo = f_low if (f_low is not None and f_low > 0) else None
    hi = f_high if (f_high is not None and f_high < nyq) else None
    if lo is not None and lo >= nyq:
        raise ValueError(f"low cut {lo} Hz must be below Nyquist ({nyq:.1f} Hz)")
    if hi is not None and hi <= 0:
        raise ValueError(f"high cut must be positive, got {hi} Hz")
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError(f"low cut ({lo} Hz) must be below high cut ({hi} Hz)")
    if lo is None and hi is None:
        return a.astype(out_dtype, copy=True)
    if lo is not None and hi is not None:
        sos = butter(order, [lo, hi], btype="bandpass", fs=1.0 / dt, output="sos")
    elif lo is not None:
        sos = butter(order, lo, btype="highpass", fs=1.0 / dt, output="sos")
    else:
        sos = butter(order, hi, btype="lowpass", fs=1.0 / dt, output="sos")
    y = sosfiltfilt(sos, x, axis=-1)
    if keep_zeros:
        z = (x == 0)
        if z.any():
            run = np.ones((1,) * (x.ndim - 1) + (min_zero_run,), dtype=bool)
            y[binary_opening(z, structure=run)] = 0.0         # only long runs: isolated zeros are data
    return y.astype(out_dtype)


def neighbor_cdps(cdps, cdp, n_cdp, max_gap=2.0):
    """CDPs used in the window around `cdp`: its (n_cdp - 1) / 2 neighbours on each side in the sorted list of
    available gathers, but only those within max_gap x k CDP numbers (k = neighbours per side). So one missing CDP
    number is tolerated (e.g. 280, 282), while a jump across a gap in the line (369 -> 377, or 383 -> 563) is NOT
    treated as adjacency."""
    cdps = sorted(cdps)
    i = cdps.index(cdp)
    k = (int(n_cdp) - 1) // 2
    lim = max_gap * k
    return [c for c in cdps[max(0, i - k): i + k + 1] if abs(c - cdp) <= lim]


def _cdp_offset_window(gathers, cdp, n_cdp, n_off, max_cdp_gap=2.0):
    """Shared window definition for the CDP-offset spatial filters.

    Returns (g0, D, W): the centre gather, all candidate traces D[ntot, nt] (float64) of the n_cdp adjacent
    CDPs (see neighbor_cdps: adjacent in the sorted list AND within max_cdp_gap x k CDP numbers), and the boolean window matrix W[nx, ntot]:
    W[i, j] is True when candidate trace j lies within reach of centre trace i. Reach in offset is a DISTANCE:
    half-width = (n_off - 1) / 2 x the median offset spacing of the centre gather. Irregular spacing,
    duplicate offsets and neighbouring CDPs whose offsets sit on a different grid are therefore handled by
    what is actually within reach, not by trace index. With n_off == 1 a gather's own traces are never
    averaged together (CDP-only mixing).
    """
    if n_cdp < 1 or n_off < 1:
        raise ValueError("window sizes must be >= 1")
    if cdp not in gathers:
        raise KeyError(cdp)
    g0, o0 = gathers[cdp]
    block = neighbor_cdps(gathers, cdp, n_cdp, max_cdp_gap)
    D, O, start = [], [], 0
    for c in block:
        gc, oc = gathers[c]
        if c == cdp:
            start = sum(len(x) for x in O)
        D.append(np.asarray(gc, dtype=np.float64))
        O.append(np.asarray(oc, dtype=np.float64))
    D, O = np.vstack(D), np.concatenate(O)
    o0 = np.asarray(o0, dtype=np.float64)
    d = np.diff(np.sort(o0))
    d = d[d > 0]
    spacing = float(np.median(d)) if len(d) else 0.0
    hw = (int(n_off) - 1) / 2.0 * spacing
    W = np.abs(o0[:, None] - O[None, :]) <= hw + 1e-3 * hw + 1e-6
    if n_off == 1:
        W[:, start:start + len(o0)] = False
        W[np.arange(len(o0)), start + np.arange(len(o0))] = True
    return np.asarray(g0), D, W


def _finish_spatial(out, g0, keep_zeros, min_zero_run):
    if keep_zeros:
        z = (g0 == 0)
        if z.any():
            out[binary_opening(z, structure=np.ones((1, min_zero_run), dtype=bool))] = 0.0
    return out.astype(g0.dtype if g0.dtype.kind == "f" else np.float32)


def window_half_width(gathers, cdp, n_off):
    """Half-width in metres of the offset window used by the spatial filters for this gather."""
    d = np.diff(np.sort(np.asarray(gathers[cdp][1], dtype=np.float64)))
    d = d[d > 0]
    return (int(n_off) - 1) / 2.0 * (float(np.median(d)) if len(d) else 0.0)


def mean_filter_cdp_offset(gathers, cdp, n_cdp=3, n_off=3, keep_zeros=True, min_zero_run=8, max_cdp_gap=2.0):
    """2D moving-average (mean) filter in the CDP-offset domain, returned for one CDP.

    Every output trace is the mean of the traces inside its window (see _cdp_offset_window). Windows are
    normalised by the traces actually available, so edges are not diluted by zero padding. The mean is
    ZERO-AWARE: exact zeros (mutes, dead zones) are not counted as data, so amplitudes beside a mute are
    not diluted; with keep_zeros the centre trace's own runs of >= min_zero_run zeros stay zero.
    n_cdp = n_off = 1 returns the input unchanged. Amplitudes are averaged, not summed, so coherent events
    keep their amplitude while random noise drops by about 1/sqrt(number of traces averaged).

    gathers : {cdp: (g[nx, nt], offs[nx])}   (only the neighbourhood of `cdp` is needed)
    Caution: this smears anything that is not flat across the window. Use it on NMO-corrected (flat)
    gathers, or with small windows; offset smoothing also flattens AVO trends.
    """
    if n_cdp == 1 and n_off == 1:
        if cdp not in gathers:
            raise KeyError(cdp)
        return np.array(gathers[cdp][0], copy=True)
    g0, D, W = _cdp_offset_window(gathers, cdp, n_cdp, n_off, max_cdp_gap)
    Wf = W.astype(np.float64)
    num, den = Wf @ D, Wf @ (D != 0).astype(np.float64)
    out = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return _finish_spatial(out, g0, keep_zeros, min_zero_run)


def median_filter_cdp_offset(gathers, cdp, n_cdp=3, n_off=3, keep_zeros=True, min_zero_run=8, max_cdp_gap=2.0):
    """2D median filter in the CDP-offset domain, returned for one CDP.

    Same window, zero handling and conventions as mean_filter_cdp_offset, but each output sample is the
    MEDIAN of the (non-zero) samples of the traces in the window (even counts: mean of the two middle
    values). It is robust to spikes and bad traces, which a mean smears into its neighbours, at the cost
    of removing slightly less Gaussian noise (about 64 % noise-variance efficiency versus the mean).
    """
    if n_cdp == 1 and n_off == 1:
        if cdp not in gathers:
            raise KeyError(cdp)
        return np.array(gathers[cdp][0], copy=True)
    g0, D, W = _cdp_offset_window(gathers, cdp, n_cdp, n_off, max_cdp_gap)
    out = np.zeros(g0.shape, dtype=np.float64)
    Dn = np.where(D != 0, D, np.nan)                       # exact zeros are not data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # all-NaN slices (all neighbours muted) -> 0
        for i in range(W.shape[0]):
            out[i] = np.nan_to_num(np.nanmedian(Dn[W[i]], axis=0), nan=0.0)
    return _finish_spatial(out, g0, keep_zeros, min_zero_run)


SPATIAL_FILTERS = {
    "mean": "Mean (average)",
    "median": "Median",
}


def spatial_filter(gathers, cdp, method, n_cdp=3, n_off=3, **kw):
    """CDP-offset spatial filter selected by name (key of SPATIAL_FILTERS)."""
    if method == "mean":
        return mean_filter_cdp_offset(gathers, cdp, n_cdp, n_off, **kw)
    if method == "median":
        return median_filter_cdp_offset(gathers, cdp, n_cdp, n_off, **kw)
    raise ValueError(f"unknown spatial filter {method!r}; choose from {list(SPATIAL_FILTERS)}")


def display_columns(offs, max_cols=900):
    """Map traces to image columns so each trace is drawn at its TRUE offset, with a width reaching half way to its
    neighbours (variable-width traces). Returns (idx, x_left, step): image column j shows trace idx[j]; column j
    spans [x_left + j*step, x_left + (j+1)*step]. Uniformly spaced offsets give idx = arange(nx) (one column per
    trace, exactly as before). With duplicate offsets only the first trace is drawn."""
    o = np.asarray(offs, dtype=np.float64)
    nx = len(o)
    if nx < 2:
        return np.arange(nx), (o[0] - 0.5 if nx else -0.5), 1.0
    d = np.diff(o)
    pos = d[d > 0]
    if len(pos) == len(d) and np.allclose(d, np.median(d), rtol=0.02):
        step = float(np.median(d))
        return np.arange(nx), float(o[0] - step / 2), step
    span = float(o[-1] - o[0])
    step = float(pos.min()) if len(pos) else 1.0
    step = max(step, span / max_cols, 1e-9)
    ncols = int(np.ceil(span / step)) + 1
    centers = o[0] + step * np.arange(ncols)
    idx = np.abs(centers[:, None] - o[None, :]).argmin(axis=1)
    return idx, float(o[0] - step / 2), step


def negative_offset_count(path):
    """Number of traces with a negative offset header in a SEG-Y file."""
    with segyio.open(path, ignore_geometry=True) as f:
        return int((f.attributes(segyio.TraceField.offset)[:] < 0).sum())


# =====================================================================================
#  Offset interpolation / regularisation: MWNI and Spitz f-x prediction
# =====================================================================================
INTERPOLATORS = {
    "mwni": "MWNI (min. weighted norm)",
    "spitz": "Spitz f-x prediction",
}


def mwni_interpolate(g, offs, dt, x_out, dx_model=None, fmax=70.0, n_iter=6, mu=1.0, eps=1e-3, chunk=48, vmin=None):
    """Minimum Weighted Norm Interpolation (Liu & Sacchi) along offset, for irregularly sampled traces.

    For each frequency the traces are modelled as a sum of plane waves on a regular wavenumber grid,
    d(x_j) = sum_m a_m exp(2 pi i k_m x_j). The model is the weighted minimum-norm solution
        a = W F^H (F W F^H + mu I)^-1 d ,
    with W re-estimated from the previous model (W = |a| + eps, iteratively re-weighted, which promotes a
    sparse wavenumber spectrum). The traces at `x_out` are then synthesised from a. Irregular positions,
    gaps and duplicate offsets are handled directly (no snapping to a grid). Only frequencies up to `fmax`
    are reconstructed; above it the output is zero, so apply it to band-limited data.

    g : (nx, nt) real traces     offs : (nx,) offsets in metres, any order      x_out : (nout,) output offsets
    dx_model : spacing of the model's wavenumber grid (default: median spacing of x_out)
    n_iter : number of re-weighting iterations (fewer leaves even flat events noticeably less accurate).
    vmin : if given (m/s), the model may only use wavenumbers |k| <= f / vmin (a dip fan: no event with an apparent
         velocity below vmin). This stabilises the fit and keeps noise from being fitted with steep, aliased dips.
    mu : damping relative to the mean diagonal of F W F^H. It is what keeps noise from being amplified: on noisy
         synthetic data mu = 1e-3 amplified the noise 1.7x while mu = 1 reduces it (gain 0.41) at about 3 % signal
         bias on clean flat events. Lower it (0.01-0.1) for very clean data.
    Returns (nout, nt) float32.

    Practical note (validated by hold-out on real gathers): real events are never exactly sparse in wavenumber,
    and without a dip fan the fit is poor. On NMO-corrected (nearly flat) gathers a tight fan (vmin about 3e4-1e5)
    gave results equal to or slightly better than linear interpolation; on uncorrected (hyperbolic) gathers a tight
    fan would destroy the moveout, so the default is no fan.
    """
    g = np.asarray(g, dtype=np.float64)
    offs = np.asarray(offs, dtype=np.float64)
    x_out = np.asarray(x_out, dtype=np.float64)
    nx, nt = g.shape
    if dx_model is None:
        d = np.diff(np.sort(x_out))
        d = d[d > 0]
        dx_model = float(np.median(d)) if len(d) else 1.0
    x0 = min(offs.min(), x_out.min())
    span = max(offs.max(), x_out.max()) - x0
    K = 2 * (int(np.ceil(span / dx_model)) + 1)                      # 2x padded to limit wrap-around
    k = (np.arange(K) - K // 2) / (K * dx_model)                      # cycles per metre
    F = np.exp(2j * np.pi * np.outer(offs - x0, k))                   # (nx, K)
    Fo = np.exp(2j * np.pi * np.outer(x_out - x0, k))                 # (nout, K)
    FH, Fc = F.conj().T, F.conj()
    D = np.fft.rfft(g, axis=1)
    nf = D.shape[1]
    nfm = min(nf, int(np.floor(fmax * nt * dt)) + 1)
    out = np.zeros((len(x_out), nf), dtype=np.complex128)
    eye = np.eye(nx)
    for a in range(0, nfm, chunk):
        b = min(nfm, a + chunk)
        d = D[:, a:b].T                                               # (c, nx)
        if vmin:
            fhz = (np.arange(a, b) / (nt * dt))[:, None]
            fan = (np.abs(k)[None, :] <= fhz / vmin + 1.5 / (K * dx_model)).astype(np.float64)   # (c, K), always includes k = 0
        else:
            fan = np.ones((b - a, K))
        W = fan.copy()
        for it in range(n_iter):
            A = (F[None, :, :] * W[:, None, :]) @ FH                   # (c, nx, nx) = F W F^H
            tr = np.real(np.trace(A, axis1=1, axis2=2)) / nx
            A = A + (mu * tr + 1e-30)[:, None, None] * eye
            y = np.linalg.solve(A, d[:, :, None])[:, :, 0]            # (c, nx)
            m = W * (y @ Fc)                                          # (c, K) = W F^H y
            if it < n_iter - 1:
                am = np.abs(m)
                W = (am + eps * am.max(axis=1, keepdims=True) + 1e-30) * fan
                W = W / W.max(axis=1, keepdims=True)
        out[:, a:b] = (m @ Fo.T).T
    return np.fft.irfft(out, n=nt, axis=1).astype(np.float32)


def detect_lattice(offs, tol_frac=0.1, max_dev_frac=0.02):
    """Largest regular step s (and phase) such that (almost) all offsets lie within tol_frac*s of x0 + n*s.
    Returns (step, phase, max_deviation_m) or None. Candidates come from the observed spacings."""
    o = np.sort(np.asarray(offs, dtype=np.float64))
    d = np.diff(o)
    d = d[d > 1e-6]
    if len(d) == 0:
        return None
    cands = set()
    for v in np.unique(np.round(d, 1)):
        for div in (1, 2, 3, 4):
            if v / div >= 0.5:
                cands.add(round(v / div, 1))
    best = None
    for s in sorted(cands, reverse=True):
        ph = np.angle(np.mean(np.exp(2j * np.pi * (o % s) / s))) / (2 * np.pi) * s
        dev = np.abs(((o - ph + s / 2) % s) - s / 2)
        if (dev <= tol_frac * s).mean() >= 1.0 - max_dev_frac:
            best = (float(s), float(ph), float(dev.max()))
            break
    return best


def spitz_interpolate(g, offs, dt, lattice_step=None, fmax=70.0, order=3, smooth=2, damp=1e-3,
                      weak=0.02, tol_frac=0.1, min_fill=0.5):
    """Spitz-type f-x prediction filter interpolation onto a lattice of HALF the data step.

    The traces must lie on a regular lattice (offsets within tol_frac of x0 + n*step), with gaps allowed.
    For each frequency a complex prediction-error filter (PEF) is estimated by least squares, forward and
    backward, from windows of order+1 CONSECUTIVE traces. Spitz's key step: the PEF that predicts the
    half-spaced lattice at frequency w equals the PEF estimated on the original lattice at w/2, where the
    data are not spatially aliased; so aliased linear events can be interpolated. Where the data have too
    little energy at w/2 (below `weak` of the band maximum) a linear-interpolation PEF [1, -1] is used.
    The unknown traces (the in-between ones and any gaps) are then the minimum-prediction-error fill.

    Raises ValueError (with the reason) when the geometry does not allow it: offsets off the lattice, fewer than
    `min_fill` of the lattice nodes between the first and last trace filled (a prediction filter cannot fill a
    lattice that is mostly empty), or too few windows of consecutive traces. Returns (g_out [Nf, nt] float32, x_out [Nf]) on the fine lattice.
    """
    g = np.asarray(g, dtype=np.float64)
    offs = np.asarray(offs, dtype=np.float64)
    if lattice_step is None:
        lat = detect_lattice(offs, tol_frac=tol_frac)
        if lat is None:
            raise ValueError("offsets are not on a regular lattice (no step fits them within %.0f%% of the step); use MWNI" % (100 * tol_frac))
        step, phase, _ = lat
    else:
        step = float(lattice_step)
        phase = float(np.angle(np.mean(np.exp(2j * np.pi * (offs % step) / step))) / (2 * np.pi) * step)
    n = np.round((offs - phase) / step).astype(int)
    dev = np.abs(offs - (phase + n * step)).max()
    if dev > tol_frac * step:
        raise ValueError("offsets deviate up to %.1f m from the %.1f m lattice (more than %.0f%% of the step); use MWNI" % (dev, step, 100 * tol_frac))
    nt = g.shape[1]
    n0 = n.min()
    Nc = n.max() - n0 + 1
    C = np.zeros((Nc, nt))
    cnt = np.zeros(Nc)
    for j, nj in enumerate(n - n0):
        C[nj] += g[j]
        cnt[nj] += 1
    avail = cnt > 0
    fill = float(avail.mean())
    if fill < min_fill:
        raise ValueError("only %.0f%% of the %.1f m lattice nodes between the first and last trace are filled (at least %.0f%% "
                         "needed); a prediction filter cannot fill a lattice that is mostly empty; use MWNI" % (100 * fill, step, 100 * min_fill))
    C[avail] /= cnt[avail][:, None]
    p = int(order)
    while p >= 1:
        starts = [i for i in range(Nc - p) if avail[i:i + p + 1].all()]
        if len(starts) >= max(2, p):
            break
        p -= 1
    if p < 1 or len(starts) < 2:
        raise ValueError("only %d window(s) of consecutive traces on the %.1f m lattice (%d of %d nodes filled); Spitz needs "
                         "consecutive traces; use MWNI" % (len(starts) if p >= 1 else 0, step, int(avail.sum()), Nc))
    D = np.fft.rfft(C, axis=1)
    nf = D.shape[1]
    nfm = min(nf, int(np.floor(fmax * nt * (dt))) + 1)
    energy = (np.abs(D[avail]) ** 2).mean(axis=0)
    emax = energy[:nfm].max() + 1e-30
    Nf = 2 * Nc - 1
    S = np.zeros((Nf, nf), dtype=np.complex128)
    known = np.zeros(Nf, dtype=bool)
    known[0::2] = avail
    starts = np.array(starts)

    def pef_at(i):
        """least-squares forward+backward PEF h[1..p] from the coarse data around bin i"""
        lo, hi = max(0, i - smooth), min(nf, i + smooth + 1)
        R = np.zeros((p, p), dtype=np.complex128)
        r = np.zeros(p, dtype=np.complex128)
        for b in range(lo, hi):
            col = D[:, b]
            for st in starts:
                w = col[st:st + p + 1]
                xf = w[:p][::-1]                       # s_{n+p-1} .. s_n, predicts s_{n+p}
                yf = w[p]
                xb = np.conj(w[1:])                    # conj(s_{n+1}) .. conj(s_{n+p}), predicts conj(s_n)
                yb = np.conj(w[0])
                R += np.outer(xf.conj(), xf) + np.outer(xb.conj(), xb)
                r += xf.conj() * (-yf) + xb.conj() * (-yb)
        R += damp * (np.trace(R).real / p + 1e-30) * np.eye(p)
        return np.linalg.solve(R, r)

    for j in range(nfm):
        i = min(nf - 1, (j + 1) // 2)                    # PEF from the data at about half the frequency
        if energy[i] < weak * emax:
            h = np.array([1.0, -1.0], dtype=np.complex128)           # linear-interpolation fallback
        else:
            h = np.concatenate([[1.0], pef_at(i)])
        q = len(h) - 1
        s = np.zeros(Nf, dtype=np.complex128)
        s[0::2][avail] = D[avail, j]
        unk = np.where(~known)[0]
        rows_f = np.arange(q, Nf)                                     # forward errors e_m = sum_k h_k s_{m-k}
        Hf = np.zeros((len(rows_f), Nf), dtype=np.complex128)
        for k in range(q + 1):
            Hf[np.arange(len(rows_f)), rows_f - k] = h[k]
        rows_b = np.arange(0, Nf - q)                                 # backward errors e_m = sum_k conj(h_k) s_{m+k}
        Hb = np.zeros((len(rows_b), Nf), dtype=np.complex128)
        for k in range(q + 1):
            Hb[np.arange(len(rows_b)), rows_b + k] = np.conj(h[k])
        H = np.vstack([Hf, Hb])
        Hu, Hk = H[:, unk], H[:, known]
        A = Hu.conj().T @ Hu + 1e-9 * np.eye(len(unk))
        rhs = -Hu.conj().T @ (Hk @ s[known])
        s[unk] = np.linalg.solve(A, rhs)
        S[:, j] = s
    out = np.fft.irfft(S, n=nt, axis=1).astype(np.float32)
    x_out = phase + (n0 + 0.5 * np.arange(Nf)) * step
    return out, x_out


def regular_nodes(offs, dx):
    """Multiples of dx that lie inside [min(offs), max(offs)] (so no extrapolation)."""
    o = np.asarray(offs, dtype=np.float64)
    a, b = int(np.ceil(o.min() / dx - 1e-9)), int(np.floor(o.max() / dx + 1e-9))
    return dx * np.arange(a, b + 1)


def _mute_limits(g):
    """first / last non-zero sample index of every trace (nt / -1 for an all-zero trace)"""
    nz = g != 0
    first = np.where(nz.any(axis=1), nz.argmax(axis=1), g.shape[1])
    last = np.where(nz.any(axis=1), g.shape[1] - 1 - nz[:, ::-1].argmax(axis=1), -1)
    return first.astype(float), last.astype(float)


def interpolate_gather(g, offs, dt, method="mwni", dx=50.0, fmax=70.0, **kw):
    """Fill / regularise one gather along offset. Returns (g_out [nout, nt] float32, x_out [nout]).

    method "mwni": output nodes are the multiples of `dx` inside the gather's offset range (so every CDP of a
                   line lands on the same lattice and nothing is extrapolated).
    method "spitz": output is the half-spaced lattice of the data's own regular lattice (see spitz_interpolate);
                   `dx` is ignored. Raises ValueError if the geometry does not allow it.
    Mutes are respected: a muted (all-zero) head or tail is carried to the new traces by interpolating the first /
    last non-zero sample along offset, and everything before / after it is set to exactly zero.
    """
    g = np.asarray(g, dtype=np.float64)
    offs = np.asarray(offs, dtype=np.float64)
    if method == "mwni":
        x_out = regular_nodes(offs, dx)
        out = mwni_interpolate(g, offs, dt, x_out, dx_model=dx, fmax=fmax, **kw)
    elif method == "spitz":
        out, x_out = spitz_interpolate(g, offs, dt, fmax=fmax, **kw)
    else:
        raise ValueError(f"unknown interpolation method {method!r}; choose from {list(INTERPOLATORS)}")
    nt = g.shape[1]
    first, last = _mute_limits(g)
    o_sorted = np.argsort(offs, kind="stable")
    live = last[o_sorted] >= 0
    if live.any():
        xs = offs[o_sorted][live]
        ux, inv = np.unique(xs, return_inverse=True)                 # average duplicates
        f_u = np.bincount(inv, weights=first[o_sorted][live]) / np.bincount(inv)
        l_u = np.bincount(inv, weights=last[o_sorted][live]) / np.bincount(inv)
        f_out = np.round(np.interp(x_out, ux, f_u)).astype(int)
        l_out = np.round(np.interp(x_out, ux, l_u)).astype(int)
        t_idx = np.arange(nt)[None, :]
        out = np.where((t_idx >= f_out[:, None]) & (t_idx <= l_out[:, None]), out, 0.0).astype(np.float32)
    return out, np.asarray(x_out, dtype=np.float64)


def moveout_curves(t_pick, v_pick, offs):
    """Hyperbolas for each pick as one NaN-separated polyline (x=offset, y=time)."""
    xs, ys = [], []
    for t0, v in zip(t_pick, v_pick):
        xs.append(offs)
        ys.append(np.sqrt(t0**2 + (offs / v) ** 2))
        xs.append([np.nan])
        ys.append([np.nan])
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs), np.concatenate(ys)


def velocity_field(picks_by_cdp, all_cdps, tgrid):
    """Interpolate picks in time (per CDP) then laterally between picked CDPs.

    Returns array (len(all_cdps), len(tgrid)).
    """
    pc = sorted(c for c, p in picks_by_cdp.items() if len(p) > 0)
    if not pc:
        return np.zeros((len(all_cdps), len(tgrid)))
    vt = np.array([np.interp(tgrid, [p[0] for p in picks_by_cdp[c]],
                             [p[1] for p in picks_by_cdp[c]]) for c in pc])
    field = np.zeros((len(all_cdps), len(tgrid)))
    for it in range(len(tgrid)):
        field[:, it] = np.interp(all_cdps, pc, vt[:, it])
    return field


# =====================================================================================
#  Alternative semblance implementations
# =====================================================================================
def nmo_correct_gather(gather, t, offsets, v_trial, stretch_mute=0.45):
    n_offsets, n_samples = gather.shape
    nmo_gather = np.zeros_like(gather)

    for i, x in enumerate(offsets):
        t_hyper = np.sqrt(t**2 + (x / v_trial) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            stretch = np.where(t > 0, (t_hyper - t) / t, np.inf)

        interp_fn = interp1d(
            t, gather[i], kind="linear", bounds_error=False, fill_value=0.0
        )
        corrected = interp_fn(t_hyper)
        corrected[stretch > stretch_mute] = 0.0
        nmo_gather[i] = corrected

    return nmo_gather


def compute_semblance(
    gather, t, offsets, velocities, win_samples=15, use_envelope=True, stretch_mute=0.45,dt=0.004):
    """Computes standard or demeaned complex-envelope semblance."""
    n_offsets, n_samples = gather.shape
    semblance = np.zeros((len(velocities), n_samples))
    #win_samples = int(0.03/ dt) | 1
    kernel = np.ones(win_samples) / win_samples

    # Normalize trace RMS so weak near/mid AVO offsets contribute equally
    raw = np.abs(gather) if use_envelope else np.real(gather)
    trace_rms = np.sqrt(np.mean(raw**2, axis=1, keepdims=True)) + 1e-12
    data_in = raw / trace_rms

    for v_idx, v in enumerate(velocities):
        nmo_data = nmo_correct_gather(
            data_in, t, offsets, v, stretch_mute=stretch_mute
        )

        # Subtract local moving mean on positive envelopes to prevent background smear
        if use_envelope:
            local_mean = np.apply_along_axis(
                lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=nmo_data
            )
            nmo_data = nmo_data - local_mean

        stack_sq = np.sum(nmo_data, axis=0) ** 2
        energy_sum = np.sum(nmo_data**2, axis=0)

        num = np.convolve(stack_sq, np.ones(win_samples), mode="same")
        den = n_offsets * np.convolve(energy_sum, np.ones(win_samples), mode="same") + 1e-12
        semblance[v_idx] = num / den

    return semblance

def compute_semblance1(
    gather, t, offsets, velocities, win_samples=25, use_envelope=True, stretch_mute=0.45):
    """Computes standard or demeaned complex-envelope semblance."""
    n_offsets, n_samples = gather.shape
    semblance = np.zeros((len(velocities), n_samples))
    kernel = np.ones(win_samples) / win_samples

    # Normalize trace RMS so weak near/mid AVO offsets contribute equally
    raw = np.abs(gather) if use_envelope else np.real(gather)
    trace_rms = np.sqrt(np.mean(raw**2, axis=1, keepdims=True)) + 1e-12
    data_in = raw / trace_rms

    for v_idx, v in enumerate(velocities):
        nmo_data = nmo_correct_gather(
            data_in, t, offsets, v, stretch_mute=stretch_mute
        )

        # Subtract local moving mean on positive envelopes to prevent background smear
        if use_envelope:
            local_mean = np.apply_along_axis(
                lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=nmo_data
            )
            nmo_data = nmo_data - local_mean

        stack_sq = np.sum(nmo_data, axis=0) ** 2
        energy_sum = np.sum(nmo_data**2, axis=0)

        num = np.convolve(stack_sq, np.ones(win_samples), mode="same")
        den = n_offsets * np.convolve(energy_sum, np.ones(win_samples), mode="same") + 1e-12
        semblance[v_idx] = num / den

    return semblance

def rgb_semblance(
    g,
    offs,
    dt,
    t0s,
    vels,
    freqs=(10.0, 15.0, 20.0),
    window_s=0.048,
    stretch=0.4,
    wavelet="gaus8",
    smooth=False,
    use_envelope=True,
):
    """3-frequency Spec Decon RGB semblance via PyWavelets CWT -> S[len(t0s), len(vels), 3].

    Decomposes the gather at `freqs` = (f_low, f_mid, f_high) Hz with `pywt.cwt`, computes
    semblance and stacked spectral amplitude per band, and weights coherence by normalized
    spectral amplitude so dominant frequency bands render in distinct RGB hues.
    When `use_envelope` is True, computes demeaned envelope semblance (using the analytic
    Hilbert envelope for real wavelets) and weights by the un-demeaned envelope amplitude.
    """
    g = np.asarray(g, dtype=np.float64)
    offs = np.asarray(offs, dtype=np.float64)
    vels = np.asarray(vels, dtype=np.float64)
    t0s = np.asarray(t0s, dtype=np.float64)
    nyq = 0.5 / dt
    f_arr = np.asarray(freqs, dtype=np.float64)
    if f_arr.shape != (3,):
        raise ValueError(f"freqs must have 3 values (R, G, B), got {f_arr.shape}")
    if np.any(f_arr <= 0) or np.any(f_arr >= nyq):
        raise ValueError(f"RGB frequencies must lie in (0, {nyq:.1f}) Hz; got {f_arr.tolist()}")

    scales = pywt.frequency2scale(wavelet, f_arr * dt)
    coef, _ = pywt.cwt(g, scales, wavelet, sampling_period=dt, axis=-1)
    win = max(1, int(round(window_s / (2 * dt))))
    env_win = max(3, 2 * win + 1)
    s_bands, a_bands = [], []
    for k in range(3):
        c_k = coef[k]
        if use_envelope:
            env = np.abs(c_k) if np.iscomplexobj(c_k) else np.abs(hilbert(c_k, axis=-1))
            env_dm = env - uniform_filter1d(env, size=env_win, axis=-1, mode="nearest")
            s_k, _ = _semblance_and_amp(
                np.ascontiguousarray(env_dm), offs, dt, t0s, vels, win, stretch
            )
            _, a_k = _semblance_and_amp(
                np.ascontiguousarray(env), offs, dt, t0s, vels, win, stretch
            )
        else:
            s_k, a_k = _semblance_and_amp(
                np.ascontiguousarray(np.real(c_k)), offs, dt, t0s, vels, win, stretch
            )
        s_bands.append(s_k)
        a_bands.append(a_k)
    S_stack = np.stack(s_bands, axis=-1)
    A_stack = np.stack(a_bands, axis=-1)
    ref = float(np.percentile(A_stack, 99.5)) + 1e-12
    rgb = np.clip(S_stack * np.clip(A_stack / ref, 0.0, 1.0), 0.0, 1.0)
    if smooth:
        
        rgb = np.clip(gaussian_filter(rgb, sigma=(1.2, 1.0, 0.0)), 0.0, 1.0)
    return rgb

# =====================================================================================
#  One entry point for every semblance type  ->  S[t0, v]
# =====================================================================================
SEMBLANCE_METHODS = {
    "classic": "Classic (Numba, fast)",
    "amplitude": "Amplitude, trace-RMS normalised",
    "envelope": "Demeaned envelope (Hilbert), trace-RMS normalised",
    "abc": "Three-term ABC (Aki-Richards, Numba)",
    "rgb": "Spec Decon RGB (PyWT, 3 frequencies)",
    "rgb_gauss": "Spec Decon RGB Gaussian (PyWT)",
}

AUTOPICK_THRESH = {
    "classic": 0.35,
    "amplitude": 0.15,
    "envelope": 0.15,
    "abc": 0.25,
    "rgb": 0.25,
    "rgb_gauss": 0.25,
}


def velocity_spectrum(
    g,
    offs,
    dt,
    t0s,
    vels,
    method="classic",
    window_s=0.048,
    stretch=0.3,
    rgb_freqs=(10.0, 15.0, 20.0),
    rgb_envelope=False,
):
    """Velocity spectrum S[len(t0s), len(vels)] (or [..., 3] for RGB methods)."""
    if method not in SEMBLANCE_METHODS:
        raise ValueError(f"unknown semblance method {method!r}; choose from {list(SEMBLANCE_METHODS)}")
    g = np.asarray(g, dtype=np.float64)
    offs = np.asarray(offs, dtype=np.float64)
    vels = np.asarray(vels, dtype=np.float64)
    t0s = np.asarray(t0s, dtype=np.float64)

    if method == "classic":
        win = max(1, int(round(window_s / (2 * dt))))
        return semblance(g, offs, dt, t0s, vels, win, stretch)

    if method in ("rgb", "rgb_gauss"):
        return rgb_semblance(
            g, offs, dt, t0s, vels,
            freqs=rgb_freqs, window_s=window_s, stretch=stretch,
            smooth=(method == "rgb_gauss"),
            use_envelope=rgb_envelope,
        )

    nt = g.shape[1]
    t = np.arange(nt) * dt
    if method == "abc":
        abc_panel, _ = compute_abc_semblance_panel(
            g.T, t, offs, win_len=window_s, velocities=vels, stretch=stretch
        )
        f = np.clip(t0s / dt, 0, nt - 1 - 1e-9)
        i0 = np.floor(f).astype(int)
        w = (f - i0)[:, None]
        return np.ascontiguousarray(abc_panel[i0] * (1.0 - w) + abc_panel[i0 + 1] * w)

    win = max(1, int(round(window_s / dt)))
    win += (win % 2 == 0)
    if method == "amplitude":
        S_vt = compute_semblance(g, t, offs, vels, win, use_envelope=True, stretch_mute=stretch)
    else:
        S_vt = compute_semblance(hilbert(g, axis=1), t, offs, vels, win,
                                 use_envelope=True, stretch_mute=stretch)
    f = np.clip(t0s / dt, 0, nt - 1 - 1e-9)
    i0 = np.floor(f).astype(int)
    w = f - i0
    S = S_vt[:, i0] * (1 - w) + S_vt[:, i0 + 1] * w
    return np.ascontiguousarray(S.T)


#______________________________________________________________
'''
SEMBLANCE_METHODS = {
    "classic": "Classic (Numba, fast)",
    "amplitude": "Amplitude, trace-RMS normalised",
    "envelope": "Demeaned envelope (Hilbert), trace-RMS normalised",
    "abc": "Three-term ABC (Aki-Richards, Numba)",
}

AUTOPICK_THRESH = {"classic": 0.15, "amplitude": 0.15, "envelope": 0.15, "abc": 0.15}


def velocity_spectrum(g, offs, dt, t0s, vels, method="classic", window_s=0.048, stretch=0.3):
    """Velocity spectrum S[len(t0s), len(vels)] for any registered semblance type.

    g : (n_offsets, n_samples) real gather      offs : offsets (m)
    method : key of SEMBLANCE_METHODS
    window_s : semblance window length (s);  stretch : stretch-mute fraction
    """
    if method not in SEMBLANCE_METHODS:
        raise ValueError(f"unknown semblance method {method!r}; choose from {list(SEMBLANCE_METHODS)}")
    g = np.asarray(g, dtype=np.float64)
    offs = np.asarray(offs, dtype=np.float64)
    vels = np.asarray(vels, dtype=np.float64)
    t0s = np.asarray(t0s, dtype=np.float64)

    if method == "classic":
        win = max(1, int(round(window_s / (2 * dt))))        # half-window in samples
        return semblance(g, offs, dt, t0s, vels, win, stretch)

    nt = g.shape[1]
    t = np.arange(nt) * dt
    if method == "abc":
        abc_panel, _ = compute_abc_semblance_panel(
            g.T, t, offs, win_len=window_s, velocities=vels, stretch=stretch
        )
        f = np.clip(t0s / dt, 0, nt - 1 - 1e-9)
        i0 = np.floor(f).astype(int)
        w = (f - i0)[:, None]
        return np.ascontiguousarray(abc_panel[i0] * (1.0 - w) + abc_panel[i0 + 1] * w)

    win = max(1, int(round(window_s / dt)))
    win += (win % 2 == 0)                                    # odd window length
    if method == "amplitude":
        S_vt = compute_semblance(g, t, offs, vels, win, use_envelope= True, stretch_mute=stretch)
    else:                                                    # "envelope"
        # analytic signal -> |.| inside compute_semblance is the true (Hilbert) envelope
        S_vt = compute_semblance(hilbert(g, axis=1), t, offs, vels, win,
                                 use_envelope= True, stretch_mute=stretch)
    # (n_vel, n_samples) on every sample  ->  (n_t0, n_vel) on the requested t0 grid
    f = np.clip(t0s / dt, 0, nt - 1 - 1e-9)
    i0 = np.floor(f).astype(int)
    w = f - i0
    S = S_vt[:, i0] * (1 - w) + S_vt[:, i0 + 1] * w
    return np.ascontiguousarray(S.T)

#++++++++++++
'''

# =====================================================================================
#  Export NMO-corrected gathers (and stack) to SEG-Y
# =====================================================================================
def _trace_index_by_cdp(src, abs_offsets=False):
    """cdp -> source trace indices in the SAME order read_gathers uses."""
    return _cdp_order(src.attributes(segyio.TraceField.CDP)[:], src.attributes(segyio.TraceField.offset)[:], abs_offsets)


def export_nmo(src_path, dst_path, gathers, dt, picks, cdps, stretch=0.3,
               stack_path=None, use_field=True, abs_offsets=False):
    """Write NMO-corrected gathers to SEG-Y, copying the source text/trace headers.

    gathers : {cdp: (g[nx, nt], offs[nx])}     picks : {cdp: [[t0, v], ...]}
    cdps    : CDPs to write
    use_field=True  -> velocity per CDP from picks interpolated in time and linearly across CDPs
                       (picked CDPs reproduce their own picks exactly)
    use_field=False -> each CDP uses only its own picks (error if a CDP has none)
    stack_path : optional second SEG-Y with one stacked trace per CDP (sum / live traces)
    abs_offsets : True if `gathers` came from read_gathers(..., abs_offsets=True) (keeps traces paired with headers).
    Returns dict(n_traces, n_cdps, dst, stack).
    """
    all_cdps = sorted(gathers)
    nt = gathers[all_cdps[0]][0].shape[1]
    tgrid = np.arange(nt) * dt
    if use_field:
        if not any(len(p) for p in picks.values()):
            raise ValueError("no picks to build a velocity field from")
        field = velocity_field(picks, np.array(all_cdps, float), tgrid)
        vel = {c: field[i] for i, c in enumerate(all_cdps)}
    else:
        vel = {}
        for c in cdps:
            p = picks.get(c, [])
            if not p:
                raise ValueError(f"CDP {c} has no picks")
            vel[c] = np.interp(tgrid, [q[0] for q in p], [q[1] for q in p])

    corrected, stacks = {}, {}
    for c in cdps:
        g, offs = gathers[c]
        gc = nmo(g, offs, dt, tgrid, vel[c], stretch)
        live = (nmo(np.ones_like(g), offs, dt, tgrid, vel[c], stretch) > 0.5).sum(0)
        corrected[c] = gc
        stacks[c] = (gc.sum(0) / np.maximum(live, 1)).astype(np.float32)

    with segyio.open(src_path, ignore_geometry=True) as src:
        idx_by_cdp = _trace_index_by_cdp(src, abs_offsets)   # must match how `gathers` was built
        ntr = sum(len(idx_by_cdp[c]) for c in cdps)
        spec = segyio.spec()
        spec.format = 5                                   # IEEE float
        spec.samples = src.samples
        spec.tracecount = ntr
        with segyio.create(dst_path, spec) as dstf:
            dstf.text[0] = src.text[0]
            dstf.bin.update(hdt=src.bin[segyio.BinField.Interval], hns=len(src.samples))
            k = 0
            for c in cdps:
                for j, si in enumerate(idx_by_cdp[c]):
                    dstf.header[k].update({int(f): v for f, v in dict(src.header[int(si)]).items()})
                    dstf.trace[k] = np.ascontiguousarray(corrected[c][j], dtype=np.float32)
                    k += 1
        if stack_path:
            spec2 = segyio.spec()
            spec2.format = 5
            spec2.samples = src.samples
            spec2.tracecount = len(cdps)
            with segyio.create(stack_path, spec2) as sf:
                sf.text[0] = src.text[0]
                sf.bin.update(hdt=src.bin[segyio.BinField.Interval], hns=len(src.samples))
                for k, c in enumerate(cdps):
                    h = sf.header[k]
                    h[segyio.TraceField.TRACE_SEQUENCE_FILE] = k + 1
                    h[segyio.TraceField.CDP] = int(c)
                    h[segyio.TraceField.offset] = 0
                    h[segyio.TraceField.TRACE_SAMPLE_COUNT] = len(src.samples)
                    h[segyio.TraceField.TRACE_SAMPLE_INTERVAL] = int(src.bin[segyio.BinField.Interval])
                    sf.trace[k] = stacks[c]
    return {"n_traces": ntr, "n_cdps": len(cdps), "dst": dst_path, "stack": stack_path}
