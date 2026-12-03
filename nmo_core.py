"""Core NMO / velocity-analysis routines (no GUI, no plotting)."""
import numpy as np
import numba as nb
import segyio
from scipy.interpolate import interp1d
from scipy.signal import hilbert


def read_gathers(path):
    """Return ({cdp: (gather[nx, nt], offsets[nx])}, dt_seconds)."""
    out = {}
    with segyio.open(path, ignore_geometry=True) as f:
        dt = segyio.tools.dt(f) / 1e6
        cdp = f.attributes(segyio.TraceField.CDP)[:]
        off = f.attributes(segyio.TraceField.offset)[:]
        data = f.trace.raw[:]
    for c in np.unique(cdp):
        idx = np.where(cdp == c)[0]
        idx = idx[np.argsort(off[idx])]
        out[int(c)] = (np.ascontiguousarray(data[idx], dtype=np.float32),
                       off[idx].astype(np.float64))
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


def pick_peaks(S, t0s, vels, thresh=0.35, tmin=0.25, min_sep=0.15):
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


# =====================================================================================
#  One entry point for every semblance type  ->  S[t0, v]
# =====================================================================================
SEMBLANCE_METHODS = {
    "classic": "Classic (Numba, fast)",
    "amplitude": "Amplitude, trace-RMS normalised",
    "envelope": "Demeaned envelope (Hilbert), trace-RMS normalised",
}

# Default auto-pick thresholds. The two RMS-normalised methods divide by the TOTAL number of offsets,
# so semblance is naturally lower where the stretch mute removes far offsets (shallow events); their
# thresholds are therefore lower. Values chosen from a scan on the synthetic gathers.
AUTOPICK_THRESH = {"classic": 0.35, "amplitude": 0.15, "envelope": 0.15}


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
    win = max(1, int(round(window_s / dt)))
    win += (win % 2 == 0)                                    # odd window length
    if method == "amplitude":
        S_vt = compute_semblance(g, t, offs, vels, win, use_envelope=False, stretch_mute=stretch)
    else:                                                    # "envelope"
        # analytic signal -> |.| inside compute_semblance is the true (Hilbert) envelope
        S_vt = compute_semblance(hilbert(g, axis=1), t, offs, vels, win,
                                 use_envelope=True, stretch_mute=stretch)
    # (n_vel, n_samples) on every sample  ->  (n_t0, n_vel) on the requested t0 grid
    f = np.clip(t0s / dt, 0, nt - 1 - 1e-9)
    i0 = np.floor(f).astype(int)
    w = f - i0
    S = S_vt[:, i0] * (1 - w) + S_vt[:, i0 + 1] * w
    return np.ascontiguousarray(S.T)


# =====================================================================================
#  Export NMO-corrected gathers (and stack) to SEG-Y
# =====================================================================================
def _trace_index_by_cdp(src):
    """cdp -> source trace indices sorted by offset (same ordering as read_gathers)."""
    cdp = src.attributes(segyio.TraceField.CDP)[:]
    off = src.attributes(segyio.TraceField.offset)[:]
    out = {}
    for c in np.unique(cdp):
        idx = np.where(cdp == c)[0]
        out[int(c)] = idx[np.argsort(off[idx])]
    return out


def export_nmo(src_path, dst_path, gathers, dt, picks, cdps, stretch=0.3,
               stack_path=None, use_field=True):
    """Write NMO-corrected gathers to SEG-Y, copying the source text/trace headers.

    gathers : {cdp: (g[nx, nt], offs[nx])}     picks : {cdp: [[t0, v], ...]}
    cdps    : CDPs to write
    use_field=True  -> velocity per CDP from picks interpolated in time and linearly across CDPs
                       (picked CDPs reproduce their own picks exactly)
    use_field=False -> each CDP uses only its own picks (error if a CDP has none)
    stack_path : optional second SEG-Y with one stacked trace per CDP (sum / live traces)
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
        idx_by_cdp = _trace_index_by_cdp(src)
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
