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

"""Generate synthetic CDP gathers (SEG-Y) with a laterally varying velocity model.

Ground truth is saved to truth.npz so picking can be scored.
"""
import numpy as np
import segyio

DT = 0.004            # s
NT = 1000             # 4 s
OFFSETS = np.arange(100, 3200, 100.0)   # 31 traces / gather
N_CDP = 25
CDP_FIRST = 1000
FPEAK = 30.0          # Hz
NOISE = 0.15          # relative to unit-amplitude events
rng = np.random.default_rng(42)

# primary reflectors: (t0 [s], base rms velocity [m/s], amplitude)
EVENTS = [(0.40, 1800, 1.0), (0.80, 2000, -0.9), (1.20, 2300, 0.8),
          (1.70, 2650, -0.9), (2.20, 3000, 0.8), (2.80, 3300, -0.7),
          (3.40, 3600, 0.7)]
LATERAL_PCT = 0.08    # +/-8 % velocity trend across the line
MULTIPLE = (1.60, 1800, 0.5)   # water-bottom-style multiple: slow velocity, later time


def ricker(t, f):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def vel_at(cdp_idx, v0):
    """Lateral variation: linear trend, scaled up with depth."""
    frac = cdp_idx / (N_CDP - 1)
    return v0 * (1 + LATERAL_PCT * (frac - 0.5) * 2)


def make_gather(cdp_idx):
    t = np.arange(NT) * DT
    g = np.zeros((len(OFFSETS), NT), dtype=np.float32)
    true = []
    for t0, v0, amp in EVENTS:
        v = vel_at(cdp_idx, v0)
        true.append((t0, v))
        tt = np.sqrt(t0**2 + (OFFSETS / v) ** 2)               # (nx,)
        g += (amp * ricker(t[None, :] - tt[:, None], FPEAK)).astype(np.float32)
    t0m, v0m, am = MULTIPLE
    tt = np.sqrt(t0m**2 + (OFFSETS / vel_at(cdp_idx, v0m)) ** 2)
    g += (am * ricker(t[None, :] - tt[:, None], FPEAK)).astype(np.float32)
    g += (NOISE * rng.standard_normal(g.shape)).astype(np.float32)
    # amplitude falloff with offset (spreading-like)
    g *= (1.0 / (1.0 + OFFSETS[:, None] / 4000.0)).astype(np.float32)
    return g, np.array(true)


def main(path="synthetic_cdp.sgy"):
    ntr = N_CDP * len(OFFSETS)
    spec = segyio.spec()
    spec.format = 5                      # IEEE float
    spec.samples = (np.arange(NT) * DT * 1000).astype(int)   # ms
    spec.tracecount = ntr
    truth = []
    with segyio.create(path, spec) as f:
        f.bin.update(hdt=int(DT * 1e6))
        k = 0
        for c in range(N_CDP):
            g, tr = make_gather(c)
            truth.append(tr)
            for i, off in enumerate(OFFSETS):
                h = f.header[k]
                h[segyio.TraceField.TRACE_SEQUENCE_FILE] = k + 1
                h[segyio.TraceField.CDP] = CDP_FIRST + c
                h[segyio.TraceField.offset] = int(off)
                h[segyio.TraceField.TRACE_SAMPLE_INTERVAL] = int(DT * 1e6)
                h[segyio.TraceField.TRACE_SAMPLE_COUNT] = NT
                f.trace[k] = g[i]
                k += 1
    np.savez("truth.npz", truth=np.array(truth), cdps=CDP_FIRST + np.arange(N_CDP),
             multiple=np.array(MULTIPLE))
    print(f"wrote {path}: {N_CDP} CDPs x {len(OFFSETS)} offsets x {NT} samples")


if __name__ == "__main__":
    main()
