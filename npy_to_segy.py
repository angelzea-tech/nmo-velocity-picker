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

"""Convert a NumPy array holding CMP gather(s) to SEG-Y.

The .npy carries no metadata, so sample interval and offsets are arguments.

Accepted shapes (time is axis 0 unless --time-axis says otherwise):
    (nt, nx)            one gather
    (nt, nx, 1)         one gather (trailing singleton dropped)
    (nt, nx, ncdp)      several gathers
Example:
    python npy_to_segy.py cmpb.npy cmpb.sgy --dt-ms 4 --dx 25 --x0 0
"""
import argparse
import numpy as np
import segyio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npy")
    ap.add_argument("sgy")
    ap.add_argument("--dt-ms", type=float, default=4.0, help="sample interval in ms (default 4)")
    ap.add_argument("--dx", type=float, default=25.0, help="trace (offset) spacing in m (default 25)")
    ap.add_argument("--x0", type=float, default=0.0, help="offset of first trace in m (default 0)")
    ap.add_argument("--cdp-first", type=int, default=1, help="CDP number of first gather (default 1)")
    ap.add_argument("--time-axis", type=int, default=0, choices=[0, 1], help="which axis of the first two is time")
    a = ap.parse_args()

    arr = np.load(a.npy, allow_pickle=False)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise SystemExit(f"unsupported shape {arr.shape}")
    if a.time_axis == 1:
        arr = arr.transpose(1, 0, 2)
    nt, nx, ncdp = arr.shape
    arr = np.nan_to_num(arr.astype(np.float32))
    offsets = a.x0 + a.dx * np.arange(nx)
    dt_us = int(round(a.dt_ms * 1000))
    if dt_us > 65535:
        raise SystemExit("sample interval too large for the 16-bit SEG-Y header field")

    spec = segyio.spec()
    spec.format = 5                                   # IEEE float
    spec.samples = np.arange(nt) * a.dt_ms            # ms
    spec.tracecount = nx * ncdp
    with segyio.create(a.sgy, spec) as f:
        f.text[0] = segyio.tools.create_text_header({
            1: f"CMP gathers converted from {a.npy}",
            2: f"dt={a.dt_ms} ms (ASSUMED) dx={a.dx} m (ASSUMED) x0={a.x0} m",
            3: f"{ncdp} gather(s), {nx} traces, {nt} samples"})
        f.bin.update(hdt=dt_us, hns=nt)
        k = 0
        for c in range(ncdp):
            for i in range(nx):
                h = f.header[k]
                h[segyio.TraceField.TRACE_SEQUENCE_FILE] = k + 1
                h[segyio.TraceField.TRACE_SEQUENCE_LINE] = k + 1
                h[segyio.TraceField.CDP] = a.cdp_first + c
                h[segyio.TraceField.CDP_TRACE] = i + 1
                h[segyio.TraceField.offset] = int(round(offsets[i]))
                h[segyio.TraceField.TRACE_SAMPLE_COUNT] = nt
                h[segyio.TraceField.TRACE_SAMPLE_INTERVAL] = dt_us
                f.trace[k] = np.ascontiguousarray(arr[:, i, c])
                k += 1
    print(f"wrote {a.sgy}: {ncdp} CDP(s) x {nx} traces x {nt} samples, dt={a.dt_ms} ms, "
          f"offsets {offsets[0]:.0f}..{offsets[-1]:.0f} m")


if __name__ == "__main__":
    main()
