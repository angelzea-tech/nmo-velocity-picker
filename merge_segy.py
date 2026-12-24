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

"""Merge and/or extract gathers from SEG-Y files into one multi-CDP SEG-Y, sorted by CDP.

Extract 5 consecutive CDPs from a big file:
    python merge_segy.py survey.sgy --cdps 379-383 -o cdp379_383.sgy

Combine separate single-CDP files (skip exact duplicates):
    python merge_segy.py a.sgy b.sgy c.sgy -o merged.sgy --skip-duplicates

--cdps takes numbers and ranges, e.g. "379-383" or "280,282-283,563". Input files may hold one or many CDPs.
All files must have the same number of samples and sample interval. Trace headers are copied unchanged
(trace order inside a CDP is kept; the trace sequence number is renumbered 1..N).
If two inputs contain the same CDP number:
  * identical data  -> the later one is skipped with a note when --skip-duplicates is given;
  * different data  -> always an error (it is ambiguous which one you want).
Without --skip-duplicates any repeated CDP number is an error.
"""
import argparse
import sys

import numpy as np
import segyio


def parse_cdps(spec):
    """'379-383,563' -> {379,...,383,563}"""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"bad range {part!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--cdps", help='only keep these CDPs, e.g. "379-383" or "280,282-283"')
    ap.add_argument("--skip-duplicates", action="store_true",
                    help="skip a CDP whose number was already taken by an identical gather")
    a = ap.parse_args()
    want = parse_cdps(a.cdps) if a.cdps else None

    items = []                                   # (cdp, path, data[ntr, ns], headers[list of dict])
    seen = {}
    ns = dt = text = None
    for path in a.inputs:
        with segyio.open(path, ignore_geometry=True) as f:
            cdp_all = f.attributes(segyio.TraceField.CDP)[:]
            this_ns, this_dt = len(f.samples), int(f.bin[segyio.BinField.Interval])
            if ns is None:
                ns, dt, text = this_ns, this_dt, f.text[0]
            elif (this_ns, this_dt) != (ns, dt):
                sys.exit(f"{path}: {this_ns} samples at {this_dt} us does not match the first file ({ns} at {dt})")
            data_all = f.trace.raw[:].astype(np.float32)
            hdr_all = [{int(k): v for k, v in dict(f.header[i]).items()} for i in range(f.tracecount)]
        for c in np.unique(cdp_all):
            c = int(c)
            if want is not None and c not in want:
                continue
            idx = np.where(cdp_all == c)[0]
            data = data_all[idx]
            if c in seen:
                same = seen[c][1].shape == data.shape and np.array_equal(seen[c][1], data)
                if not same:
                    sys.exit(f"{path}: CDP {c} already comes from {seen[c][0]} and the data DIFFER; refusing to guess")
                if not a.skip_duplicates:
                    sys.exit(f"{path}: CDP {c} already comes from {seen[c][0]} (identical data); use --skip-duplicates")
                print(f"skipped {path}: CDP {c} already present from {seen[c][0]} (identical data)")
                continue
            seen[c] = (path, data)
            items.append((c, path, data, [hdr_all[i] for i in idx]))

    if want is not None:
        missing = sorted(want - set(seen))
        if missing:
            print(f"note: requested CDPs not found in the inputs: {missing}")
    if not items:
        sys.exit("no traces selected")
    items.sort(key=lambda t: t[0])
    spec = segyio.spec()
    spec.format = 5
    spec.samples = np.arange(ns) * dt / 1000.0
    spec.tracecount = sum(len(t[2]) for t in items)
    with segyio.create(a.output, spec) as out:
        out.text[0] = text
        out.bin.update(hdt=dt, hns=ns)
        k = 0
        for c, path, data, hdr in items:
            for i in range(len(data)):
                out.header[k].update(hdr[i])
                out.header[k][segyio.TraceField.TRACE_SEQUENCE_FILE] = k + 1
                out.trace[k] = data[i]
                k += 1
    print(f"wrote {a.output}: CDPs {[t[0] for t in items]}, {spec.tracecount} traces, {ns} samples at {dt / 1000:g} ms")


if __name__ == "__main__":
    main()
