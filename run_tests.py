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

"""Run every test script (headless Qt). Generates the synthetic data first if it is missing."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
env = dict(os.environ, QT_QPA_PLATFORM="offscreen")

if not (os.path.exists("synthetic_cdp.sgy") and os.path.exists("truth.npz")):
    print("generating synthetic data ...")
    subprocess.run([sys.executable, "make_gathers.py"], check=True)

TESTS = sys.argv[1:] or ["test_geometry.py", "test_picker.py", "test_methods.py", "test_export.py", "test_smax.py", "test_agc.py", "test_bandpass.py", "test_spatial.py", "test_offsets.py", "test_interp.py", "test_copy.py", "test_cmpb.py"]
results = {}
for t in TESTS:
    print(f"\n=== {t}")
    p = subprocess.run([sys.executable, t], env=env, capture_output=True, text=True, timeout=280)
    out = p.stdout + p.stderr
    lines = [l for l in out.splitlines() if l.startswith(("FAIL", "SKIP", "ALL PASSED", "SOME FAILED")) or "skipped" in l]
    print("\n".join(lines) or out[-500:])
    results[t] = p.returncode == 0
print("\n" + "-" * 40)
for t, ok in results.items():
    print(("PASS  " if ok else "FAIL  ") + t)
sys.exit(0 if all(results.values()) else 1)
