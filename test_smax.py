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

import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from PySide6 import QtWidgets, QtTest
import velocity_picker as vp
ok = True
def check(name, c):
    global ok; ok &= bool(c); print(("PASS  " if c else "FAIL  ") + name)
app = QtWidgets.QApplication([])
w = vp.VelocityPicker("synthetic_cdp.sgy", picks_path="smax.picks.json"); w.show(); w.set_cdp(1012); app.processEvents()
lv = lambda: tuple(round(x, 3) for x in w.img_sem.getLevels())
auto = max(float(w.S.max()), 0.3)
check(f"default is Auto: levels {lv()} == (0, {auto:.3f})", lv() == (0.0, round(auto, 3)) and w.smax_spin.text() == "Auto")
w.smax_spin.setValue(0.4);  check(f"Sem max 0.40 -> levels {lv()}", lv() == (0.0, 0.4))
n_cache = len(w.spec_cache); w.smax_spin.setValue(0.25)
check("changing it does not recompute the spectrum (cache unchanged)", len(w.spec_cache) == n_cache and lv() == (0.0, 0.25))
w.set_cdp(1013);            check(f"fixed value persists when changing CDP -> {lv()}", lv() == (0.0, 0.25))
w.method_box.setCurrentIndex(1); w._recompute_timer.stop(); w._recompute_spectrum()
check(f"...and when changing semblance type -> {lv()}", lv() == (0.0, 0.25))
w.smax_spin.setValue(0.0);  check(f"back to Auto -> {lv()}", lv() == (0.0, round(max(float(w.S.max()), 0.3), 3)))
# visual check: same CDP, Auto vs 0.35
w.method_box.setCurrentIndex(0); w._recompute_timer.stop(); w._recompute_spectrum(); w.set_cdp(1012)
w.smax_spin.setValue(0.0); app.processEvents(); a = w.glw.grab(); a.save("smax_auto.png")
w.smax_spin.setValue(0.35); app.processEvents(); w.glw.grab().save("smax_035.png")
w.dirty = False
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
