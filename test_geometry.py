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

"""Regression test: on a FRESH load, every image item must exactly fill its intended rectangle."""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from PySide6 import QtWidgets
import velocity_picker as vp

app = QtWidgets.QApplication([])
ok = True
CASES = [("synthetic_cdp.sgy", [1000, 1012])] + ([("cmpb.sgy", None)] if os.path.exists("cmpb.sgy") else [])
for path, cdp_list in CASES:
    w = vp.VelocityPicker(path); w.show(); app.processEvents()
    for cdp in (cdp_list or [w.cdps[0]]):
        if cdp != w.cdp: w.set_cdp(cdp)
        w.auto_pick(); app.processEvents()
        g, offs = w.gathers[cdp]
        tmax = g.shape[1] * w.dt
        for name, item, (x0, x1, y0, y1) in (
                ("raw", w.img_raw, (offs[0], offs[-1], 0, tmax)),
                ("nmo", w.img_nmo, (offs[0], offs[-1], 0, tmax)),
                ("semblance", w.img_sem, (w.vels[0], w.vels[-1], w.t0s[0], w.t0s[-1]))):
            r = item.mapRectToParent(item.boundingRect())           # item -> view (data) coordinates
            good = (r.left() <= x0 + 1e-6 + (offs[1]-offs[0] if name != "semblance" else 30)
                    and r.right() >= x1 - 1e-6 and abs(r.top() - y0) < 0.05 and r.bottom() >= y1 - 0.05
                    and r.width() < (x1 - x0) * 1.2 and r.height() < (y1 - y0 + 0.1) * 1.2)
            ok &= good
            print(("PASS " if good else "FAIL ") + f"{os.path.basename(path)} cdp {cdp} {name:9s} fills x[{r.left():.0f},{r.right():.0f}] y[{r.top():.2f},{r.bottom():.2f}]")
    w.dirty = False; w.close()          # avoid the modal "save picks?" prompt
print("ALL PASSED" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
