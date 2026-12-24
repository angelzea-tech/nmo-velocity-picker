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

import os, sys, glob, shutil
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from PySide6 import QtWidgets, QtCore, QtTest, QtGui
import velocity_picker as vp

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)
for f in glob.glob("cpt_*"): os.remove(f)
shutil.copy("synthetic_cdp.sgy", "cpt_s.sgy")
app = QtWidgets.QApplication([])
w = vp.VelocityPicker("cpt_s.sgy", picks_path="cpt_s.picks.json"); w.show(); app.processEvents()
A = [[0.5, 1800.0], [1.2, 2300.0]]; B = [[0.6, 1900.0], [1.3, 2400.0], [2.0, 3000.0]]; C = [[0.7, 2000.0]]
def setp(**kw): w.picks = {int(k[1:]): [list(p) for p in v] for k, v in kw.items()}

check("button is labelled 'Copy nearest (C)'", any(b.text() == "Copy nearest (C)" for b in w.findChildren(QtWidgets.QPushButton)))
setp(c1003=A, c1010=B)
w.set_cdp(1008); w.copy_nearest()
check("CDP 1008: copies from 1010 (2 away), not from 1003 (5 away, what 'previous' would have taken)", w.picks[1008] == B)
check("status says where the picks came from and how far", "from CDP 1010" in w.status.text() and "2 CDPs away" in w.status.text())
setp(c1003=A, c1010=B); w.set_cdp(1006); w.copy_nearest()
check("CDP 1006: copies from 1003 (3 away) rather than 1010 (4 away)", w.picks[1006] == A)
setp(c1004=A, c1008=B); w.set_cdp(1006); w.copy_nearest()
check("exact tie (1004 and 1008 both 2 away): the lower CDP wins", w.picks[1006] == A and "from CDP 1004" in w.status.text())
setp(c1011=B); w.set_cdp(1010); w.copy_nearest()
check("works FORWARD too: only a later CDP has picks (the old 'previous' version found nothing)", w.picks[1010] == B and "1 CDP away" in w.status.text())
setp(c1003=A); w.set_cdp(1008); w.copy_nearest(); w.picks[1008][0][1] = 9999.0; w.picks[1008].append([3.0, 4000.0])
check("the copy is independent: editing it never changes the source CDP", w.picks[1003] == A)
setp(c1003=A, c1004=C); w.set_cdp(1004); w.copy_nearest()
check("CDP with its own picks copies from the nearest OTHER CDP and reports the replacement", w.picks[1004] == A and "replaced 1 existing" in w.status.text())
setp(c1007=C); w.set_cdp(1007); before = [list(p) for p in w.picks[1007]]; w.copy_nearest()
check("no other CDP has picks: nothing changes and the status explains", w.picks[1007] == before and "No other CDP has picks" in w.status.text())
setp(); w.set_cdp(1007); w.copy_nearest()
check("no picks anywhere: no crash, nothing created", not w.picks.get(1007) and "No other CDP has picks" in w.status.text())
setp(c1003=A); w.dirty = False; w.set_cdp(1005); w.copy_nearest()
check("the picks are marked unsaved", w.dirty)
setp(c1010=B); w.set_cdp(1009); w.copy_prev()
check("copy_prev (old name) still works and now behaves like copy_nearest", w.picks[1009] == B)
setp(c1002=A, c1012=B); w.set_cdp(1011); w.activateWindow(); w.setFocus(); app.processEvents()
QtTest.QTest.keyClick(w, QtCore.Qt.Key.Key_C); app.processEvents()
if w.picks.get(1011) != B:                                      # offscreen focus can swallow key events: fall back to the shortcut object itself
    for s in w.findChildren(QtGui.QShortcut):
        if s.key().toString() == "C": s.activated.emit()
check("the C key triggers it (nearest is 1012, not 1002)", w.picks.get(1011) == B)
w.dirty = False
for f in glob.glob("cpt_*"): os.remove(f)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.stdout.flush(); os._exit(0 if ok else 1)
