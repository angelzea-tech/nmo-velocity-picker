# NMO Velocity Picker

An interactive desktop tool for picking NMO (stacking) velocities on CDP/CMP seismic gathers stored in SEG-Y.
Click on a velocity spectrum, watch the NMO-corrected gather flatten, check the Dix interval velocities, and
export the picks, the velocity field, the corrected gathers and a stack.

> **Status: prototype.** The core maths and the GUI logic are covered by automated tests (see below), but the
> GUI has only been exercised headlessly with simulated mouse events, and only on synthetic data and one real
> gather. Expect rough edges on real surveys.

![The picker](docs/picker.png)

## Features

- Reads CDP-sorted SEG-Y (gathers are grouped by the CDP header and sorted by offset).
- Four linked panels on one time axis: raw gather (with the picked hyperbolas overlaid), live NMO-corrected
  gather, velocity spectrum, and Dix interval velocity.
- Picking on the spectrum: click to add, drag to move, right-click to delete; non-physical interval velocities
  are flagged in red.
- Three semblance types, selectable from a dropdown (see below), plus adjustable velocity range, window,
  stretch mute and colour-scale maximum.
- Auto-pick (with a Dix quality check that rejects multiples), copy picks from the previous CDP.
- Export: picks (JSON + text), an interpolated velocity field, NMO-corrected gathers and a stacked section.

## Install

Developed and tested on Python 3.12 (other versions are untested).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with numpy 2.5, scipy 1.18, numba 0.68, segyio 1.9, pyqtgraph 0.14 and PySide6 6.12.

## Quick start (synthetic data)

```bash
python make_gathers.py                     # writes synthetic_cdp.sgy + truth.npz (25 CDPs, known velocities)
python velocity_picker.py synthetic_cdp.sgy
```

## Using your own data

Your SEG-Y needs:

- the **CDP number** in the CDP trace header and the **offset** in the offset header (offset is used as-is, in metres);
- the **sample interval** set in the headers (segyio falls back to 4 ms if it finds none);
- the same number of samples in every gather.

If your gathers are in a NumPy array, convert them first. A `.npy` file carries no metadata, so you must supply
the sample interval and trace spacing:

```bash
python npy_to_segy.py gather.npy gather.sgy --dt-ms 4 --dx 25 --x0 0
```

NMO only determines the ratio of velocity to `dx/dt`, so a wrong `--dt-ms` or `--dx` rescales every velocity.

## Controls

| Action | How |
|---|---|
| Add a pick | left-click on the spectrum |
| Move a pick | left-drag it (drags under ~5 px count as a click) |
| Delete a pick | right-click near it |
| Previous / next CDP | Left / Right arrows, or the CDP box |
| Auto-pick / copy previous / clear | `A` / `C` / `Del` |
| Save picks | `Ctrl+S` (writes `<segy>.picks.json` and `<segy>.picks.txt`) |
| Open SEG-Y | `Ctrl+O` |

Toolbar: stretch mute, display gain, velocity range and step, semblance window, semblance type, **Sem max**
(colour-scale maximum; `Auto` scales to each spectrum), save/load picks, **Export field**, **Export NMO**.

![Semblance colour scale: Auto vs a fixed maximum](docs/semblance_scale.png)

### Semblance types

| Type | What it is |
|---|---|
| Classic | Numba implementation with linear interpolation along the hyperbola; fast; normalises by the number of unmuted traces. |
| Amplitude | Trace-RMS-normalised amplitude semblance (`nmo_core.compute_semblance`, `use_envelope=False`). |
| Envelope | Same, on the Hilbert envelope with the local mean removed (`use_envelope=True`); gives sharper, more localised peaks on dense data. |

Amplitude and Envelope divide by the *total* number of offsets, so their semblance is naturally lower where the
stretch mute removes far offsets (shallow events). Their auto-pick thresholds are lower for that reason
(`nmo_core.AUTOPICK_THRESH`). All three are available from code:

```python
import nmo_core as core
S = core.velocity_spectrum(gather, offsets, dt, t0s, velocities, method="envelope")   # S[t0, v]
```

## Outputs

Written next to the input SEG-Y, named after it:

| File | Content |
|---|---|
| `*.picks.json`, `*.picks.txt` | picks per CDP (`cdp  t0[s]  v[m/s]`) |
| `*.picks.velfield.txt` | velocity field interpolated in time and across CDPs |
| `*.nmo_cdp<N>.sgy` | NMO-corrected gather for one CDP (its own picks) |
| `*.nmo.sgy` + `*.stack.sgy` | NMO-corrected gathers for all CDPs (interpolated field) and a one-trace-per-CDP stack |

Outside the outermost picked CDPs the velocity field is held constant; it does not extrapolate a trend.

![Exported NMO gather and stack](docs/nmo_export.png)

## Tests

```bash
python run_tests.py                 # everything (about 4 minutes; generates the synthetic data if needed)
python run_tests.py test_smax.py    # or pick scripts
```

Tests run Qt headlessly (`QT_QPA_PLATFORM=offscreen`) and drive the real widgets with synthetic mouse events.
`test_cmpb.py` and a few checks in other scripts use a private real gather (`cmpb.sgy`) and are skipped when it
is absent.

## Layout

| File | Purpose |
|---|---|
| `nmo_core.py` | SEG-Y reading, semblance types, NMO correction, auto-pick, Dix, velocity field, export (no GUI) |
| `velocity_picker.py` | the PySide6 + pyqtgraph application |
| `make_gathers.py` | synthetic CDP gathers with a known, laterally varying velocity model |
| `npy_to_segy.py` | NumPy array to SEG-Y converter |
| `test_*.py`, `run_tests.py` | automated tests |

## Limitations

- Hyperbolic moveout only: no anisotropy, no dip correction (DMO).
- Offsets are taken from the header as-is; no coordinate-scalar handling.
- Auto-pick is a convenience for clean data. On dense or noisy data pick by eye and check the Dix panel.
- Multiples are not removed; picking the primaries leaves them visibly uncorrected.

## License

No licence has been chosen yet. Add a `LICENSE` file (for example MIT or Apache-2.0) before others reuse the code.
