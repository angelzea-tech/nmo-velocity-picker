# NMO Velocity Picker
version = "0.1.0"
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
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
- Zero-phase band-pass filter on the input gathers (feeds the display, the velocity spectrum and the NMO panel).
- Split-spread gathers are folded to |offset| by default, and traces are drawn at their true offsets (variable
  width), so irregular geometry lines up with the moveout curves.
- Offset interpolation of the input gathers: MWNI (minimum weighted norm interpolation, any irregular geometry) and
  Spitz f-x prediction (regular lattices); see the guidance below for when each is worth using.
- CDP-offset spatial filters on the input gathers: 2D mean (moving average) or median over adjacent CDPs and
  offsets, for random-noise suppression.
- AGC (automatic gain control) on the gather panels, RMS or mean-absolute-amplitude, so weak late events are
  visible next to strong early ones; display only, and the window is adjustable.
- Three semblance types, selectable from a dropdown (see below), plus adjustable velocity range, window,
  stretch mute and colour-scale maximum.
- Auto-pick (with a Dix quality check that rejects multiples), copy picks from the nearest CDP that has picks.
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

To work on a few consecutive CDPs of a big survey file, extract them:

```bash
python merge_segy.py survey.sgy --cdps 379-383 -o cdp379_383.sgy
```

Gathers that arrive as separate single-CDP files can be combined (the app opens one file; CDP-direction filtering
needs the neighbouring CDPs in the same file):

```bash
python merge_segy.py cdp280.sgy cdp282.sgy cdp283.sgy -o merged.sgy --skip-duplicates
```

Identical duplicates (same CDP number and data) are skipped with a note; a repeated CDP number with *different*
data is always an error.

NMO only determines the ratio of velocity to `dx/dt`, so a wrong `--dt-ms` or `--dx` rescales every velocity.

## Controls

| Action | How |
|---|---|
| Add a pick | left-click on the spectrum |
| Move a pick | left-drag it (drags under ~5 px count as a click) |
| Delete a pick | right-click near it |
| Previous / next CDP | Left / Right arrows, or the CDP box |
| Auto-pick / copy picks from the nearest picked CDP / clear | `A` / `C` / `Del` |
| Save picks | `Ctrl+S` (writes `<segy>.picks.json` and `<segy>.picks.txt`) |
| Open SEG-Y | `Ctrl+O` |

Toolbar, row 1: open/navigate/pick, velocity range and step, semblance window and type, **Sem max** (colour-scale
maximum; `Auto` scales to each spectrum), save/load picks, **Export field**, **Export NMO**.
Row 2 (gather display and processing): **|offset|**, stretch mute, display gain, **AGC** (window and RMS / mean type),
**Band-pass**, **Spatial filter** (mean or median, with the number of CDPs and offsets). Row 3: **Offset interpolation**
(Off / MWNI / Spitz, with grid, f max, dip limit and damping).

![Semblance colour scale: Auto vs a fixed maximum](docs/semblance_scale.png)

### Offsets: |offset| folding and true-offset display

Split-spread gathers have negative and positive offsets. Moveout depends on |offset| only, so with the **|offset|**
box ticked (the default; `--signed-offsets` starts unticked) the offsets become absolute values and the traces are
ordered by them: neighbours in the array then have similar moveout, which is what the spatial filters need. The two
sides of the spread really do share one velocity (checked on a real uncorrected gather). Picks are kept when you
toggle it, and the exports keep every trace paired with its own header (the header offset is copied unchanged).

Traces are drawn at their **true offsets** with a width that reaches half way to their neighbours, so irregular
spacing (and duplicate offsets, where only the first is drawn) lines up with the moveout curves. Evenly spaced
gathers are drawn exactly as before.

### Band-pass filter (input gathers)

Tick **Band-pass** and set the low and high corners in Hz (default 8-60 Hz). A zero-phase Butterworth filter
(order 4, run forward and backward) is applied to the input gathers, so events do not shift in time. It feeds the
displayed gathers, the **velocity spectrum** and the NMO panel, and it changes as soon as you edit a corner. The
corners are the -6 dB points (the zero-phase run squares the response); roll-off is steep, for example -70 dB one
octave above a 60 Hz high cut. Setting a low cut of 0 gives a low-pass, and a high cut at Nyquist a high-pass.

- Mutes and dead zones (runs of exact zeros) stay exactly zero, so ringing does not leak into them.
- The picks are never changed by the filter.
- **Exports stay unfiltered** unless you tick *Include the input filters (band-pass, spatial) in exported gathers* in the Export NMO
  menu; the status bar always says which one was written.
- AGC is applied after the band-pass. Available from code as `nmo_core.bandpass(gather, dt, f_low, f_high)`.

### Offset interpolation (MWNI and Spitz)

Pipeline order: band-pass -> **offset interpolation** -> spatial filter -> (AGC, display only). It fills missing
traces and regularises the offsets of the input gathers, so the velocity spectrum and the NMO panel see a regular
geometry; the spatial filter that follows then finds identical offsets in neighbouring CDPs.

- **MWNI** (Liu & Sacchi) models each frequency as a sum of plane waves and solves a re-weighted minimum-norm problem,
  so it works on any irregular geometry (gaps, duplicates, jitter) with no snapping to a grid. Output nodes are the
  multiples of the *grid* spacing inside each CDP's own offset range (no extrapolation). *f max* is the highest frequency
  reconstructed (keep it at or above the band-pass high cut). *Damping* is what stops noise being amplified (1 reduces
  it; 1e-3 amplified it 1.7x in tests). *Dip limit* restricts the model to a fan of apparent velocities.
- **Spitz** f-x prediction interpolation estimates a prediction filter per frequency from windows of consecutive traces,
  taking the filter for the half-spaced lattice from the data at half the frequency, which is what lets it interpolate
  *spatially aliased* linear events. It needs the traces on a regular lattice, at least half the lattice nodes filled, and
  consecutive traces; otherwise it refuses and the status bar says why (the gather is then left unchanged). The output
  is the data's lattice at half the spacing. On synthetic aliased, decimated data it beat MWNI clearly (0.45 vs 0.71 error)
  at low noise and lost to it at high noise.
- Mutes are carried to the new traces and everything before them is exactly zero.
- **Exports of interpolated gathers are refused** (the new traces have no source headers). Untick *Include the input
  filters in exported gathers* to export the original traces.

**What it does on real gathers (hold-out test).** 25 % of the interior traces of real gathers were removed, rebuilt from
the rest and compared with the traces actually recorded, inside the strong events (NRMS / correlation, 12 repeats):

| gather | linear interpolation | MWNI default | MWNI dip limit 3e4 | MWNI dip limit 1e5 |
|---|---|---|---|---|
| NMO-corrected CDPs 280, 282, 283 (signed and folded) | 0.79-0.90 / 0.60-0.66 | 0.89-1.05 / 0.08-0.51 | 0.80-0.84 / 0.56-0.63 | 0.74-0.83 / 0.61-0.67 |
| uncorrected CDP 380 (scored along the moveout) | 1.06-1.19 / 0.16-0.31 | 1.03-1.08 / 0.01-0.24 | - | - |

- On **NMO-corrected, nearly flat** gathers the default MWNI was *worse* than linear interpolation; only a tight dip limit
  (30000-100000 m/s) matched it, or beat it by a few per cent. These events are almost flat, so there is little for a
  sophisticated interpolator to add, and the very clean look of a flat-fan result is partly imposed by the model.
- On **uncorrected (hyperbolic)** gathers neither method reconstructs held-out traces with any real skill at this offset
  spacing and noise level (steep far-offset moveout is spatially aliased), and a tight dip limit would flatten the events.
  Interpolating along the moveout (flatten with a velocity, interpolate, restore) would be the way forward.
- Spitz refused all the real gathers tested: their offsets sit on a 50 m lattice (corrected) or no clean lattice at all
  (uncorrected, up to 13 m of jitter), with at most a third of the lattice nodes filled and no windows of consecutive traces.

Available from code as `nmo_core.mwni_interpolate`, `nmo_core.spitz_interpolate` and `nmo_core.interpolate_gather`.

### Spatial filters (CDP-offset mean and median)

Choose **Mean** or **Median** under *Spatial filter*, then the number of **CDPs** and **offsets** (odd numbers;
default 3 x 3). Each output trace is the mean (or median) of the traces inside a window centred on it. The filter
runs on the input gathers after the band-pass and the optional offset interpolation (which puts every CDP on the same
offsets), so it feeds the display, the velocity spectrum and the NMO panel.

- **CDPs** are the adjacent gathers in the file's sorted list, but only those within 2 x k CDP numbers (k = neighbours
  per side), so one missing CDP number is tolerated (280, 282) while a jump across a gap in the line (369 -> 377,
  or 383 -> 563) is never treated as adjacency.
- **Offsets are matched by distance, not by trace index**: the window reaches `(n - 1) / 2` x the median offset
  spacing of the gather. Irregular spacing, duplicate offsets and neighbouring CDPs whose offsets sit on a
  different grid are therefore handled by what is actually in reach. An offset count of 1 only matches *identical*
  offsets, which neighbouring CDPs rarely share, so use at least 3 when averaging across CDPs.
- **Zero-aware**: exact zeros (mutes, dead zones) are not counted as data, so amplitudes beside a mute are not
  diluted, and a trace's own mute zone stays exactly zero. Windows are normalised by the traces available, so line
  and gather edges are not diluted either.
- **Mean** averages (it does not sum), so coherent events keep their amplitude and random noise falls by about
  1/sqrt(number of traces averaged). **Median** removes less Gaussian noise (about 25 % less efficient) but is robust
  to spikes and bad traces, which a mean smears into its neighbours.
- **Use it on flat (NMO-corrected) gathers.** It smears anything that is not flat across the window: on synthetic
  data a 7-trace offset mean kept 99 % of the energy of flat events but only 69 % of uncorrected hyperbolic ones.
  It also flattens amplitude-versus-offset trends, so keep the offset window small before AVO work.

**Guidance for uncorrected gathers** (measured on one real uncorrected gather, CDP 381 with neighbours 379-383, by
filtering, applying NMO with a velocity picked from the data and stacking 1.0-2.3 s; 'kept' is the stacked event
amplitude relative to no filter, 'noise left' the 100-220 Hz noise relative to no filter):

| setting | traces averaged | kept | noise left |
|---|---|---|---|
| folded, 5 CDPs x 3 offsets (+-50 m) | 10.7 | 0.72 | 0.34 |
| folded, 3 CDPs x 3 offsets | 6.5 | 0.76 | 0.44 |
| signed, 3 CDPs x 3 offsets (+-150 m) | 8.1 | 0.49 | 0.38 |
| signed, 5 CDPs x 3 offsets | 13.4 | 0.43 | 0.30 |
| folded, 1 CDP x 9 offsets (+-200 m) | 5.5 | 0.34 | 0.43 |

Averaging along CDPs is cheap (neighbours share the moveout); averaging along offsets is what loses event energy,
so keep the offset reach narrow. Folding helps because its offset units are finer and both sides of the spread are
merged: at the same reach it keeps the same event energy while averaging about twice the traces (about sqrt(2) more
noise removed). Even the best setting here loses about a quarter of the event amplitude; on NMO-corrected (flat)
gathers the loss is negligible. These numbers come from a single gather, so treat them as a guide.

Available from code as `nmo_core.spatial_filter(gathers, cdp, "mean" | "median", n_cdp, n_off)`.

### AGC (display only)

A sliding-window AGC is applied per trace to the raw and NMO-corrected panels (default 500 ms; 20-5000 ms). Choose the
amplitude measure: **RMS** (root-mean-square in the window, the default) or **Mean |a|** (mean absolute amplitude,
less dominated by isolated large values; a signed mean would be about zero, so absolute values are used).
Shorter windows equalise harder but boost noise more. Polarity is preserved, and the gain is capped at 60 dB
relative to each trace's overall RMS so dead or faded zones are not blown up. AGC never touches the velocity
spectrum, the picks, or any exported file; those always use the unscaled data. The same function is available
as `nmo_core.agc(gather, dt, window_s, method="rms" | "mean")`.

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
| `merge_segy.py` | combine SEG-Y files and/or extract a CDP range (`--cdps 379-383`) |
| `test_*.py`, `run_tests.py` | automated tests |

## Limitations

- Hyperbolic moveout only: no anisotropy, no dip correction (DMO).
- Offsets are taken from the header as-is; no coordinate-scalar handling.
- Offset interpolation cannot recover spatially aliased steep events (see the hold-out results above), and Spitz
  needs a regular lattice with consecutive traces.
- Auto-pick is a convenience for clean data. On dense or noisy data pick by eye and check the Dix panel.
- Multiples are not removed; picking the primaries leaves them visibly uncorrected.

## License

No licence has been chosen yet. Add a `LICENSE` file (for example MIT or Apache-2.0) before others reuse the code.
