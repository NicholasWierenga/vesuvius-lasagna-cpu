# Verify a run

The exact receipt checks below target the measured Windows environment. Use the pinned source fetch or LF checkout. For Linux use [the Linux reproducibility guide](LINUX-INSTALL.md) and its separate diagnostics. The historical Windows and Linux studies predate the expanded checks for scaled inputs. Both used a scale of one.

Run commands from the directory containing `run.py`. The PowerShell variables below match the [example](README.md). Use the isolated Python 3.12 Windows environment.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:LASAGNA_SOURCE = (Resolve-Path local/villa/lasagna).Path
$env:CHECK_BOUNDED_MANIFEST = (Resolve-Path local/fixture/PHerc0211.bounded.json).Path
& $py -B -s test_fixture.py
& $py -B -s test_launcher.py
& $py -B -s test_order.py
& $py -B -s test_field.py $env:LASAGNA_SOURCE
& $py -B -s test_compact.py $env:LASAGNA_SOURCE
& $py -B -s check_example.py local/on
& $py -B -s check_example.py local/off --disabled
```

The first three suites comprise five fixture checks, thirteen launcher groups and three area checks. The optional fixture test needs the variable above. The launcher tests use real local I/O and a small simulated optimizer driver, including incomplete outputs, late abort, bad stage labels, failed coverage and termination before publication. Hard termination can leave a temporary folder. The field test checks 330,888 encoded values on artificial prisms against a separate analytical calculation. Five optional pin tests in `test_pin.py` use pytest, which is outside the runtime environment.

The launcher's scale tests exercise both seed and interval preflight through a simulated driver. They cover fractional factors, reversed XYZ order, truncation, the exclusive seed boundary, the inclusive upper Z endpoint, float32 rounding and the native minimum cylinder height. New receipts include `source_to_base` and `volume_extent_fullres_xyz`. The earlier unit-scale examples predate these two informational fields.

### Cold-cache check

Run `test_compact.py` in its own process. It compares Villa's original CPU prefetch against the compact loader using generated input bytes. All 28 cases matched the returned values, differentiable samples, XYZ gradients and required cache slots. The test also checks a repeated request and the refusal of a missing slot. It runs the stock controls before installing the process-wide compact prefetch.

The [previous release](https://github.com/NicholasWierenga/vesuvius-lasagna-cpu/tree/fd7753b27a2e817c87dcb3ab6c50c075573a5374) could stop at a fractional chunk boundary. For example, with pitch 1.7 and X = 54.4, inverting a rounded pitch put the point just below sample 32. The sampler rounded the inverse instead and landed just above 32. This requested different cache slots. The guard stopped the run before consuming a missing slot. The compact loader now uses the original pitch and the sampler's order of operations. Its coverage check retains the mathematical and padded interpolation footprints, using integer tap offsets after native slot selection. Both sides of the half-open interval are checked even at very large indices.

The last two commands are **exact sample replays**, not portable accuracy tolerances. They compare the original, two intermediate and two refined XYZ arrays in each run, plus selected receipt fields including the live field hashes, against `example.lock`. The hashes cover native float32 XYZ arrays in row-major order. Random export UUIDs, timing and folder names are excluded. Different math libraries or processors can change optimization trajectories. A mismatch means the exact replay was not confirmed. Inspect the unrounded measurements instead of replacing the lock.

`receipt.json` records CPU pool reservations, optimizer update count, source digest, input manifest and axis hashes, sampled bounds and field hashes. Its sparse-pool counter does not measure total memory. An ordinary full input manifest does not authenticate the contents of every array. Neither receipt nor file hash is a signature. Keep the original inputs for verification.

