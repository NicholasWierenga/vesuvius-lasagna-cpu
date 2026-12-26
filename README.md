# Run Lasagna shell growth on CPU

**Choose your platform.** [Windows x64](#set-up-on-windows-x64) · [Linux x86-64 and WSL2](LINUX-INSTALL.md) · [Windows measurements](EVIDENCE.md) · [Linux measurements](LINUX-RESULTS.md) · [Restart comparison](RESTART.md)

Both tested setups completed the two 6,000-step runs with prebuilt Python packages. The resulting meshes differed across platforms. On each system the penalty calculation matched a compiled reference for that run’s own input geometry. Check the geometry, selected shell and downstream crop again after refitting. Keep the source identifier and receipt with the exported files.

Continue a wrapped TIFXYZ shell or initialize a new one with [Villa's cylinder optimizer](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/cyl_init_tool.py). The launcher reads local Lasagna Zarr channels through Python and uses the libigl wheel to compute Villa's existing previous-shell penalty. No C++ build, Eigen headers, CUDA or compiled `vc_reader` installation is needed in the tested Windows setup.

The main result is **a working startup path**. In a PHerc. 211 example, the two live Windows fields matched 992,240 independently recomputed C++ bytes. The penalty reduced sampled outside area from about 35% to 3%, yet the closest shell was **61 voxels farther from the assigned click**. The new surface still crossed its parent. [Read the comparison and limits](EVIDENCE.md) before using any resulting catalog.

This is an external research tool for one pinned source version. Codex and delegated AI workers developed the implementation, ran the checks and drafted the documentation. No human review or upstream endorsement is implied.

## Set up on Windows x64

Use a short local directory, CPython 3.12 x64 and PowerShell. The pinned wheels total about 215 MB and the tested isolated environment took about 826 MB after installation. Keep data and work directories outside version control. Use a new output path per run.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --require-hashes -r requirements-win-cp312.txt
& $py -m pip check
New-Item -ItemType Directory -Force local
& $py -B -s pin.py --fetch local/villa --check-deps
```

Already have the pinned checkout? Run `pin.py PATH_TO_VILLA/lasagna --check-deps` instead and substitute that directory in later commands. [Source verification](SOURCE.md) checks the 46 required files. Only use a trusted checkout and a clean import path.

## Run the PHerc. 211 example

This uses noncommercial [Vesuvius Challenge data](https://scrollprize.org/data#licenses). The explicit fetch requests 6,056 small public objects, about 154 MB before headers. A [local mirror](FIXTURE.md) can supply the same bytes. The example uses the official axis and preprocessed gradient channels. It contains no CT renderings, ink or winner tracing. The launcher and scoring commands work offline once the sources and fixture are available.

```powershell
& $py -B -s prepare_fixture.py local/fixture --fetch
$vol = "local/fixture/PHerc0211.bounded.json"
$src = "local/villa/lasagna"
& $py -B -s make_example.py --lasagna $src --input $vol --out local/start
& $py -B -s run.py --lasagna $src --input $vol --start-shell local/start --count 3 --inwards --seed 3139 4020 8499 --out local/on
```

The measured CPU example took about four to five minutes after setup, with about 401 MiB peak process working set in one replay. The first shell is a deliberately unoptimized, axis-centered example with radius 500 and nominal pitch 200 in full-resolution voxels. The seed is the public development click from [issue 3069](https://github.com/ScrollPrize/villa/issues/3069). It is used **only after fitting** to report the closest uncapped triangle. It does not guide the fit. The count includes the supplied start.

The useful outputs are `local/on/catalog`, `local/on/intermediate` and `local/on/receipt.json`. A resumed run puts a four-file copy of the original under `shell_0001.tifxyz` and preserves its metadata. Use the catalog ordinal when the source's own ordinal differs. Only final shells go into the catalog. Point `--init-shell-dir` at that directory in a compatible Villa installation after review. The tiny source subset is for cylinder growth only.

**Continuing from the last final of another run?** A new catalog omits earlier candidates. Follow the [catalog preservation guide](catalog-addon/README.md) to carry them into a new, separate directory alongside the latest finals. In a [Linux restart](RESTART.md), five clicks selected earlier candidates when the full history was available. Replacing the previous folder with the restart alone would have made all five fall farther from the nearest available triangle.

For the published comparison, run the same job with the existing penalty disabled and compare the two catalogs. This isolates the effect of that term. Keep it enabled for normal use.

```powershell
& $py -B -s run.py --lasagna $src --input $vol --start-shell local/start --count 3 --inwards --seed 3139 4020 8499 --baseline-no-barrier --out local/off
& $py -B -s order.py --barrier local/on/catalog --disabled local/off/catalog --direction inward --count 3 --seed 3139 4020 8499 --output local/comparison.json
```

## Use your own local data

Supply a trusted, complete v2 `.lasagna.json` manifest, the matching umbilicus JSON, and separate 3D uint8 Zarr arrays for `nx`, `ny` and `grad_mag`. Each group names one local array in global ZYX order. Use direct paths, no links, junctions, remote manifests or concurrent writers. Ordinary Zarr stores treat missing chunks as fill. An incomplete copy can look valid. Only the bundled bounded example verifies every compressed payload. Keep all generated work outside the source tree, input arrays and any previous shell.

- For continuation, use `--start-shell` with a complete, wrapped directory containing `x.tif`, `y.tif`, `z.tif` and `meta.json`. The three planes must be single-page float32. The last column repeats the first. Match the reconstruction and units. The code can check volume identifiers only where recorded. Check the pitch too. The tested continuation used approximately 200 native voxels per edge.
- For a fresh cylinder, replace `--start-shell …` with `--z-range LO HI` in full-resolution coordinates. This path starts at Villa's configured radius, which can need a much larger data volume. Do not use the small bounded example for a fresh default cylinder.
- The count includes the starting shell. `--inwards` overrides the outward JSON default before Villa creates the stages. Omitting it keeps outward growth. Inward growth penalizes samples outside the previous shell.
- `--pool-mib` bounds live sparse pools only. Other arrays, fitting state and Python consume additional memory. Run each command in a new process.

A failed run does not publish a final catalog. A forcibly stopped process may leave a temporary staging directory. Use the final folder only when `receipt.json` says `complete`. This confirms the computation and file checks. It does not establish anatomical validity, nesting, a usable seed or a repaired winding.

### Coordinate contract

Use Villa's full-resolution base XYZ frame for the shell planes, the umbilicus, `--seed X Y Z` and both `--z-range LO HI` endpoints. The launcher passes those coordinates through unchanged. It accepts only starting shells with unit `export_coordinate_scale` or no such tag. Verify the source, target and units independently. An exporter may already have applied the recorded factor to the coordinates. Do not apply it again or remove the tag to get past the check. The two `scale` values in shell `meta.json` describe UV pitch.

For each dimension N of the v2 manifest's `base_shape_zyx`, the full-resolution size is `int(N * float(source_to_base))`, in reverse order for XYZ. The multiplier defaults to 1. This follows [Villa's extent calculation](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/fit_data.py#L1188-L1220). At N = 1,024, a multiplier of 2 gives 2,048, and 0.5 gives 512.

- The diagnostic seed is a continuous position. Each component must be at least zero and strictly below its size, including after the native float32 conversion.
- LO and HI are **inclusive voxel-center coordinates**. Require `0 ≤ LO < HI ≤ size_z − 1`. Villa makes a span shorter than one voxel a full voxel wide about its midpoint. The resulting endpoints must remain distinct and inside the volume after float32 conversion.
- A valid volume coordinate does not guarantee data support. The level-L array has `ceil(N / 2**L)` samples on that axis and spacing `2**L * source_to_base`. The separate interpolation check requires the derivative corners to be available. A missing Zarr chunk may still read as fill.

Scale conversion was tested against native v2 metadata and synthetic boundary cases. The measured PHerc. 211 fits used `source_to_base = 1`. No optimizer performance claim is made for other factors.

See [data and software credit](NOTICE.md), [area measurement](ORDER.md) and [verification commands](VERIFY.md).
