# What the CPU bridge reproduced

**The contribution is a way to run Villa's existing shell-growth computation without building its C++ extension.** On the tested Windows machine, a clean Python environment lacked the compiled `vc_reader` module and the headers Villa requires to build its cylinder field. The bridge used local Zarr reads, tifffile and the prebuilt libigl Python wheel. The original Villa optimizer, model, shell progression and previous-shell objective came from [the pinned source](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna). The Python adapter replaces the violation-depth field computation and I/O in this process only. It is separate from the [prediction-distance encoding defect](https://github.com/ScrollPrize/villa/issues/3069) and its [proposed correction](https://github.com/ScrollPrize/villa/pull/3071).

## Windows field comparison

Each live digest below covers an unsigned byte raster in contiguous ZYX storage. Input shells were the example's starting tube and the first refined shell. Duplicate seam columns were removed before Villa's own cap construction. The lattice used a 64-voxel step, 2,000-voxel depth limit, chunk size 8, deep interpolation 10 chunks and blending width 2 chunks. Inward growth uses the outside mode.

| Field used to produce | Shape ZYX | Bytes | Differing bytes | SHA-256 |
|---|---|---:|---:|---|
| Shell 2 | 79 × 81 × 80 | 511,920 | 0 | `c5b3e1b0b117ee4e45b0c265a31e168365c297c16f312413a85e887266614721` |
| Shell 3 | 79 × 76 × 80 | 480,320 | 0 | `fddcf38c748ecff671a3b90084f5cf7e46aee17a659876ea596143d75371f263` |

A separate AI worker compiled the [Villa numerical core](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/cyl_sdf_volume_ext.cpp) behind an array interface and replayed these inputs twice. The compiled comparison was outside the user workflow. The hashes match the fields recorded inside the running launcher. This tests the numerical kernel on two inputs. It does not establish compatibility with the complete Torch extension, speed superiority or equality on all meshes. The compiler-free package includes comparison digests but no compiled reference binary.


## Effect of retaining the existing barrier

The example runs the stock `init_cyl.json` growth stages on a bounded PHerc. 211 region. We set the native cylinder normal calculation to eager CPU execution and use compact chunk prefetch in both arms. The direction in the unmodified JSON is outward. `--inwards` overrides this before stage creation. Runner receipts distinguish the JSON hash from the effective direction. Each continuation uses 1,000 grow plus 2,000 refine updates per new shell. Both arms completed 6,000 updates without losing any assigned output. The comparison zeroes the existing `cyl_outside` coefficient instead of invoking the field. It is an ablation of Villa's method.

| Measurement | Existing barrier via bridge | Disabled barrier |
|---|---:|---:|
| New side area outside parent on 1 → 2 | 6.08% | 31.46% |
| New side area outside parent on 2 → 3 | Below 0.1% | 38.93% |
| Combined outside area, weighted by side area | 3.16% | 35.02% |
| Nearest shell triangle to the public click | 72.66 voxels | 11.59 voxels |
| Nearest catalog entry | Supplied parent | Shell 2 |

**The barrier catalog missed the click by 61.07 more voxels.** Include the starting shell in both catalogs. The seed lookup measures the nearest point on a triangle of the uncapped side, using Villa's diagonal. It does not measure physical layer correctness or drift after fitting. The enabled first transition still crossed its parent throughout the checked interior height intervals. Lower outside area does not imply fully nested shells.

The sampled-area method uses 64 subtriangle centroids per triangle with every new side face included. At 16 centroids, the two enabled rates were 4.91% and 0%, compared with 31.39% and 38.97%. Another numerical review using interior sections gave about 3% vs 33%. Changing the triangulation reduced that first estimate to about 2.6%. Caps, interpolation and quadrature matter. In a signal-free control, shrinking each radius by a factor of 1.1 per step gave zero outside area and a 12.27-voxel seed miss. Do not rank anatomical accuracy by these percentages.

## Failure cases and installation limits

This is a single development example chosen to exercise a missing dependency on an ordinary CPU. It starts from an analytically initialized tube at a pitch close to the growth preset's 200 voxels. An earlier radius-500 tube sampled at about half that pitch produced overlapping ends and winding ambiguity in later steps. Its no-penalty comparison exceeded the local support budget. Those runs are excluded from the pitch-matched numerical comparison. They warn against using the output without inspecting it.

Without the adapter, a stock import in our isolated wheel environment failed on missing `vc_reader`. The ordinary Villa build path separately reported missing libigl and Eigen headers. The bridge uses CPU binary wheels, including compiled numerical libraries. “No compiler needed” refers to installing and running this path with those wheels. The measurements here are from Windows. The separate Linux replay used its own CPU wheel lock. Neither experiment tested the full Villa installation or the stock Torch extension build.

The [original report's environment](https://github.com/jonmarrs/vesuvius-autoresearch/blob/6f68c0b836c9428d9e2ebbb7e44b3c38978ad13c/repro/villa_2880_init_snap/README.md#L106-L112) used libigl 2.5.0. [Villa documents libigl 2.6 or newer](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/README.md#L294-L296) with Eigen. The original build failure does not establish a failure with supported headers. The launcher used the prebuilt 2.6.3 Python wheel.

The 46-file pin was downloaded and checked on a clean source tree. The data preparation tool reconstructed the bounded fixture from a local copy of the public objects. Both public metadata reads were reproduced through its HTTPS client. The entire online fixture download was not repeated through that final client. A separately bounded reader had already obtained and verified the same objects. Optional sample plots and unrelated data products are not fetched.

The launcher uses a one-process adapter to the CPU sampler. Only containing chunks are prefetched and each retains its one-voxel interpolation border. Pool-residency and declared support checks run before native sampling. This changes storage access. It leaves the native sampler, gradients and updates in place. The measured fields and geometry checks cover the example. For a complete local volume, an absent Zarr chunk can legitimately represent the fill value. The tool cannot distinguish this from incomplete transfers without an external integrity record.

## Reproduction cost

On Windows x64, CPython 3.12.16, Torch 2.16.0+cpu, libigl 2.6.3 and one numerical thread, three enabled runs took 237–295 seconds. In one measured replay the launcher took 237.23 seconds, including 222.95 seconds inside optimization. Windows GetProcessMemoryInfo in the fitting process reported a peak working set of 420,917,248 bytes (about 401 MiB). The launcher's 89,888,248-byte live sparse-pool estimate is only part of that memory. Timing excludes installation, fetching the fixture and start generation. Other jobs shared the host. The numbers are setup measurements for this small case, not requirements for a whole scroll.

We installed 21 binary wheels in a clean Python environment, used a source tree consisting of the 46 pinned files and reproduced the enabled example. The five registered XYZ arrays (one starting shell, two intermediate and two final shells) and both in-process field hashes matched the recorded example. The matched zero-penalty result reproduced its own registered coordinates. The seed lookup uses the native shell index after the optimization. A separate numerical check confirmed that a nearest-vertex shortcut would select the wrong shell in the disabled catalog.
