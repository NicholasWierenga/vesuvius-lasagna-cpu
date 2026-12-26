# PHerc. 211 Linux CPU replay

Both three-shell runs completed on Ubuntu under WSL2, x86-64, CPython 3.12.3 and glibc 2.39. **The Linux coordinates do not reproduce the Windows optimizer trajectory exactly.** The measured fields did match an independent replay of Villa’s numerical kernel on the same Linux parents. These checks answer separate questions.

The test used the unmodified 30-file launcher archive (SHA-256 `66a632174ff69a5505941ffbab03e42e87521feb388669c4f163c2681ff373ea`), its pinned 46-file [Villa subset](SOURCE.md) at `54e1f07ad8097953035351f4b1db834ee1d59c99` and the existing local [bounded fixture](FIXTURE.md). The axis and all 6,048 compressed prediction chunks passed verification. Only the ordinary local data path ran, with no CT rendering, held evaluation, download or new source acquisition.

The existing isolated 21-package environment used the [Linux wheel lock](requirements-linux-cp312.txt). This follow-up checked the installed versions and read its prior installation receipts. It did not reinstall the packages or rehash the original wheel archives. The environment was on the Windows mount, and the source, inputs and outputs were in a case-sensitive Linux temporary directory. The two fits ran sequentially with Torch 2.16.0+cpu, a single numerical thread, GPU visibility disabled and `PATH=/missing`. A timing wrapper called the original scripts in separate Python processes and rejected Python-level attempts to make network connections or start child processes. Timings include per-process imports and exclude installation, input staging and the separate start generation.

**The pinned upstream log still says “first run may compile C++”.** This generic line precedes backend resolution. The launcher used binary wheels and its process-local libigl adapter. No compiler was used. The comparison separately invoked a previously built Windows reference binary.

## Run logs and local support

| Recorded measure | Barrier enabled | Barrier disabled |
|---|---:|---:|
| Adam updates | 6,000 | 6,000 |
| Process elapsed, s | 173.29 | 168.72 |
| Launcher elapsed, s | 153.91 | 150.75 |
| Process peak RSS, MiB | 418.8 | 425.5 |
| Gradient magnitude sample positions | 11,474,132 | 9,148,158 |
| Sample positions in each normal channel | 7,312,956 | 7,312,956 |
| Sampled lower corner, ZYX | 1997, 790, 722 | 1984, 790, 687 |
| Exclusive upper corner, ZYX | 2255, 1067, 988 | 2273, 1067, 1013 |

All three level-2 channels stayed within declared bounds [1920, 2368) × [736, 1120) × [672, 1056) in ZYX. Every requested export was present. All coordinates were finite, all seams matched exactly, and all ten stored grids matched their own receipt hashes. Peak RSS is from Linux `getrusage` in each launcher process. No audit rejection was recorded. These timings describe this one host and workload. The source checkout, environment location, cache behavior and platform differ from the Windows runs.

Both Windows exact replay commands exited with code 1. The enabled receipt differed at `effective_config_sha256`, `exports` and `fields`. The disabled receipt differed at the first two keys. Both actual optimizer processes exited with code 0. The [machine-readable Linux run summaries](linux-replay.json) retain both results.

## Coordinates and geometry

The same native UV addresses were compared on all five arrays in each run. These are Euclidean displacements in full-resolution voxels, including the duplicate seam column. No registration, alignment or seam adjustment was applied. Every generated position differed across platforms. The start was byte-identical. The same-index distances include movement along a surface.

| Array | Shape, rows × columns | Enabled median / p95 / maximum | Disabled median / p95 / maximum |
|---|---|---:|---:|
| Start | 6 × 17 | 0 / 0 / 0 | 0 / 0 / 0 |
| Intermediate 2 | 6 × 16 | 1.62 / 4.27 / 5.78 | 33.92 / 45.61 / 48.58 |
| Refined 2 | 6 × 16 | 2.00 / 4.99 / 8.84 | 185.81 / 214.70 / 219.93 |
| Intermediate 3 | 6 × 14 | 3.15 / 5.09 / 6.09 | 177.51 / 195.60 / 204.77 |
| Refined 3 | 6 × 14 | 5.20 / 9.04 / 9.95 | 70.31 / 106.29 / 118.32 |

A second check measured nearest distance from each final grid's vertices to the other run's uncapped side triangles. The larger of the two directional p95s for refined shells 2 and 3 was 5.25 and 6.49 voxels with the barrier, and 18.46 and 56.63 without it. No opposing paired face normals were observed. This comparison measures geometry, without establishing the anatomical correctness of either run.

## Matched input versus changed input

Villa constructs the second field from the newly refined shell. Replaying the two **Linux** parents through the existing Windows C++ numerical core and the Windows Python adapter gave the same byte hashes, shapes and active counts as Linux. The two independent Windows implementations differed at zero of 992,240 bytes for those parents. This checks field evaluation on identical geometry. It does not test the full Torch extension or prove optimizer equivalence.

| Field used to grow | Native shape ZYX | Bytes | Unequal by array index, Linux vs Windows fits | Linux nonzero | Windows nonzero |
|---|---|---:|---:|---:|---:|
| Shell 2 from the common start | 79 × 81 × 80 | 511,920 | 0 | 509,117 | 509,117 |
| Shell 3 from the first refined shell | 79 × 76 × 80 | 480,320 | 32,635 | 478,348 | 478,350 |

For shell 3, the corresponding array indices refer to slightly different world positions. The Linux grid origin moved by approximately (−1.767, −0.436, −0.062) native XYZ voxels. The maximum byte difference was 10 and 18 entries changed between zero and nonzero. Recomputing the two geometries on one common lattice still gave 27,834 differing bytes on the Windows lattice and 27,877 on the Linux lattice. No values were interpolated for this check.

The raw source config digest matched. The temporary effective config written with LF on Linux and CRLF on Windows yielded different hashes for identical JSON values. Re-encoding each with the opposite newlines reproduced the other digest. This explains the generated file hash alone. The cause of optimization drift was not isolated.

## What the barrier changed

| Measure | Linux enabled | Linux disabled | Windows enabled | Windows disabled |
|---|---:|---:|---:|---:|
| Sampled outside side area, 1 → 2 | 6.06% | 30.56% | 6.08% | 31.46% |
| Sampled outside side area, 2 → 3 | Below 0.1% | 29.80% | Below 0.1% | 38.93% |
| Area-weighted outside fraction | 3.16% | 30.20% | 3.16% | 35.02% |
| Seed miss, voxels | 72.66 | 23.23 | 72.66 | 11.59 |
| Closest catalog entry | 1 | 3 | 1 | 2 |

The enabled run had less sampled outside area, **but missed the assigned click by 49.43 more voxels on Linux**. The closest enabled entry was the supplied parent. The click was used after fitting. These are effects of retaining Villa's existing penalty on this example. [The sampled-area definition](ORDER.md) uses 64 centroid samples per triangle. At 16 samples, Linux enabled rates were 4.99% and 0%, and disabled rates 30.25% and 29.75%. Small percentages are sensitive to sampling.

An additional uncapped triangle-intersection check used the common interior Z interval 8064.16–8933.37. The first new shell crossed its parent throughout that interval in both arms and on both platforms, including with the opposite diagonal. On Linux its summed interior transverse crossing length was actually longer with the penalty (about 4,702 vs 3,530 native voxels, native diagonal). On the second transition the check found no enabled transverse crossing and about 6,137 voxels of crossing lines without the penalty. Absence of a detected intersection does not prove nesting. The [original limitations](EVIDENCE.md) still apply. This example cannot demonstrate better seed attachment, physical accuracy or a repaired winding.

