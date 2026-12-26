# What happens on the next shell restart?

The CPU launcher reproduced two fresh penalty fields and four decoded surfaces from a working native Villa build on **one Linux continuation**. Adding the resulting shells to the original catalog left the next operation unchanged on every tested click. A separate check showed why keeping earlier candidates matters.

## Reuse the example

Start with the enabled Linux run from [the setup and replay instructions](LINUX-INSTALL.md). Keep the same pinned software, axis, gradient channels, frame, and untouched parent. Set the shell variables in that guide first. Use new output directories, outside all inputs, in a fresh CPU process. The small fixture is sufficient for this specific continuation.

```bash
"$py" -B -s run.py --lasagna "$src" --input "$vol" \
  --start-shell "$work/on/catalog/shell_0003.tifxyz" \
  --count 3 --inwards --out "$work/restart"
"$py" -B -s check_restart.py "$work/restart"
```

The check compares selected receipt fields, including the two field digests, and decodes all five stored XYZ arrays against [the Linux reference](restart-reference.json). It expects the same starting geometry and exact float32 results. An operating system, library, CPU or optimizer change can cause disagreement. Do not replace the reference on failure. The script does not repeat the native compilation or the downstream test.

The two fits below used the [earlier launcher](https://github.com/NicholasWierenga/vesuvius-lasagna-cpu/tree/fd7753b27a2e817c87dcb3ab6c50c075573a5374) for the bridge comparison. That version predates the fractional-pitch prefetch and large-index corrections. It used a scale of 1. The [current cold-cache checks](VERIFY.md#cold-cache-check) use synthetic inputs. No second attempt or selection of a better restart was made.

## One dependent continuation

The input was shell three from the [enabled Linux example](LINUX-RESULTS.md). It had 6 rows and 14 columns, including the repeated seam. Its ancestor is a generated radius-500 cylinder in the bounded PHerc. 211 example. Villa resets the shell index and estimates width again on a restart. This is a continuation from a fitted parent, distinct from uninterrupted growth or an independently traced surface.

1. The first run used Villa's [unmodified cylinder entry point](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/cyl_init_tool.py), compiled `vc_reader` and its genuine [Torch C++ distance field](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/cyl_sdf_volume_ext.cpp) with Eigen 3.4.0 and libigl 2.6.0 headers. The options were the pinned `configs/init_cyl.json`, local input manifest, original parent, CPU, inward and three shells including that parent.
2. The second used the bridge command above, Python Zarr and libigl 2.6.3 wheels, with no compiler available to the fit process. Reading the outputs for comparison still used the compiled native reader.
3. Both processes ran sequentially on one Ubuntu WSL2 x86-64 system. They used the same 6,048 verified input chunks, ordered channels, Python 3.12.3, PyTorch 2.16.0+cpu, NumPy 2.5.5, SciPy 1.18.1, float32, seed 0, one numerical thread plus helpers, CPU affinity 0–3, normal compilation disabled and the previous-shell penalty of 100. Each child had 1,000 growth and 2,000 refinement steps. Neither fit received evaluation clicks. Filesystem placement, helpers and startup costs differed, so no speed conclusion follows.

The native trace recorded 20,614,490 forward visits, zero unsupported consumed corners, and 63 out-of-bounds prefetched regions that went unused. The sparse backward sampler was not exercised. On both routes the observed level-2 support was ZYX [1996,2256) × [817,992) × [730,978). Each normal channel had 5,968,032 positions on both routes. Gradient-magnitude counts **differed**, at 8,678,426 native and 8,522,774 bridge. A difference in reuse of temporary samples could account for the totals. The logs cannot establish its cause.

| Check | Recorded result |
|---|---|
| First and second field | 474,000 and 461,760 uint8 values equal. Active counts 472,330 and 460,400. |
| Field inputs | The capped vertices and faces matched. Native lattice parameters were reconstructed from the wrapper values. Bridge fields also matched an independent reconstruction from the saved parents. |
| Growth and refinement at 1,000, 3,000, 4,000 and 6,000 updates | All 300 stored XYZ triples including seam columns matched bit for bit. The two children were 6 × 13 and 6 × 12. |
| File encoding | The 12 individual TIFF files differed in encoding. The four metadata documents differed by UUID. Comparisons use decoded float32 XYZ, independently checked on readback. |

## The next operation

The stock Linux reader and shell index selected a triangle for each of the five development clicks from [issue 3069](https://github.com/ScrollPrize/villa/issues/3069). After native trim and crop, the test constructed the initial geometry with [Villa's fit workflow](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/fit.py#L2027-L2153) and stopped before optimization. We tested the full catalog, the last parent with its new children, and each successive prefix. Requested sizes were 2,048 × 1,024 and a diagnostic 768 × 512, with mesh step 50.

All 160 requests returned finite grids. All 80 native/bridge pairs matched on selection, crop, mask and materialized coordinates. These were repeated operations, with **24 distinct coordinate grids**. Each of the 80 larger requests delivered 18 or 20 of 22 requested rows. Every delivered position was valid. None of the five clicks selected either new final shell. There was no new usable crop on any of the four primary clicks, and the previously inspected click also stayed unchanged.

### Keep earlier candidates when restarting

The restart folder includes the last parent and its two children. It omits the first two shells of the prior run. Passing only the restart folder to the next tool removes choices from the search. This additional comparison was made **after** the preregistered check above. It compares two options for the same downstream step. Distances are to the nearest triangle, in full-resolution voxels.

To preserve the earlier candidates, use the [optional catalog tool](catalog-addon/README.md) from the repository root. The new folder holds a copy of all five finals and a history file. Both earlier runs stay in place.

```bash
"$py" -B -s catalog-addon/preserve.py --previous "$work/on/catalog" \
  --restart "$work/restart" --out "$work/combined"
```

| Click | Nearest original shell in combined catalog | Original or combined distance | Restart alone | Rows, combined / restart |
|---|---:|---:|---:|---:|
| s0, previously inspected | 1 | 72.66 | 108.36 | 20 / 18 |
| s1 | 2 | 77.05 | 114.49 | 18 / 18 |
| s2 | 1 | 43.20 | 103.54 | 18 / 18 |
| s3 | 2 | 91.08 | 129.68 | 18 / 18 |
| s4 | 1 | 55.10 | 115.77 | 18 / 20 |

Keeping all earlier candidates recovered the earlier grids in this example. The last click lost two rows relative to using the restart alone. A search over a superset can only improve or tie the nearest distance. Manually retaining the same finals in the same order gives the same choices. A closer triangle is insufficient evidence that the surface belongs to the right piece of papyrus.

This is a software compatibility test within a single development lineage. It establishes no improvement in unwrapping, ink detection, anatomical accuracy or the number of useful new shells. [Attribution and data terms](NOTICE.md) apply. AI agents completed the work without human technical review.
