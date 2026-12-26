# Check local shell order

This CPU tool compares two local Lasagna shell catalogs that start from the same XYZ grid. It measures how much of each new shell lies on the wrong side of its predecessor. It can also report how close either catalog comes to a supplied seed. It does not fit a shell, judge physical sheet identity or establish a speedup.

## Run

Run the following commands from the directory containing `order.py`. The tested environment used Python 3.12, `libigl==2.6.3`, `numpy==2.5.5` and `tifffile==2026.12.12`. The Python module name for libigl is `igl`. Some compressed TIFFs also require imagecodecs. The tool has no network or GPU dependency.

```text
python -B test_order.py
python -B order.py --barrier on/catalog --disabled off/catalog --count 3 --direction inward --output inward.json
```

Replace the two catalog paths with the corresponding launcher outputs. For three shells, each directory must contain `shell_0001.tifxyz`, `shell_0002.tifxyz` and `shell_0003.tifxyz`. Each shell folder must have finite, equally shaped `x.tif`, `y.tif` and `z.tif` arrays with a duplicated final wrap column. Count includes the common start. Intermediate exports are ignored. A missing ordinal, a different start after native float32 loading, or an existing output stops the comparison. Use a fresh JSON path outside both catalogs.

For outward growth, change the expected direction. This also works as a negative control on an inward pair because it swaps which side is flagged and retains the same traversal.

```text
python -B order.py --barrier on/catalog --disabled off/catalog --count 3 --direction outward --output outward.json
```

For files numbered in reverse growth order, add `--reverse`. This reads 3, 2, 1 and requires that both highest-numbered shells are identical. Use the actual expected direction of the traversed sequence. Most launcher outputs already start at 1 and should omit this option.

```text
python -B order.py --barrier reverse-on/catalog --disabled reverse-off/catalog --count 3 --direction inward --reverse --output reversed.json
```

To include nearest side-triangle distances for one or more known seeds, add `--seed X Y Z` in the same native coordinate frame. For example, the following uses a synthetic XYZ point. The JSON contains per-seed distances in argument order. Keep the report local when it contains sensitive measurements.

```text
python -B order.py --barrier on/catalog --disabled off/catalog --count 3 --direction inward --seed 275 200 200 --output seeded.json
```

## Interpret the report

- `transitions[i].fine.side` uses 64 equal-area subtriangle centroids per nondegenerate side triangle. `coarse` repeats with 16. Each sample carries its share of the original triangle's true 3D area. Areas use square native voxels. A small excursion can vanish at the lower density.
- The predecessor is closed with mean-center end fans following [Villa's cylinder convention](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/cyl_sdf_volume.py). Direct libigl AABB queries give distance. Oriented winding above 0.5 means inside. Signed distance is positive outside. Distances at most 0.0001 voxels from the boundary count separately as contact. Inward growth flags outside area and outward growth flags inside area. The pooled fraction weights both numerators and denominators by area.
- `core` excludes nearest-cap samples and points outside the open common axial interval. A null core has no usable area. Nonbinary winding means a deviation greater than 0.001 from both 0 and 1. This separate warning can overlap the side classifications.
- `shells` reports signed volume, seam mismatch, edge consistency, degeneracy, cap direction and end-ring Z spans. A supplemental angle check counts shared nondegenerate side edges whose oriented face normals turn by at least 90 degrees. Such edges may be genuine creases. This check does not alter the order measurements. No warning can certify freedom from self-intersection.
- The optional nearest distance uses uncapped side triangles. `first` reports the start alone and `best` takes each seed's minimum over all shells. `paired` reports barrier minus disabled. A closer seed can coexist with worse shell order. Check both results before interpreting either.

The comparison assumes matched data, frame, settings, growth direction and intended count. The script can verify identical starting coordinates but cannot reconstruct how either optimizer run was configured.

