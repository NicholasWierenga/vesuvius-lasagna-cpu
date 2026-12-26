# Preserve earlier Lasagna shells after a CPU bridge restart

A resumed bridge run starts a new catalog at ordinal 1. It copies the supplied parent and adds the new final shells. An older candidate that is absent from this folder cannot be selected by the [Villa shell index](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/init_shell_index.py#L368-L383).

`preserve.py` stages a separate catalog containing every earlier final, followed by the new finals. It checks the parent join and copies the coordinate files and metadata byte for byte. To undo the switch, point the consumer back to its prior directory. Both original runs remain in place.

## Use

Use the bridge environment with Python 3.12, NumPy and tifffile. Both runs must be completed `--start-shell` runs of the CPU bridge pinned to Villa `54e1f07`. In the example below the earlier run is `first`, and the later one is `next`. The supplied start of `next` must be the exact last final of `first`. Use direct local paths without `..` and choose a fresh directory outside both inputs.

```sh
python preserve.py --previous first/catalog --restart next --out combined
python test_preserve.py
```

After review, use `--init-shell-dir combined/catalog` with the compatible native consumer. For another restart, use the last final in `combined/catalog` as its start, then pass `--previous combined/catalog`. Keep `history.json` beside `catalog` and keep all prior runs for verification.

If `first` contains three finals and `next` contains the parent plus two refinements, the resulting order is as follows.

| Output ordinal | Origin |
|---|---|
| 1–3 | Unchanged finals 1–3 from the earlier run |
| 4–5 | Finals 2–3 from the restarted run |

The new copy of the starting parent is omitted. The original `cylinder_shell_index` and any local names or UUIDs inside `meta.json` stay unchanged. They can repeat across restarts. Use the directory ordinal and `history.json` to identify each source. No interim shell is promoted. If the bridge receipts, scale, seam, frame indicators or parent do not agree, the command refuses to publish the combined directory. Duplicate decoded charts are refused. An interrupted process can leave a temporary or empty directory. Never reuse a destination.

## What to verify

Use stable inputs on a trusted local filesystem. The tool reads and copies each final, so budget disk space for another full catalog. The loader requires exact matching manifest and axis digests. These and the local receipts cannot establish that two directories still contain the same original measurements. Metadata or receipts changed before inventory cannot always be detected. This tool checks consistency, and supplies no authentication of untrusted input. Verify that both runs use the same specimen, frame and data. Inspect each selected surface, requested dimensions and delivered rows. The consumer can still choose another shell or reject a crop.

## Evidence and limitations

This add-on followed a **negative** incremental-use test on one restart of an existing PHerc. 211 Linux demonstration. The new refinements changed none of the four primary selections or the known repeat. The comparison with the bare restart catalog was a separate, post-hoc check. The bare catalog lost the older two candidates and changed all five selected grids. Keeping history restored the previous five grids in this case. At the requested width of 2,048 and height of 1,024 voxels it restored two rows on the repeat but returned two fewer rows on one primary click compared with the bare restart. Every large crop delivered fewer than the requested 22 rows. A larger catalog can yield a closer triangle simply because it contains more candidates. These observations do not establish sheet identity or fitting accuracy.

The same ordering is possible through careful manual copying and renaming. The script adds parent verification, refusal checks and a record of the source of each entry. The bridge and this command can run without a local C++ build. The measured stock crop and model handoff required the compiled Villa reader. No full downstream fit was tested. This software was developed and checked by Codex and delegated AI workers. No maintainer or operator endorsement is implied. Synthetic tests contain no public specimen data.
