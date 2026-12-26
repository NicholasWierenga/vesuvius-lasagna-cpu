# Reproduce the bounded PHerc. 211 example

These three Python scripts use the Python 3.12 standard library. They contain checksums and a selection of public object keys. Keep the downloaded material and derived files private and outside the code repository.

## Prepare one local directory

Use a new directory on a local disk. Allow about 200 MB for the compressed export and filesystem overhead. Run from the directory containing the scripts.

If you already have a local mirror of the [official open-data bucket](https://scrollprize.org/data#data-repositories), point `--mirror` to the directory containing `PHerc0211/`. It must contain the original, unchanged object bytes for the selected keys.

```sh
python prepare_fixture.py /private/fixture211 --mirror /local/public-bucket
```

Alternatively, this explicit option retrieves the selected objects directly over anonymous HTTPS. Check the data terms below before using it.

```sh
python prepare_fixture.py /private/fixture211 --fetch
```

The fetch uses one connection at a time. A clean replay requests 6,056 objects totaling 153,719,729 response-body bytes. The limits including retries are 6,250 GET attempts and 164,000,000 reserved successful-response bytes. Headers and network overhead are extra. The script refuses redirects, unavailable keys and changed inputs. The destination appears only after all checks pass. A failed build discards staging files. There is no automatic download, fallback to bulk transfer or implicit update of an existing directory.

## Check before launch

```sh
python fixture.py /private/fixture211/PHerc0211.bounded.json
python -B test_fixture.py
```

The first command verifies the complete local export offline. It rejects extra files, missing chunks, linked paths, altered metadata, changed payloads or any other manifest. The expected manifest SHA-256 is `38ed9a408bab65e603bdff2d2996af91af9ef6ad37b08a4d3bf8b06d83b9d32b`. To exercise the optional real-file test, set `CHECK_BOUNDED_MANIFEST` to the same direct manifest path. That test simulates read errors without writing to the example.

Call `from fixture import verify` and then `verify(manifest_path)` before the launcher's bounded loader opens any array. Use an unchanged directory for the duration of the run. Verification authenticates bytes against the bundled digests at check time. It cannot guard subsequent writes by another process.

**Use only the coverage-aware bounded loader.** Ordinary Zarr clients silently synthesize fill values for missing chunks. Leave the `.bounded.json` name intact. The loader must check every trilinear sampling stencil against the declared half-open ZYX coverage. Use a separate output directory.

## What the checks cover

The [official Lasagna v2 manifest](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/representations/predictions/lasagna/20250821151803-lasagna-20260419180421/PHerc0211.lasagna.json) identifies reconstruction 20250821151803. The export retains the original [umbilicus](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json) and three prediction arrays at level 2. Native spacing is 9.362 µm and level 2 spacing is 37.448 µm. Array indices remain global. The export filters `nx`, `ny` and `grad_mag` to the registered public chunk keys in `fixture.py`, retains original compression and adds explicit coverage markers to the derived manifest and headers. The directory stores 2,016 objects per channel. Checks use exact SHA-256 hashes for the axis and manifest. The verifier also hashes a sorted inventory of headers and one ordered inventory for each channel. Each inventory line binds the relative key, byte length and SHA-256 of the original bytes.

This is a reproducibility example for local execution. No winner surface, CT volume, validation labels or optimizer results are distributed. A successful check establishes file identity and coverage metadata. It provides no evidence of scientific accuracy.

## Data credit and terms

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge.

Follow the [official data terms](https://scrollprize.org/data#licenses), including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless a specific asset states otherwise. Retain attribution, the license link and a description of modifications with any permitted sharing. The data terms apply separately from the software license. Codex and its delegated AI workers prepared these scripts and documentation.
