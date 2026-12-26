# Linux CPU setup and paired replay

Use **x86-64 Linux, CPython 3.12 with venv and pip, and glibc 2.28 or newer**. This lock targets the standalone shell launcher. The [full Villa development environment](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/README.md) has different requirements.

Run the commands in one Bash session from the directory containing `run.py` and [the Linux lock](requirements-linux-cp312.txt). Use a case-sensitive Linux filesystem, especially on WSL2. On a Windows-mounted directory, different spellings of the same name can bypass path containment checks. Use direct, link-free paths with consistent capitalization and keep every output outside all inputs. The 21 wheels total about 302 MB and unpack to about 1.07 GB before environment overhead. Allow additional space for the optional example and outputs.

```bash
set -euo pipefail
work="$HOME/lasagna-cpu"
mkdir -p "$work"
python3.12 -m venv "$work/venv"
py="$work/venv/bin/python"
lock=requirements-linux-cp312.txt
src="$work/villa/lasagna"
vol="$work/fixture/PHerc0211.bounded.json"
```

## Install the wheels

For an **online install**, use the Linux hashes and the pinned [PyTorch CPU wheel](https://download.pytorch.org/whl/cpu/torch/).

```bash
"$py" -m pip install --only-binary=:all: --require-hashes -r "$lock"
"$py" -m pip check
```

For an **offline install**, first stage wheels on a connected machine with the same target platform and Python version. The original lock contains a direct HTTPS URL for Torch. **`--no-index` alone still permits that URL.** Create a separate local lock that keeps every hash and replaces only the URL with its exact version.

```bash
"$py" -m pip download --only-binary=:all: --require-hashes -r "$lock" -d "$work/wheels"
sed -E 's|^torch @ https://[^ ]+ |torch==2.16.0+cpu |' "$lock" > "$work/offline.txt"
```

Transfer `wheels/` and `offline.txt` to `$work` on the offline machine. Keep the literal plus sign in the local Torch wheel name, for example `torch-2.16.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl`. Create its own venv as above, then install locally.

```bash
"$py" -m pip --isolated --disable-pip-version-check install --no-index \
  --find-links "$work/wheels" --only-binary=:all: --require-hashes -r "$work/offline.txt"
"$py" -m pip check
```

## Prepare source and optional example

Acquisition is explicit. The first command below fetches the [46 pinned Villa files](SOURCE.md) into a new directory. Run the second only for permitted noncommercial use of the [PHerc. 211 example](FIXTURE.md), about 154 MB across 6,056 objects. See [data terms and credit](NOTICE.md).

```bash
"$py" -B -s pin.py --fetch "$work/villa" --check-deps
"$py" -B -s prepare_fixture.py "$work/fixture" --fetch
```

Offline, supply the verified source tree and complete fixture at those paths. Alternatively, set `src` to a trusted matching checkout's `lasagna/` directory and prepare the fixture from an existing mirror using `"$py" -B -s prepare_fixture.py "$work/fixture" --mirror /path/to/bucket`. The mirror root contains `PHerc0211/`. Keep the source, inputs and outputs separate and use direct paths without links.

## Verify and run offline

```bash
"$py" -B -s pin.py "$src" --check-deps
"$py" -B -s test_field.py "$src"
```

Villa can print **first run may compile C++** before checking the active backend. This generic warning is expected. The bridge uses prebuilt wheels and a process-local libigl adapter. The tested path needs no local compiler, Eigen headers, compiled `vc_reader` or GPU.

For the optional paired run, use fresh output paths and the same starting shell for both commands. The count includes the start. The seed is a post-fit distance diagnostic. The second run disables the previous-shell penalty for comparison.

```bash
"$py" -B -s fixture.py "$vol"
"$py" -B -s make_example.py --lasagna "$src" --input "$vol" --out "$work/start"
common=(--lasagna "$src" --input "$vol" --start-shell "$work/start"
        --count 3 --inwards --seed 3139 4020 8499)
"$py" -B -s run.py "${common[@]}" --out "$work/on"
"$py" -B -s run.py "${common[@]}" --baseline-no-barrier --out "$work/off"
"$py" -B -s order.py --barrier "$work/on/catalog" --disabled "$work/off/catalog" \
  --direction inward --count 3 --seed 3139 4020 8499 --output "$work/comparison.json"
```

Check for `"status": "complete"` in each `receipt.json`, then inspect `comparison.json` and the [measurement definitions](ORDER.md). Completion establishes that the requested computation finished. Inspect every shell before reuse.

## Interpret replay checks

From the release directory, run the following commands to test sampling on generated inputs and inspect every stored XYZ array against its own receipt. The second command also lists differences from both recorded runs.

```bash
"$py" -B -s test_compact.py "$src"
"$py" -B -s check_linux.py "$work/on" "$work/off"
```

This diagnostic fails on a missing or inconsistent array. It reports differences in coordinates, fields and config files without treating platform-specific drift as corruption. It reads [the recorded Linux receipts](linux-replay.json) alongside the existing Windows lock. Neither file is a signature.

The optional commands below test the exact **Windows** example lock. A mismatch causes a nonzero exit. Run each separately if your shell stops on errors.

```bash
"$py" -B -s check_example.py "$work/on"
"$py" -B -s check_example.py "$work/off" --disabled
```

Use the pinned `--fetch` files or an LF checkout. `pin.py` normalizes CRLF to LF for source verification. The launcher records the raw SHA-256 of `configs/init_cyl.json` as `config_sha256` and the byte hash of the generated config as `effective_config_sha256`. Line endings alone can change these receipt fields even when source verification passes. `check_example.py` checks receipt fields before stored XYZ. For a mismatch, inspect the reported keys and unrounded measurements, and retain the original lock. Numerical libraries and CPU differences can also affect the trajectory.

Read [the complete Linux measurements](LINUX-RESULTS.md) and [the original Windows evidence](EVIDENCE.md). The tested environment was Ubuntu on WSL2, CPython 3.12.3 and glibc 2.39. Other operating systems, builds, math libraries and processors may produce different coordinates.
