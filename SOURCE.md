# Villa source preflight

Use a trusted local checkout of [Villa 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna), or the intentionally minimal source directory below. No package installation, data transfer or Villa code execution occurs during offline verification.

```sh
python pin.py /path/to/villa/lasagna
python pin.py /path/to/villa/lasagna --check-deps
```

To explicitly request the source subset, choose a new directory under an existing parent. The first command below issues one anonymous HTTPS GET per source file and rejects redirects. It uses no account, system credential store or token. The second is offline.

```sh
python pin.py --fetch /path/to/new-villa-root
python pin.py /path/to/new-villa-root/lasagna
```

The fetcher uses fixed raw GitHub paths at one commit, validates lengths and SHA-256 digests and stages all files before installing the new tree. A missing or corrupt local source never triggers automatic acquisition. Use the existing checkout option when offline. Keep `pin.py`, `sources.json` and `LICENSE.villa` together. The latter is the [Vesuvius Challenge MIT notice](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/LICENSE), also placed at the root of the fetched subset.

The API `pin.verify(lasagna_dir)` returns a JSON-compatible receipt with the commit, manifest digest, file count and byte count. The manifest covers 45 Python files, including `init_shell_index.py` for seed diagnostics, and `configs/init_cyl.json`, totaling 1,558,849 LF-normalized bytes. Paths are relative to `lasagna/`. Each entry is a SHA-256 digest and length. Manifest SHA-256 is `a85c74e6c82d4271ff85b2354912841954dbc7c8c7588b899b2bb47307200231`. Verification permits CRLF conversion and rejects missing, linked, oversized or modified files. It does not authenticate the entire checkout, Python import paths, stale bytecode, package binaries or files changed after verification. Start in a fresh process and avoid unrelated modules on the import path.

The subset is for the CPU cylinder tool with a local Zarr reader and the Python shell-field adapter. The separate full-fit entry point, segmentation, native vc_reader, extension build and CUDA code paths are outside its scope. The CPU cylinder tool does not require the sibling fiber-format module on the tested paths. The optional `pin.check_dependencies()` checks installed distribution metadata and module presence, including Zarr Python 3 and libigl 2.6.3. It does not load binaries or prove native ABI compatibility. `barrier=False` is for callers that explicitly do not need previous-shell fields.
