"""Verify the one supported bounded PHerc0211 example, completely offline."""
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import stat

MANIFEST = "PHerc0211.bounded.json"
AXIS = "20250821151803-umbilicus-20260808112626.json"
MANIFEST_HASH = "38ed9a408bab65e603bdff2d2996af91af9ef6ad37b08a4d3bf8b06d83b9d32b"
AXIS_HASH = "b6da51b5e37a68aa3ac80c03a60d168480bf9a10a9bd48ec7126b25e2e3f6824"
HEADER_HASH = "893ab016f3fede598c050fac896ad7b1bc991f11098e7b2fefd001fea77e26a4"
CHANNELS = {
    "nx": "5f3ce125f1a11ec7d20c6f8735dac2f2f746269ec0968e784fa0105b2e262647",
    "ny": "32657796a8761ec33a26f79806794575e5d1b431d3a6582cde80ee819af9d560",
    "grad_mag": "69b588a40836ddb5621f80f87255868b739b8d6fadac3585945359c990790a59",
}
# Public Zarr v2 object keys, numeric Z/Y/X order. Stop indices are exclusive.
KEY_RANGES = (range(60, 74), range(23, 35), range(21, 33))


def chunk_keys(name):
    if name not in CHANNELS:
        raise ValueError("Unknown fixture channel")
    for z, y, x in product(*KEY_RANGES):
        yield f"PHerc0211_{name}.ome.zarr/2/{z}/{y}/{x}"


def local_path(value):
    """Refuse URLs, UNC paths and link traversal before reading any payload."""
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw or raw.replace("\\", "/").startswith("//"):
        raise ValueError("Use a local path")
    path = Path(raw)
    if ":" in raw[len(path.drive):] or ".." in path.parts:
        raise ValueError("Use a direct path without parent components")
    path = path.absolute()
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if _linked(info):
            raise ValueError(f"Linked path refused: {part.name}")
    return path


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400


def _read(path, limit):
    info = path.lstat()
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"Invalid local file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) != info.st_size:
        raise ValueError(f"Changing or oversized file: {path.name}")
    return data


def _layout(directory, allowed):
    """Enforce a closed tree, including empty directories and all sidecars."""
    tree = {}
    for key in allowed:
        node = tree
        for part in key.split("/"):
            node = node.setdefault(part, {})

    def visit(folder, wanted):
        seen = set()
        with os.scandir(folder) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if entry.name not in wanted or _linked(info):
                    raise ValueError(f"Unexpected or linked entry: {entry.name}")
                branch = wanted[entry.name]
                if branch:
                    if not stat.S_ISDIR(info.st_mode):
                        raise ValueError("Expected a directory")
                    visit(folder / entry.name, branch)
                elif not stat.S_ISREG(info.st_mode):
                    raise ValueError("Expected a regular file")
                seen.add(entry.name)
        if missing := set(wanted) - seen:
            raise ValueError(f"Missing fixture entry: {min(missing)}")

    visit(directory, tree)


def _aggregate(folder, keys, expected, label):
    # Hash ASCII rows "relative/path<TAB>byte_count<TAB>lowercase_sha256<LF>".
    digest = sha256()
    total = 0
    for key in keys:
        data = _read(folder / key, 65536)
        total += len(data)
        digest.update(f"{key}\t{len(data)}\t{sha256(data).hexdigest()}\n".encode("ascii"))
    if digest.hexdigest() != expected:
        raise ValueError(f"Fixture integrity mismatch in {label}")
    return total


def verify(manifest_path):
    """Verify every byte, including the axis, coverage, transform and chunk order."""
    path = local_path(manifest_path)
    if path.name != MANIFEST:
        raise ValueError(f"Expected {MANIFEST}")
    root = path.parent
    manifest = _read(path, 8192)
    if sha256(manifest).hexdigest() != MANIFEST_HASH:
        raise ValueError("The bounded manifest differs from the pinned example")
    headers = ["BOUNDED.txt"] + [
        f"PHerc0211_{c}.ome.zarr/{item}" for c in CHANNELS
        for item in (".zgroup", ".zattrs", "2/.zattrs", "2/.zarray")
    ]
    chunks = {c: list(chunk_keys(c)) for c in CHANNELS}
    paths = [k for keys in chunks.values() for k in keys]
    _layout(root, headers + paths + [MANIFEST, AXIS])
    if sha256(_read(root / AXIS, 6434)).hexdigest() != AXIS_HASH:
        raise ValueError("Axis integrity mismatch")
    _aggregate(root, sorted(headers), HEADER_HASH, "array headers and notice")
    sizes = {c: _aggregate(root, chunks[c], pin, c) for c, pin in CHANNELS.items()}
    return dict(manifest_sha256=MANIFEST_HASH, axis_sha256=AXIS_HASH, chunks=len(paths),
                compressed_bytes=sizes, coverage_zyx=json.loads(manifest)["coverage_zyx"]["nx"])


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest")
    print(json.dumps(verify(cli.parse_args().manifest), sort_keys=True))

