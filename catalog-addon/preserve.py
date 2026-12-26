"""Carry earlier Lasagna shell candidates across a verified CPU bridge restart."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

PIN = "54e1f07ad8097953035351f4b1db834ee1d59c99"
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
FORMAT = "bridge-catalog-history-v1"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def direct(path):
    """Stay on ordinary local directories and reject redirected components."""
    path = Path(path)
    raw = str(path)
    need("://" not in raw and not raw.replace(chr(92), "/").startswith("//"), "Use local paths")
    need(":" not in raw[len(path.drive):] and ".." not in path.parts, "Use direct paths without ..")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        need(not part.is_symlink() and not part.is_junction(), f"Redirected path {part}")
    return path


def digest(path):
    with direct(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pairs(items):
    obj = dict(items)
    need(len(obj) == len(items), "Repeated JSON key")
    return obj


def read(path):
    data = json.loads(direct(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda value: need(False, "Nonfinite JSON constant"))
    need(isinstance(data, dict), f"Expected object in {path}")
    return data


def hash_string(value):
    need(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Expected SHA-256")
    return value


def basename(n):
    return f"shell_{n:04d}.tifxyz"


def inspect_chart(folder):
    need(direct(folder).is_dir(), f"Missing shell {folder}")
    need({p.name for p in folder.iterdir()} == set(FILES), f"Expected four files in {folder}")
    for name in FILES:
        need(direct(folder/name).is_file(), f"Missing file {folder/name}")
    files = {n: digest(folder/n) for n in FILES}
    meta = read(folder/"meta.json")
    scale = meta.get("scale")
    need(meta.get("format", "tifxyz") == "tifxyz" and meta.get("type", "seg") == "seg",
         f"Bad chart type at {folder}")
    need(isinstance(scale, list) and len(scale) == 2
         and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in scale)
         and scale[0] == scale[1], f"Bad chart scale at {folder}")
    factor = meta.get("export_coordinate_scale", 1)
    need(type(factor) in (int,float) and factor == 1, f"Scaled XYZ at {folder}")
    index = meta.get("cylinder_shell_index")
    need(index is None or (type(index) is int and index >= 0), f"Invalid shell index at {folder}")
    planes = []
    for n in FILES[1:]:
        with tifffile.TiffFile(folder/n) as tif:
            page = tif.pages[0]
            orientation = page.tags.get(274)
            need(len(tif.pages) == 1 and len(page.shape) == 2
                 and page.dtype == np.dtype("float32") and (orientation is None or orientation.value == 1),
                 f"Expected top-left single-plane float32 coordinates in {folder/n}")
            planes.append(page.asarray(maxworkers=1))
    xyz = np.stack(planes, axis=-1).astype("<f4", copy=False)
    need(xyz.shape[0] >= 2 and xyz.shape[1] >= 4 and np.isfinite(xyz).all()
         and (xyz >= 0).all(), f"Invalid chart at {folder}")
    need(xyz[:,0].tobytes() == xyz[:,-1].tobytes(), f"Open or inexact seam at {folder}")
    h = hashlib.sha256(xyz.tobytes()).hexdigest()
    need(meta.get("raw_sha256", h) == h, f"Stale XYZ metadata in {folder}")
    return dict(files=files, xyz_sha256=h, shape=list(xyz.shape), scale=scale,
                source_index=meta.get("cylinder_shell_index"), source_stage=meta.get("cylinder_stage"))


def inventory(root, count):
    need(1 <= count <= 9999 and direct(root).is_dir(), f"Invalid catalog {root}")
    names = [basename(i+1) for i in range(count)]
    need(sorted(p.name for p in root.iterdir()) == names, f"Expected exactly {count} ordered final shells in {root}")
    return [inspect_chart(root/n) for n in names]


def validate_bridge(root):
    receipt = read(root/"receipt.json")
    n = receipt["shell_count"]
    need(receipt["source"]["commit"] == PIN and receipt["status"] == "complete", "Unexpected run or source")
    need(receipt["source"]["manifest_sha256"] ==
         "a85c74e6c82d4271ff85b2354912841954dbc7c8c7588b899b2bb47307200231", "Unexpected Villa file pins")
    need(type(n) is int and 2 <= n <= 64 and type(receipt["optimizer_updates"]) is int
         and receipt["optimizer_updates"] == (n-1)*3000,
         "Expected a completed bridge restart with one supplied parent")
    rows = inventory(root/"catalog", n)
    need(rows[0]["xyz_sha256"] == receipt["start_xyz_sha256"], "Starting shell hash mismatch")
    entry = receipt["starting_entry"]
    need(entry["name"] == basename(1) and type(entry["catalog_ordinal"]) is int and entry["catalog_ordinal"] == 1
         and entry["source_metadata_preserved"] is True
         and type(entry["source_index"]) is type(rows[0]["source_index"])
         and entry["source_index"] == rows[0]["source_index"]
         and entry["source_stage"] == rows[0]["source_stage"], "Conflicting starting shell metadata")
    exports = {item["name"]: item for item in receipt["exports"]}
    expected = {p+basename(i) for i in range(2,n+1) for p in ("","interm_")}
    need(len(receipt["exports"]) == len(exports) and set(exports) == expected, "Incomplete export receipt")
    for i, row in enumerate(rows[1:],2):
        item = exports[basename(i)]
        interim = exports["interm_"+basename(i)]
        need(type(interim["index"]) is int and interim["index"] == i-1
             and interim["stage"] == f"stage0.cyl_grow_shell{i}",
             f"Wrong interim stage for {basename(i)}")
        need(type(item["index"]) is int and row["source_index"] == i-1 == item["index"]
             and row["source_stage"] == item["stage"] == f"stage0.cyl_grow_refine_shell{i}",
             f"Wrong local stage or ordinal for {basename(i)}")
        need(row["xyz_sha256"] == item["xyz_sha256"] and row["shape"] == item["shape"]
             and row["scale"] == item["scale"] == [0.005,0.005], f"Export differs for {basename(i)}")
    return rows, receipt, "receipt.json"


def previous_catalog(catalog):
    root = catalog.parent
    need(catalog.name == "catalog", "Use the prior run's catalog directory")
    if not (root/"history.json").exists():
        return validate_bridge(root)
    need(not (root/"receipt.json").exists(), "Ambiguous catalog history")
    doc = read(root/"history.json")
    need(doc["format"] == FORMAT and doc["source_commit"] == PIN, "Unknown catalog history")
    hash_string(doc["prior_record_sha256"])
    hash_string(doc["restart_receipt_sha256"])
    rows = inventory(catalog, len(doc["entries"]))
    count = doc["prior_count"]
    need(type(count) is int and count >= 2 and 1 <= len(rows)-count <= 63, "Invalid history split")
    for i, (chart, entry) in enumerate(zip(rows, doc["entries"], strict=True), 1):
        local, role = (i, "prior") if i <= count else (i-count+1, "restart")
        need(entry["folder"] == basename(i) and entry["origin"] == role
             and entry["original_folder"] == basename(local)
             and json.dumps(entry["chart"], sort_keys=True) == json.dumps(chart, sort_keys=True),
             f"History mismatch at {basename(i)}")
    return rows, doc, "history.json"


def preserve(previous, restart, out):
    previous, restart, out = map(direct, (previous, restart, out))
    need(not out.exists() and out.parent.is_dir(), "Use a fresh child of an existing directory")
    for root in (previous.parent, restart):
        need(not any(p.samefile(root) for p in out.parents), "Choose a destination outside the inputs")
    need(not previous.parent.samefile(restart), "Expected two different inputs")
    need(not (restart/"history.json").exists(), "Expected a raw bridge restart")
    old, a, prior_file = previous_catalog(previous)
    fresh, b, _ = validate_bridge(restart)
    for key in ("manifest_sha256", "axis_sha256"):
        need(hash_string(a[key]) == hash_string(b[key]), f"Different {key}")
    for key in ("source_to_base", "volume_extent_fullres_xyz", "coverage_zyx"):
        if key in a and key in b:
            need(a[key] == b[key], f"Conflicting {key}")
    need(old[-1] == fresh[0], "The restart parent is not an exact copy of the last earlier shell")
    charts = old + fresh[1:]
    need(len(charts) <= 9999, "Catalog exceeds the four-digit ordering range")
    need(len({c["xyz_sha256"] for c in charts}) == len(charts), "Repeated shell geometry")
    provenance = dict(format=FORMAT, source_commit=PIN, prior_count=len(old),
                      prior_record_sha256=digest(previous.parent/prior_file),
                      restart_receipt_sha256=digest(restart/"receipt.json"),
                      entries=[])
    for key in ("manifest_sha256", "axis_sha256", "source_to_base", "volume_extent_fullres_xyz", "coverage_zyx"):
        if key in a or key in b:
            provenance[key] = b[key] if key in b else a[key]
    with TemporaryDirectory(dir=out.parent, prefix=".history-") as job:
        folder = Path(job)/"verified"
        target = folder/"catalog"
        target.mkdir(parents=True)
        for i, row in enumerate(charts, 1):
            local = i if i <= len(old) else i-len(old)+1
            role, src = ("prior", previous) if i <= len(old) else ("restart", restart/"catalog")
            dest = target/basename(i)
            dest.mkdir()
            for name in FILES:
                shutil.copyfile(direct(src/basename(local)/name), dest/name)
                need(digest(dest/name) == row["files"][name], f"Copy changed at {dest/name}")
            provenance["entries"].append(dict(folder=basename(i), origin=role,
                                              original_folder=basename(local), chart=row))
        (folder/"history.json").write_bytes((json.dumps(provenance, indent=2, allow_nan=False)+"\n").encode("utf8"))
        need(previous_catalog(target)[0] == charts, "Independent staged readback failed")
        if os.name == "nt":
            folder.rename(out)
        else:
            out.mkdir()
            folder.replace(out)
    return len(old), len(charts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True, help="Prior run's catalog or a previously staged catalog")
    parser.add_argument("--restart", type=Path, required=True, help="Completed bridge restart root containing receipt.json and catalog")
    parser.add_argument("--out", type=Path, required=True, help="New directory outside both runs")
    a = parser.parse_args()
    try:
        before, after = preserve(a.previous, a.restart, a.out)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, IndexError) as e:
        parser.error(f"Cannot stage this history: {e}")
    print(f"Preserved {before} earlier shells and appended {after-before} new finals.")
    print("Use --init-shell-dir", a.out/"catalog")
    print("Keep history.json beside catalog. Verify every selection and the delivered crop size.")


if __name__ == "__main__":
    main()
