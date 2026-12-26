"""Read a matched pair without changing the original Windows replay lock.

This diagnostic distinguishes file integrity from exact agreement with a
reported numerical run. It cannot certify anatomy or processor equivalence.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np
from user_loader import _shell

HERE = Path(__file__).resolve().parent
NAMES = (
    "shell_0001.tifxyz", "interm_shell_0002.tifxyz", "shell_0002.tifxyz",
    "interm_shell_0003.tifxyz", "shell_0003.tifxyz",
)


def entries(receipt):
    result = {row["name"]: row["xyz_sha256"] for row in receipt["exports"]}
    result[NAMES[0]] = receipt["start_xyz_sha256"]
    return result


def scan(folder, variant, linux, windows):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    count = 2 if variant == "enabled" else 0
    fields = receipt["fields"]
    if (receipt["status"] != "complete" or receipt["optimizer_updates"] != 6000
            or receipt["effective_growth"] != "inward" or receipt["shell_count"] != 3
            or len(fields) != count or not all(f["mode"] == "outside" for f in fields)
            or receipt["cyl_outside"] != windows["cyl_outside"]
            or receipt["manifest_sha256"] != windows["manifest_sha256"]
            or receipt["source"] != windows["source"]):
        raise ValueError(f"{variant}: incompatible run or input")
    expected = entries(receipt)
    if set(expected) != set(NAMES) or len(receipt["exports"]) != 4:
        raise ValueError(f"{variant}: inconsistent set of arrays")
    hashes = {}
    for name in NAMES:
        group = "intermediate" if name.startswith("interm_") else "catalog"
        xyz, _ = _shell(folder / group / name)
        digest = sha256(xyz.tobytes()).hexdigest()
        if not np.array_equal(xyz[:, 0], xyz[:, -1]) or digest != expected[name]:
            raise ValueError(f"{variant}: stored XYZ or seam mismatch at {name}")
        hashes[name] = digest

    result = {}
    for label, reference in (("linux", linux), ("windows", windows)):
        other = entries(reference)
        result[label] = {
            "different_xyz": [n for n in NAMES if hashes[n] != other[n]],
            "different_fields": [i + 2 for i, f in enumerate(fields)
                                 if f != reference["fields"][i]],
            "different_config_hashes": [k for k in ("config_sha256", "effective_config_sha256")
                                        if receipt[k] != reference[k]],
        }
    return hashes[NAMES[0]], result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("enabled", type=Path)
    parser.add_argument("disabled", type=Path)
    args = parser.parse_args()
    linux = json.loads((HERE / "linux-replay.json").read_bytes())["runs"]
    windows = json.loads((HERE / "example.lock").read_bytes())
    results, starts = {}, []
    for name, path in vars(args).items():
        start, results[name] = scan(path, name, linux[name], windows[name])
        starts.append(start)
    if starts[0] != starts[1]:
        raise ValueError("The catalogs have different starting grids")
    print(json.dumps(results, indent=2))
    print("Stored arrays match their receipts. The lists above report differences from the recorded runs.")


if __name__ == "__main__":
    main()

