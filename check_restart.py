"""Validate the decoded outputs of the specific Linux PHerc. 211 restart."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from user_loader import _shell


def check(root):
    root = Path(root)
    records = json.loads(Path(__file__).with_name("restart-reference.json").read_bytes())
    receipt = json.loads((root / "receipt.json").read_bytes())
    different = [k for k, v in records["receipt"].items() if receipt.get(k) != v]
    if different:
        raise ValueError(f"Not an exact match to the measured Linux restart at {different}")
    # Read only fixed reference names. A continuation numbers its parent as 1
    # in the output directory while retaining the original shell's metadata.
    items = [records["parent"]] + records["receipt"]["exports"]
    for folder in ("intermediate", "catalog"):
        names = {s["name"] for s in items if s["name"].startswith("interm_") == (folder == "intermediate")}
        if {p.name for p in (root / folder).iterdir()} != names:
            raise ValueError(f"Unexpected {folder} contents")
    for spec in items:
        name = spec["name"]
        folder = "intermediate" if name.startswith("interm_") else "catalog"
        xyz, meta = _shell(root / folder / name)
        if (list(xyz.shape) != spec["shape"] or meta.get("scale") != spec["scale"]
                or meta.get("cylinder_stage") != spec["stage"]
                or meta.get("cylinder_shell_index") != spec["index"]
                or meta.get("export_coordinate_scale") != 1
                or xyz[:, 0].tobytes() != xyz[:, -1].tobytes()
                or sha256(xyz.tobytes()).hexdigest() != spec["xyz_sha256"]):
            raise ValueError(f"Stored shell or metadata differs at {name}")
    return {"stored_xyz_arrays": len(items), "updates": receipt["optimizer_updates"],
            "field_digests_in_receipt": [f["sha256"] for f in receipt["fields"]],
            "scope": "Measured Linux restart only. Native fields and downstream crops are not recomputed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(check(parser.parse_args().output), indent=2))
