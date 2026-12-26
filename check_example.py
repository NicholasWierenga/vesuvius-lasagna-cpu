"""Optional exact replay check for the example on the pinned Windows stack."""
import argparse
from pathlib import Path
import json
from hashlib import sha256

from user_loader import _shell


def check(root,variant):
    expected=json.loads(Path(__file__).with_name("example.lock").read_bytes())[variant]
    actual=json.loads((root/"receipt.json").read_bytes())
    changed=[key for key in expected if actual.get(key)!=expected[key]]
    if changed:
        raise ValueError(f"Different from the recorded platform, source or computation: {changed}")
    items={r["name"]:r["xyz_sha256"]for r in expected["exports"]}
    items["shell_0001.tifxyz"]=expected["start_xyz_sha256"]
    for name,digest in items.items():
        folder="intermediate" if name.startswith("interm_") else "catalog"
        xyz,_=_shell(root/folder/name)
        if sha256(xyz.tobytes()).hexdigest()!=digest:
            raise ValueError(f"Stored XYZ mismatch at {name}")
    return dict(variant=variant,arrays=len(items),updates=actual["optimizer_updates"],
                fields=[f["sha256"] for f in actual["fields"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--disabled',action="store_true",help="Check the zero-penalty control")
    a=p.parse_args()
    print(json.dumps(check(a.run,"disabled" if a.disabled else "enabled"),indent=2))

