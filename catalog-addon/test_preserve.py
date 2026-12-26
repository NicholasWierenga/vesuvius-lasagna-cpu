"""Fully generated closed surfaces only. No Villa install required."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import tifffile

from preserve import PIN, basename, preserve, previous_catalog


def dump(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def specimen(root, parent=None, start=0):
    out = root/"catalog"
    out.mkdir(parents=True)
    rows = []
    for i in (1, 2, 3):
        dest = out/basename(i)
        if parent and i == 1:
            shutil.copytree(parent, dest)
            continue
        dest.mkdir()
        r = 300-20*(start+i)
        x = 500+np.array([r,0,-r,0,r], dtype="f")
        y = 500+np.array([0,r,0,-r,0], dtype="f")
        z = np.arange(3,dtype="f")[:,None]*200+100
        xyz = np.stack(np.broadcast_arrays(x, y, z), axis=2)
        h = sha256(xyz.tobytes()).hexdigest()
        meta = dict(format="tifxyz", type="seg", scale=[.005,.005], cylinder_shell_index=i-1,
                    cylinder_stage=f"stage0.cyl_grow_refine_shell{i}", raw_sha256=h)
        dump(dest/"meta.json", meta)
        for c,name in enumerate("xyz"):
            tifffile.imwrite(dest/(name+".tif"), xyz[:,:,c], metadata=None)
        if i>1:
            row=dict(name=basename(i), shape=list(xyz.shape), xyz_sha256=h,
                     stage=meta["cylinder_stage"], index=i-1, scale=meta["scale"])
            rows += [dict(row,name="interm_"+basename(i),stage=f"stage0.cyl_grow_shell{i}"), row]
    first = json.loads((out/basename(1)/"meta.json").read_bytes())
    doc = dict(status="complete", shell_count=3, optimizer_updates=6000, exports=rows,
               manifest_sha256="a"*64, axis_sha256="b"*64,
               source=dict(commit=PIN, manifest_sha256="a85c74e6c82d4271ff85b2354912841954dbc7c8c7588b899b2bb47307200231"),
               starting_entry=dict(name=basename(1), catalog_ordinal=1, source_metadata_preserved=True,
                                   source_index=first["cylinder_shell_index"],source_stage=first["cylinder_stage"]),
               start_xyz_sha256=first["raw_sha256"])
    dump(root/"receipt.json", doc)
    return out


class TestHistory(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p=self.root=Path(d.name).resolve()
        self.old=specimen(p/"old")
        self.new=specimen(p/"new", self.old/basename(3), 2)
        self.dest=p/"combined"

    def test_round_trip_and_chain(self):
        self.assertEqual(preserve(self.old,self.new.parent,self.dest),(3,5))
        self.assertNotIn(b"\r", (self.dest/"history.json").read_bytes())
        rows,_,_=previous_catalog(self.dest/"catalog")
        self.assertEqual([x["source_index"] for x in rows],[0,1,2,1,2])
        for i,p in enumerate([*sorted(self.old.iterdir()),*sorted(self.new.iterdir())[1:]],1):
            for item in p.iterdir():
                self.assertEqual(item.read_bytes(),(self.dest/"catalog"/basename(i)/item.name).read_bytes())
        third=specimen(self.root/"more",self.new/basename(3),4)
        self.assertEqual(preserve(self.dest/"catalog",third.parent,self.root/"long"),(5,7))
        with self.assertRaises(ValueError):
            preserve(self.old,self.new.parent,self.dest)

    def reject(self):
        with self.assertRaises((ValueError,OSError)):
            preserve(self.old,self.new.parent,self.dest)
        self.assertFalse(self.dest.exists())

    def test_integrity(self):
        f=self.new.parent/"receipt.json"
        base=json.loads(f.read_bytes())
        for field,value in [("manifest_sha256","d"*64),("axis_sha256","e"*64),("optimizer_updates",5),
                            ("optimizer_updates",6000.0),("status","aborted"),
                            ("exports",base["exports"][:-1]),("start_xyz_sha256","0"*64)]:
            doc=deepcopy(base)
            doc[field]=value
            dump(f,doc)
            self.reject()
        dump(f,base)
        (self.new/basename(1)/"meta.json").write_text((self.old/basename(3)/"meta.json").read_text()+" ")
        self.reject()

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            preserve(self.old,self.new.parent,self.new/"wrong")
        f=self.new/basename(2)/"x.tif"
        saved=f.read_bytes()
        for value in (np.nan, -1., 21.):
            a=tifffile.imread(f)
            a[0,0]=value
            tifffile.imwrite(f,a,metadata=None)
            self.reject()
            f.write_bytes(saved)
        (self.old/"unverified").mkdir()
        self.reject()


if __name__ == "__main__":
    unittest.main()
