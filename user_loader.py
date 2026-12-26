"""Local cylinder I/O for pinned Villa 54e1f07. One install per Python process.

Add Villa's lasagna directory to sys.path, then use install before importing
cyl_init_tool. Only storage and the sparse coverage guard are registered.
Pass the returned manifest and output paths explicitly to cyl_init_tool.main.
Keep the handle open through the last export. The caller owns the CPU barrier
adapter, configuration, integrity check of a bounded extract, and thread limits.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import numpy as np
import tifffile

REQUIRED = {"grad_mag", "nx", "ny"}
OPTIONAL = {"cos", "pred_dt", "normal_valid"}
COORDS = ("x.tif", "y.tif", "z.tif")


def _local(value, root=None):
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError("Expected a nonempty local path")
    drive = os.name == "nt" and bool(re.match(r"^[a-zA-Z]:[\\/]", raw))
    if raw.replace("\\", "/").startswith("//") or ":" in raw[2 if drive else 0:]:
        raise ValueError("Only local file paths are supported")
    path = Path(raw)
    if root is not None and not path.is_absolute():
        path = root / path
    path = path.absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink() or getattr(parent, "is_junction", lambda: False)():
            raise ValueError("Use direct local files instead of linked paths")
    return path.resolve()


def _json(p):
    obj = json.loads(p.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError(f"{p.name} must contain a JSON object")
    return obj


def _positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x > 0


def _shape(value, *, allow_zero=False):
    if not isinstance(value,(list,tuple)) or len(value)!=3 or any(
            type(v) is not int or v < (0 if allow_zero else 1) for v in value):
        raise ValueError("Expected three integer ZYX coordinates")
    return tuple(value)


def full_extent_xyz(doc):
    """Match Villa v2 fit_data.get_preprocessed_params, including truncation."""
    shape = _shape(doc.get("base_shape_zyx"))
    factor = doc.get("source_to_base", 1.0)
    try:
        if not _positive(factor):
            raise ValueError("Invalid manifest source_to_base")
        scale = float(factor)
        extent = tuple(int(size * scale) for size in reversed(shape))
    except OverflowError as exc:
        raise ValueError("Nonfinite full-resolution extent") from exc
    if min(extent) < 1:
        raise ValueError("Empty full-resolution extent")
    return extent


def check_frame(doc, z_range=None, seed=None):
    """Validate requested full-resolution coordinates, never re-scale them."""
    extent = full_extent_xyz(doc)
    if z_range is not None:
        lo, hi = z_range
        if not 0 <= lo < hi <= extent[2] - 1:
            raise ValueError("Z interval outside full-resolution voxel centers")
        # prepare_umbilicus_tube_init enforces at least one voxel of height.
        if hi - lo < 1:
            mid = (lo + hi) * 0.5
            lo, hi = mid - 0.5, mid + 0.5
            if lo < 0 or hi > extent[2] - 1:
                raise ValueError("Native minimum Z span leaves the volume")
        # Float32 can round a large last center to the first outside position
        # or collapse two distinct endpoints to a single coordinate.
        with np.errstate(over="ignore"):
            lower, upper = float(np.float32(lo)), float(np.float32(hi))
        if not 0 <= lower < upper <= extent[2] - 1:
            raise ValueError("Native float32 Z span collapses or leaves the volume")
    if seed is not None:
        # The diagnostic is a continuous geometric query in [0, extent).
        # Villa also converts to float32 before triangle lookup.
        with np.errstate(over="ignore"):
            if len(seed) != 3 or any(not (0 <= x < n and float(np.float32(x)) < n)
                                     for x, n in zip(seed, extent)):
                raise ValueError("Seed outside full-resolution extent")
    return extent


def _bounds(pair, shape):
    if not isinstance(pair,(list,tuple)) or len(pair)!=2:
        raise ValueError("Use [inclusive lower ZYX, exclusive upper ZYX]")
    lo,hi = _shape(pair[0],allow_zero=True),_shape(pair[1])
    if any(a>=b or b>n for a,b,n in zip(lo,hi,shape)):
        raise ValueError("Invalid half-open channel coverage")
    return lo,hi


def _inspect_array(p, name, expected_shape, coverage, partial):
    v2,v3 = _local(p/".zarray"),_local(p/"zarr.json")
    if v2.is_file()==v3.is_file():
        raise ValueError(f"{name} must point directly to one Zarr array")
    if v2.is_file():
        meta=_json(v2)
        attrs_file=_local(p/".zattrs")
        attrs=_json(attrs_file) if attrs_file.is_file() else {}
        kind=meta.get("dtype")
        if meta.get("zarr_format")!=2 or kind not in ("|u1","<u1",">u1","uint8","u1"):
            raise ValueError(f"{name} must be Zarr v2 uint8")
    else:
        meta=_json(v3)
        attrs=meta.get("attributes",{})
        if (meta.get("node_type")!="array" or meta.get("zarr_format")!=3 or
                meta.get("data_type")!="uint8" or not isinstance(attrs,dict)):
            raise ValueError(f"{name} must be Zarr v3 uint8")
    if _shape(meta["shape"])!=expected_shape:
        raise ValueError(f"{name} shape disagrees with base_shape_zyx and scaledown")
    if meta.get("fill_value") not in (0,None):
        raise ValueError(f"{name} requires zero fill")
    for names in (meta.get("dimension_names"),attrs.get("_ARRAY_DIMENSIONS"),attrs.get("axes")):
        if names is None:
            continue
        if not isinstance(names,(list,tuple)):
            raise ValueError(f"Unsupported axis metadata for {name}")
        axes=tuple(str(v.get("name") if isinstance(v,dict) else v).lower() for v in names)
        if axes!=("z","y","x"):
            raise ValueError(f"{name} requires ZYX axes")
    if attrs.get("coordinateTransformations") or attrs.get("multiscales"):
        raise ValueError("Supply a direct Lasagna array without array-level coordinate transforms")
    marker=attrs.get("coverage_zyx")
    if partial and (not attrs.get("partial_data") or marker is None):
        raise ValueError(f"{name} bounded array lacks its coverage marker")
    if marker is not None or attrs.get("partial_data"):
        if coverage is None or marker is None or _bounds(marker,expected_shape)!=coverage:
            raise ValueError(f"{name} coverage disagrees with the manifest")
    return attrs


def _shell(path):
    meta=_json(_local(path/"meta.json"))
    if meta.get("format","tifxyz")!="tifxyz" or meta.get("type","seg")!="seg":
        raise ValueError("Expected a tifxyz segment")
    pitch=meta.get("scale")
    if not (isinstance(pitch,list) and len(pitch)==2 and all(_positive(v) for v in pitch)
            and pitch[0]==pitch[1]):
        raise ValueError("Expected two equal positive scale entries")
    planes=[]
    for component in COORDS:
        with tifffile.TiffFile(_local(path/component)) as t:
            if len(t.pages)!=1 or len(t.pages[0].shape)!=2 or t.pages[0].dtype!=np.float32:
                raise ValueError("Coordinates must be single-page float32 TIFF planes")
            planes.append(t.pages[0].asarray(maxworkers=1))
    xyz=np.stack(planes,axis=-1)
    if xyz.shape[0]<2 or xyz.shape[1]<4 or not np.isfinite(xyz).all() or (xyz<0).any():
        raise ValueError("Expected a complete finite nonnegative XYZ shell")
    if not np.allclose(xyz[:,0],xyz[:,-1],atol=1e-3,rtol=1e-6):
        raise ValueError("Shell must repeat the first column")
    return xyz,meta


class _PythonReader:
    """Small subset used by native PooledChunkGroupCache.sync, always read-only."""
    def __init__(self,path):
        import zarr
        # Explicit LocalStore prevents URL inference by higher-level opening APIs.
        store=zarr.storage.LocalStore(path,read_only=True)
        self.array=zarr.open_array(store=store,mode="r")
        self.location=str(path)
        self.dtype=self.array.dtype
        self.shape=self.array.shape
        self.attrs=dict(self.array.attrs)

    def read_regions(self,regions,*,out):
        for (start,size),target in zip(regions,out,strict=True):
            if tuple(size)!=target.shape or target.dtype!=np.uint8:
                raise ValueError("Unexpected native destination shape or dtype")
            a=np.maximum(start,0)
            b=np.minimum(np.add(start,size),self.shape)
            target.fill(0)
            if np.all(a<b):
                values=self.array[tuple(map(slice,a,b))]
                if values.shape!=tuple(b-a) or values.dtype!=np.uint8:
                    raise ValueError("Incomplete Zarr read")
                target[tuple(map(slice,a-start,b-start))]=values
        return out


class LocalCylinder(AbstractContextManager):
    def __init__(self,manifest,start_shell,output,backend,bounds):
        if backend not in ("zarr","vc_reader"):
            raise ValueError("backend must be zarr or vc_reader")
        if any(m in sys.modules for m in ("fit_data","cyl_init_tool","sparse_pool_cache")):
            raise RuntimeError("Install before importing Villa in a fresh process")
        self.source=_local(manifest)
        self.start_shell=None if start_shell is None else _local(start_shell)
        self.output=_local(output)
        self.backend=backend
        self.manifest=None
        self.start_hash=None
        self._closed=False
        self._samples={}
        self._readers={}
        self._allowed={}
        self._bounds={}
        self._doc=self._validate(bounds)

    def _validate(self,bounds):
        root=self.source.parent
        partial=self.source.name.endswith(".bounded.json")
        if not (partial or self.source.name.endswith(".lasagna.json")):
            raise ValueError("Use .lasagna.json or a verified .bounded.json extract")
        if (root/"lasagna-remote.json").exists() or (root/".lasagna-zarr-metadata").exists():
            raise ValueError("A remote or split VC3D cache is unsupported")
        if self.output.exists() and (not self.output.is_dir() or any(self.output.iterdir())):
            raise FileExistsError("Choose a new or empty output directory")
        doc=_json(self.source)
        if doc.get("version")!=2:
            raise ValueError("Only Lasagna manifest version 2 is supported")
        shape=_shape(doc["base_shape_zyx"])
        for key in ("source_to_base","grad_mag_encode_scale","grad_mag_factor"):
            if not _positive(doc.get(key,1.)):
                raise ValueError(f"Invalid manifest {key}")
        axis=_local(doc["umbilicus_json"],root)
        points=_json(axis).get("control_points")
        if not isinstance(points,list) or not points:
            raise ValueError("Missing umbilicus control_points")
        for point in points:
            if not isinstance(point,dict) or any(type(point.get(k)) not in (int,float) or
                    not math.isfinite(point[k]) for k in "xyz"):
                raise ValueError("Axis control points must contain finite x, y, z")
        if len({row["z"] for row in points})<2:
            raise ValueError("The axis needs at least two distinct Z coordinates")
        self.axis=axis
        self.axis_hash=sha256(axis.read_bytes()).hexdigest()
        self.source_hash=sha256(self.source.read_bytes()).hexdigest()
        registered=doc.get("coverage_zyx")
        if partial and registered is None:
            raise ValueError("Bounded input lacks coverage_zyx")
        if doc.get("crops") or doc.get("crop_xyzwhd") or doc.get("partial_data"):
            if registered is None and bounds is None:
                raise ValueError("Partial data requires coverage_zyx bounds")
        for mapping in (registered,bounds):
            if mapping is not None and (not isinstance(mapping,dict) or not REQUIRED<=mapping.keys()):
                raise ValueError("Provide coverage for all three cylinder inputs")
        groups=doc.get("groups")
        if not isinstance(groups,dict):
            raise ValueError("Missing group map")
        named=set()
        resolved={}
        for label,spec in groups.items():
            if not isinstance(spec,dict) or not isinstance(spec.get("channels"),list) or len(spec["channels"])!=1:
                raise ValueError("Use one 3D array per group")
            name=spec["channels"][0]
            if name not in REQUIRED|OPTIONAL or name in named:
                raise ValueError("Unknown or duplicate channel")
            named.add(name)
            level=spec.get("scaledown")
            if type(level) is not int or not 0<=level<=30:
                raise ValueError("Expected nonnegative integer level")
            path=_local(spec["zarr"],root)
            if path in self._allowed or self.output.is_relative_to(path):
                raise ValueError("Array paths must be unique and outside output")
            expected=tuple((v+(1<<level)-1)>>level for v in shape)
            limit=None
            for mapping in (registered,bounds):
                if mapping is not None and name in mapping:
                    given=_bounds(mapping[name],expected)
                    if limit is not None and limit!=given:
                        raise ValueError("Explicit bounds conflict with manifest")
                    limit=given
            _inspect_array(path,name,expected,limit,partial and name in REQUIRED)
            self._allowed[path]=(name,expected)
            self._bounds[name]=limit or ((0,0,0),expected)
            resolved[label]=dict(channels=[name],scaledown=level,zarr=str(path))
        if not REQUIRED<=named or any(m is not None and set(m)-named for m in (registered,bounds)):
            raise ValueError("Required channels or coverage names mismatch")
        if self.start_shell is not None:
            if self.output.is_relative_to(self.start_shell):
                raise ValueError("Output must be separate from the starting shell")
            xyz,_=_shell(self.start_shell)
            self.start_hash=sha256(xyz.tobytes()).hexdigest()
        return dict(version=2,base_shape_zyx=list(shape),groups=resolved,umbilicus_json=str(axis),
                    source_to_base=doc.get("source_to_base",1.0),
                    grad_mag_encode_scale=doc.get("grad_mag_encode_scale",1000.),
                    grad_mag_factor=doc.get("grad_mag_factor",1.))

    def _open(self,path,*,memory_cache=None):
        path=_local(path)
        if self._closed or path not in self._allowed:
            raise ValueError("Unregistered or closed local array")
        if path not in self._readers:
            obj=(_PythonReader(path) if self._native is None
                 else self._native(str(path),memory_cache=memory_cache))
            name,expected=self._allowed[path]
            if tuple(obj.shape)!=expected or np.dtype(obj.dtype)!=np.uint8:
                raise ValueError(f"Unexpected shape or dtype for {name}")
            self._readers[path]=obj
        return self._readers[path]

    def _read(self,path,*,mask=False):
        if self._closed or mask or self.start_shell is None or _local(path)!=self.start_shell:
            raise ValueError("Only the registered local starting shell can be read")
        xyz,_=_shell(self.start_shell)
        if sha256(xyz.tobytes()).hexdigest()!=self.start_hash:
            raise ValueError("Starting shell changed during execution")
        return SimpleNamespace(xyz=xyz,valid=np.ones(xyz.shape[:2],bool))

    def _write(self,path,image,*,compression=None):
        p=_local(path)
        if (self._closed or p.parent.parent!=self.output or p.name not in COORDS
                or not re.fullmatch(r"(?:interm_)?shell_[0-9]+\.tifxyz",p.parent.name)
                or compression is not None or image.ndim!=2 or image.dtype!=np.float32):
            raise ValueError("Unexpected shell export request")
        if not np.isfinite(image).all() or np.any(image<0):
            raise ValueError("Invalid export coordinates")
        with p.open("xb") as f:
            tifffile.imwrite(f,image,metadata=None,photometric="minisblack")

    def _guard(self):
        import torch
        from sparse_pool_cache import PooledChunkGroupCache as Pool
        original=Pool.grid_sample
        os.environ["LASAGNA_CHECK_SPARSE_CACHE"]="1"
        def checked(cache,xyz,origin,inv_scale,**kw):
            if self._closed or xyz.device.type!="cpu":
                raise ValueError("Expected an active CPU session")
            if xyz.numel():
                points=xyz.detach().reshape(-1,3)
                offset,scale=origin.reshape(3),inv_scale.reshape(3)
                v=(points-offset)*scale
                # Retain the unpadded footprint, including negative subnormals
                # that can round to zero in the native float32 computation.
                raw=(points.double()-offset.double())*scale.double()
                # Reject nonfinite or out-of-range values before any int64 cast.
                # The preceding float64 below 2**63 leaves room for both taps.
                limit=float(1<<63)
                if not ((scale>0).all().item() and
                        ((v>=0)&(v<limit)&(raw>=0)&(raw<limit)).all().item()):
                    raise ValueError("Invalid spacing or sample outside declared coverage")
                # Include all derivative corners, even at zero interpolation weight.
                # Mirror the native arithmetic in a padded 34-cube of stride 32.
                chunk=torch.floor(v/32)
                # Native float32 comparisons can round a very large grid size
                # down and silently zero a last chunk despite valid metadata.
                if max(cache.chunk_grid)>1<<24 and not (
                        chunk<chunk.new_tensor(cache.chunk_grid[::-1])).all().item():
                    raise ValueError("Sample outside native float32 chunk grid")
                base=chunk*32
                local=torch.floor(v-base+1).long()
                # Preserve float32 chunk selection, then add offsets as integers.
                # At large indices float32 can lose a derivative tap or add one.
                base=base.long()
                low=(base-1+local.clamp(0,33)).amin(0).numpy()[::-1]
                high=(base+(local+1).clamp(0,33)).amax(0).numpy()[::-1]
                # Include the mathematical footprint too. Adding the one-voxel
                # pad can round a point just below a chunk edge onto the edge.
                raw_floor=torch.floor(raw)
                low=np.minimum(low,raw_floor.amin(0).to(torch.int64).numpy()[::-1])
                high=np.maximum(high,raw_floor.amax(0).to(torch.int64).numpy()[::-1]+2)
                for name in cache.channels:
                    a,b=self._bounds[name]
                    if np.any(low<a) or np.any(high>b):
                        raise ValueError(f"{name} sample needs voxels outside declared coverage")
                    l,h,n=self._samples.get(name,(low,high,0))
                    self._samples[name]=(np.minimum(low,l),np.maximum(high,h),n+len(v))
            return original(cache,xyz,origin,inv_scale,**kw)
        Pool.grid_sample=checked

    def activate(self):
        self._native=None
        if self.backend=="zarr":
            if "vc_reader" in sys.modules:
                raise RuntimeError("Use a clean process for the Zarr adapter")
            import zarr
            if int(zarr.__version__.split(".")[0])!=3:
                raise ImportError("Use Zarr Python 3 for the Python reader")
            zarr.config.set({"async.concurrency":1,"threading.max_workers":1})
            from numcodecs import blosc
            blosc.set_nthreads(1)
            root=ModuleType("vc_reader")
            root.__path__=[]
            sys.modules["vc_reader"]=root
            for name in ("reader","images","tifxyz"):
                child=ModuleType("vc_reader."+name)
                sys.modules[child.__name__]=child
                setattr(root,name,child)
        else:
            import vc_reader as root
            from vc_reader import reader,images,tifxyz
            self._native=reader.open_zarr
        root.reader.open_zarr=self._open
        root.tifxyz.read=self._read
        root.images.write_tiff=self._write
        self._guard()
        for p,(name,_) in self._allowed.items():
            if name in REQUIRED:
                self._open(p,memory_cache=256<<20)
        self.output.mkdir(exist_ok=True,parents=True)
        self.manifest=self.output/(".local-"+uuid4().hex+".lasagna.json")
        self._materialized=(json.dumps(self._doc,sort_keys=True)+"\n").encode("utf8")
        with self.manifest.open("xb") as f:
            f.write(self._materialized)
        return self

    def receipt(self):
        return dict(backend=self.backend,manifest_sha256=self.source_hash,axis_sha256=self.axis_hash,
                    start_xyz_sha256=self.start_hash,coverage_zyx=self._bounds,
                    samples={k:dict(min_zyx=a.tolist(),end_zyx=b.tolist(),positions=int(n))
                             for k,(a,b,n) in self._samples.items()})

    def check_exports(self):
        records=[]
        for p in sorted(self.output.glob("*.tifxyz")):
            if not re.fullmatch(r"(?:interm_)?shell_[0-9]+\.tifxyz",p.name):
                raise ValueError("Unexpected shell directory")
            xyz,meta=_shell(_local(p))
            if not np.array_equal(xyz[:,0],xyz[:,-1]):
                raise ValueError("Unwrapped cylinder export")
            records.append(dict(name=p.name,shape=list(xyz.shape),stage=meta["cylinder_stage"],
                                index=meta["cylinder_shell_index"],scale=meta["scale"],
                                xyz_sha256=sha256(xyz.tobytes()).hexdigest()))
        if not any(r["name"].startswith("shell_") for r in records):
            raise ValueError("No completed shell exports")
        return records

    def close(self):
        if self._closed:
            return
        self._closed=True
        self._readers.clear()
        if self.manifest is not None and self.manifest.is_file():
            if self.manifest.read_bytes()!=self._materialized:
                raise ValueError("Temporary manifest was modified")
            self.manifest.unlink()

    def __exit__(self,exc_type,exc,tb):
        self.close()


def install(manifest,start_shell,output,*,backend="zarr",bounds=None):
    """Return a context manager. Use a new process for each invocation."""
    return LocalCylinder(manifest,start_shell,output,backend,bounds).activate()
