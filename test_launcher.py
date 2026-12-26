"""Synthetic, offline, one-process launch and publication-failure checks.

Use the real launcher, source pin, I/O validation, TIFF readback,
preflight and poolguard. Replace the numerical driver with a tiny deterministic
driver exposing Villa's stage callback, final abort flag and field call pattern.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np
import tifffile


HERE = Path(__file__).resolve().parent
BRIDGE = HERE
VILLA = Path(os.environ.get("LASAGNA_SOURCE",HERE/"local/villa/lasagna")).resolve()
SYNTAX = BRIDGE / "run.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helper(name):
    source = BRIDGE / (name + ".py")
    if not source.is_file():
        raise FileNotFoundError(source)
    return load(name, source)


launcher = load("launch_candidate", SYNTAX)
loader = helper("user_loader")


def geometry(index=0):
    rows, cols = np.mgrid[:5, :12]
    angle = 2*np.pi*cols/12
    r = 270. - index*21.
    xyz = np.stack((450+r*np.cos(angle), 440+r*np.sin(angle), 100+rows*165.), -1)
    return np.concatenate((xyz, xyz[:,:1]), 1).astype(np.float32)


def write(path, roles, vm=None):
    role, index = roles
    p = path
    p.mkdir()
    a = geometry(index)
    for i, k in enumerate("xyz"):
        if vm is None:
            tifffile.imwrite(p/(k+".tif"), a[...,i], metadata=None)
        else:
            vm._write(p/(k+".tif"), a[...,i])
    info = dict(scale=[.005,.005], type="seg",format="tifxyz",cylinder_stage=role,
                cylinder_shell_index=index,name=p.name,volume="synthetic")
    (p/"meta.json").write_text(json.dumps(info))


def fixture(root, *, fresh=False):
    src = root/"input"
    src.mkdir(exist_ok=True)
    input_path = src/"synthetic.lasagna.json"
    if not input_path.exists():
        xyz = dict(control_points=[dict(x=450.,y=440.,z=0.),dict(x=450.,y=440.,z=1023.)])
        (src/"axis.json").write_text(json.dumps(xyz))
        groups = {}
        for name in ("nx","ny","grad_mag"):
            store = src/(name+".zarr")
            store.mkdir()
            # Header only. The numerical test double consumes no array data.
            (store/".zarray").write_text(json.dumps(dict(
                shape=[256]*3, chunks=[32]*3, dtype="|u1", zarr_format=2,
                compressor=None, fill_value=0, order="C",filters=None)))
            groups[name] = dict(channels=[name],scaledown=2,zarr=store.name)
        input_path.write_text(json.dumps(dict(version=2,groups=groups,base_shape_zyx=[1024]*3,
            source_to_base=1.,umbilicus_json="axis.json",grad_mag_encode_scale=1000.,grad_mag_factor=1.)))
        write(src/"original.tifxyz",("external",0))
    return NS(lasagna=VILLA,input=input_path,out=root/"out",count=3,pool_mib=64,inwards=True,
              start_shell=None if fresh else src/"original.tifxyz",z_range=(100.,760.) if fresh else None,
              seed=None,baseline_no_barrier=False)


def drive(a, event="ok"):
    holder = NS(hook=None)
    class Adam:
        pass
    def register(fn):
        if holder.hook is not None:
            raise AssertionError("duplicate hook")
        holder.hook=fn
        return NS(remove=lambda:setattr(holder,"hook",None))

    class Pool:
        n_channels=3
        pool=NS(numel=lambda:0,element_size=lambda:1)
        def _reserve(self, slots):
            raise AssertionError("Large reservation reached allocator")

    class Empty:
        def __len__(self):
            return 0
        def numel(self):
            return 0
        def element_size(self):
            return 1

    def install(manifest, start_shell, target, **kw):
        # Real input validation and real shell readback. No global IO patch.
        deps = {key:sys.modules.pop(key) for key in ("sparse_pool_cache", "cyl_init_tool")}
        try:
            vm = loader.LocalCylinder(manifest,start_shell,target,"zarr",None)
        finally:
            sys.modules.update(deps)
        target.mkdir()
        vm.manifest = target/"active.lasagna.json"
        vm._materialized = json.dumps(vm._doc).encode()
        vm.manifest.write_bytes(vm._materialized)
        for key in ("nx","ny","grad_mag"):
            vm._samples[key]=(np.array([2]*3),np.array([210]*3),100)
        if event == "no_samples":
            vm._samples.clear()
        if event == "missing_ny":
            del vm._samples["ny"]
        holder.vm = vm
        return vm

    def field(*args, **kw):
        return NS(numpy=lambda:np.ones((1,4,4,4),np.uint8)),2000.

    def optimize(**kwargs):
        vm = holder.vm
        model = kwargs["model"]
        fresh = a.start_shell is None
        increments = (a.count-1)*(1000+2000) + (1000 if fresh else 0)
        increments += {"short":-1,"extra":1}.get(event,0)
        adam=object.__new__(mods["torch"].optim.Adam)
        holder.hook(object(),(),{})
        for _ in range(increments):
            holder.hook(adam,(),{})
        if fresh:
            role = "stage0.cyl_init" if event != "bad_init" else "stage2.cyl_init_bogus"
            write(vm.output/"shell_0001.tifxyz",(role,0),vm)
        for ordinal in range(2,a.count+1):
            if event=="partial" and ordinal==a.count:
                return
            if not a.baseline_no_barrier and not (event=="missing_field" and ordinal==a.count):
                mode = "inside" if event=="wrong_field" else "outside"
                shell_cpu.build_violation_depth_volume(None,None,None,None,None,2000.,mode)
            for stem,role in (("interm_shell","cyl_grow"),("shell","cyl_grow_refine")):
                if event=="skip_intermediate" and stem=="interm_shell" and ordinal==a.count:
                    continue
                label = f"stage{int(fresh)}.{role}_shell{ordinal}"
                if event=="wrong_stage" and ordinal==a.count:
                    label = f"stage8.{role}_shell{ordinal}"
                folder=vm.output/f"{stem}_{ordinal:04d}.tifxyz"
                write(folder,(label,ordinal-1),vm)
                if event=="budget":
                    pool=Pool()
                    pool.pool=Empty()
                    pool._reserve(5000)
                if event=="interrupt":
                    (a.out.parent/"ready").write_text(folder.name)
                    time.sleep(60)
                    raise AssertionError("Parent failed to interrupt child")
                if event=="raise":
                    raise RuntimeError("Synthetic mid-run error")
                if event=="late_missing" and ordinal==a.count and stem=="shell":
                    (folder/"x.tif").unlink()
        if event=="late_abort":
            model.cyl_shell_abort=True
        if event=="race":
            a.out.mkdir()
            (a.out/"marker").write_text("untouched")

    def main(argv):
        cfg=json.loads(Path(argv[0]).read_bytes())
        if cfg["base"]["cyl_outside"] != (0. if a.baseline_no_barrier else 100.):
            raise AssertionError("Wrong barrier weight")
        if any(s.get("args",{}).get("compile_cyl_normal",False) for s in cfg["stages"]):
            raise AssertionError("Compiler not disabled")
        if argv[argv.index("--shell-count")+1] != "3" or "--inwards" not in argv:
            raise AssertionError("Wrong arguments")
        if ("--start-shell" in argv) != bool(a.start_shell):
            raise AssertionError("Wrong starting mode")
        opt.optimize(model=NS(cyl_shell_abort=False))
        return 2 if event=="nonzero" else 0

    volume=NS(_ext_module=None)
    shell_cpu=NS(build_violation_depth_volume=field)
    shell_cpu.install=lambda module:setattr(module,"_ext_module",shell_cpu)
    opt=NS(optimize=optimize,cyl_sdf_volume=(NS() if event=="bad_backend" else volume))
    noop=lambda *args,**kwargs:None
    mods=dict(torch=NS(set_num_threads=noop,set_num_interop_threads=noop,
             manual_seed=noop,__version__="synthetic-cpu"), shell_cpu=shell_cpu,
             poolguard=helper("poolguard"),compact=NS(install_compact=noop),
             sparse_pool_cache=NS(PooledChunkGroupCache=Pool,_HEADROOM_SLOTS=256,
                                  _MIN_SLOTS=64,_PADDED=34),
             user_loader=loader,cyl_init_tool=NS(main=main,optimizer=opt),
             optimizer=opt,cyl_sdf_volume=volume)
    mods["pin"]=helper("pin")
    mods["torch"].optim = NS(Adam=Adam)
    if a.seed:
        # Load SciPy outside patch.dict so its compiled modules stay loaded
        # across repeated real seed lookups in this synthetic driver.
        import scipy.spatial
        import torch
        mods["torch"]=torch
        mods["vc_reader"]=NS(images=NS())
    mods["torch.optim.optimizer"]=NS(register_optimizer_step_post_hook=register)
    with patch.dict(sys.modules,mods), patch.object(loader,"install",install), \
            patch.object(sys,"path",list(sys.path)),patch.dict(os.environ), \
            redirect_stdout(io.StringIO()):
        try:
            result=launcher.run(a)
        finally:
            if holder.hook is not None:
                raise AssertionError("Hook leaked")
    return result


class LaunchTest(unittest.TestCase):
    # These repeated synthetic invocations share one process. Torch allows
    # the interop thread count to be set only once in a process.
    @patch("torch.set_num_interop_threads",new=lambda count: None)
    def test_scaled_volume_preflight(self):
        # Execute the actual input/CLI checks and export path, with a simulated fit.
        for scale,coord,admit in [(2.,1300.,True),(.5,760.,False),(.5,400.,True),
                                  (1.,760.,True),(1.25,1150.,True),(.75,800.,False)]:
            for field in ("z_range","seed"):
                with self.subTest(scale=scale,field=field), TemporaryDirectory(dir=HERE) as tmp:
                    a=fixture(Path(tmp),fresh=field=="z_range")
                    doc=json.loads(a.input.read_bytes())
                    doc["source_to_base"]=scale
                    a.input.write_text(json.dumps(doc))
                    if field=="z_range":
                        a.z_range=(100.,coord)
                    else:
                        a.seed=(100.,100.,coord)
                    if admit:
                        result=drive(a)
                        self.assertEqual(tuple(result["volume_extent_fullres_xyz"]),(int(1024*scale),)*3)
                        self.assertEqual(result["source_to_base"],scale)
                        if a.seed:self.assertEqual(tuple(result["seed_xyz"]),a.seed)
                    else:
                        with self.assertRaisesRegex(ValueError,"outside full-resolution"):
                            drive(a)
                        self.assertFalse(a.out.exists())

    def test_axis_order_truncation_and_endpoints(self):
        doc={"base_shape_zyx":[103,137,171]}
        self.assertEqual(loader.full_extent_xyz(doc),(171,137,103))
        doc["source_to_base"]=.5
        extent=(85,68,51)
        self.assertEqual(loader.check_frame(doc,(0.,50.),(84.5,67.5,50.5)),extent)
        for i,n in enumerate(extent):
            for x in (-.001,float(n),np.nextafter(float(n),0.)):
                xyz=[1.,1.,1.]
                xyz[i]=x
                with self.assertRaises(ValueError):loader.check_frame(doc,seed=xyz)
        for endpoints in [(-1.,20.),(1.,50.1),(1.,51.),(0.,.5),(49.75,50.)]:
            with self.assertRaises(ValueError):loader.check_frame(doc,z_range=endpoints)
        self.assertEqual(loader.check_frame(doc,(20.,20.25)),extent)

    def test_large_float32_z_span(self):
        doc = {"base_shape_zyx": [16777220, 128, 128], "source_to_base": 1.0}
        for zlim in [(16777218, 16777219), (16777216, 16777217),
                     (16777218.25, 16777218.75)]:
            with self.subTest(z_range=zlim), self.assertRaisesRegex(ValueError, "float32"):
                loader.check_frame(doc, z_range=zlim)
        self.assertEqual(loader.check_frame(doc, z_range=(16777214, 16777218)),
                         (128, 128, 16777220))

    def test_invalid_frame_metadata(self):
        for value in [True,"2",None,0,-1,1.e-8,1.e308,float("inf"),float("nan")]:
            doc={"base_shape_zyx":[1024]*3,"source_to_base":value}
            with self.subTest(value=value), self.assertRaises(ValueError):
                loader.check_frame(doc)
        with TemporaryDirectory(dir=HERE) as tmp:
            a=fixture(Path(tmp))
            meta=a.start_shell/"meta.json"
            data=json.loads(meta.read_bytes())
            data["export_coordinate_scale"]=.5
            meta.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"full-resolution base"):
                drive(a)
            self.assertFalse(a.out.exists())

    def test_positive(self):
        for fresh in (False,True):
            with self.subTest(fresh=fresh), TemporaryDirectory(dir=HERE) as tmp:
                a=fixture(Path(tmp),fresh=fresh)
                receipt=drive(a)
                self.assertEqual(receipt["status"],"complete")
                self.assertEqual(len(receipt["fields"]),2)
                self.assertEqual(receipt["cyl_outside"],100.)
                self.assertEqual(len(receipt["exports"]),5 if fresh else 4)
                self.assertEqual(len(receipt["samples"]),3)
                self.assertEqual(receipt["optimizer_updates"],7000 if fresh else 6000)
                self.assertEqual(receipt["source"]["commit"],"54e1f07ad8097953035351f4b1db834ee1d59c99")
                if not fresh:
                    self.assertEqual(receipt["starting_entry"]["catalog_ordinal"],1)
                self.assertEqual(len(list((a.out/"catalog").glob("*.tifxyz"))),3)
                self.assertEqual(len(list((a.out/"intermediate").glob("*.tifxyz"))),2)
                self.assertEqual(json.loads((a.out/"receipt.json").read_bytes())["status"],"complete")

    def test_native_seed_query(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            a=fixture(Path(tmp))
            a.seed=[699.,440.,100.]
            receipt=drive(a)
            self.assertEqual(receipt["nearest"],"shell_0002.tifxyz")
            self.assertAlmostEqual(receipt["nearest_triangle_vox"],0.,places=4)
            np.testing.assert_allclose(receipt["nearest_xyz"], a.seed)

    def test_no_barrier(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            a=fixture(Path(tmp))
            a.baseline_no_barrier=True
            receipt=drive(a)
            self.assertEqual(receipt["cyl_outside"],0.)
            self.assertEqual(receipt["fields"],[])
            self.assertEqual(len(receipt["exports"]),4)

    def test_failure(self):
        for event,exc in (("partial",ValueError),("skip_intermediate",ValueError),
                ("wrong_stage",ValueError),("bad_init",ValueError),("late_abort",RuntimeError),
                ("budget",MemoryError),("raise",RuntimeError),("nonzero",RuntimeError),
                ("missing_field",RuntimeError),("wrong_field",RuntimeError),
                ("short",RuntimeError),("extra",RuntimeError),
                ("no_samples",RuntimeError),("missing_ny",RuntimeError),("bad_backend",RuntimeError),
                ("late_missing",FileNotFoundError)):
            with self.subTest(event=event), TemporaryDirectory(dir=HERE) as tmp:
                a=fixture(Path(tmp),fresh=event=="bad_init")
                with self.assertRaises(exc) as failure:
                    drive(a,event)
                if event=="bad_backend":
                    self.assertIn("backend mismatch",str(failure.exception))
                if event in ("short","extra"):
                    self.assertIn("Incomplete optimization",str(failure.exception))
                if event in ("missing_ny","no_samples"):
                    self.assertIn("No measured",str(failure.exception))
                if event=="late_abort":
                    self.assertIn("aborted",str(failure.exception))
                if event=="budget":
                    self.assertIn("Concurrent sparse",str(failure.exception))
                self.assertFalse(a.out.exists())
                self.assertEqual(set(p.name for p in Path(tmp).iterdir()),{"input"})

    def test_budget_floor(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            a=fixture(Path(tmp))
            a.pool_mib=63
            with self.assertRaisesRegex(ValueError,"64"):
                drive(a)
            self.assertFalse(a.out.exists())

    def test_clobber(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            a=fixture(Path(tmp))
            with self.assertRaises(FileExistsError):
                drive(a,"race")
            with self.assertRaises(FileExistsError):
                drive(a)
            self.assertEqual((a.out/"marker").read_text(),"untouched")
            self.assertEqual([p.name for p in a.out.iterdir()],["marker"])

    def test_preflight_preserves_inputs(self):
        for bad in ("array", "starting_shell", "different_volume", "validity_channel"):
            with self.subTest(case=bad), TemporaryDirectory(dir=HERE) as tmp:
                a=fixture(Path(tmp))
                if bad=="array":
                    a.out=a.input.parent/"nx.zarr"/"accidental"/"output"
                elif bad=="starting_shell":
                    a.out=a.start_shell/"accidental"/"output"
                else:
                    doc=json.loads(a.input.read_bytes())
                    if bad=="different_volume":
                        doc["volume"]="other-frame"
                    else:
                        doc["validity_channel"]="other-support"
                    a.input.write_text(json.dumps(doc))
                def contents():
                    return {str(p.relative_to(a.input.parent)):
                            sha256(p.read_bytes()).hexdigest() if p.is_file() else None
                            for p in a.input.parent.rglob("*")}
                before=contents()
                with self.assertRaises(ValueError):
                    drive(a)
                self.assertEqual(before,contents())
                self.assertFalse(a.out.exists())

    def test_taps_and_bounds(self):
        # Genuine torch tensors and LocalCylinder._guard, with a pool that
        # records whether a sample reached numerical interpolation.
        import torch
        class Pool:
            channels=("nx","ny","grad_mag")
            chunk_grid=(8,8,8)
            def __init__(self):
                self.calls=0
            def grid_sample(self,*args,**kwargs):
                self.calls+=1
                return 99
        with TemporaryDirectory(dir=HERE) as tmp:
            a=fixture(Path(tmp))
            b={k:[[4,10,32],[30,52,65]] for k in Pool.channels}
            with loader.LocalCylinder(a.input,a.start_shell,a.out,"zarr",b) as vm:
                with patch.dict(sys.modules,{"sparse_pool_cache":NS(PooledChunkGroupCache=Pool)}):
                    vm._guard()
                pool=Pool()
                def sample(x=128.,y=60.,z=40.):
                    q=torch.tensor([[x,y,z]],dtype=torch.float32)
                    return pool.grid_sample(q,torch.zeros(3),torch.full((3,),.25))
                self.assertEqual(sample(),99)
                self.assertEqual(sample(x=np.nextafter(np.float32(256.),np.float32(0.))),99)
                for values in (dict(x=256.),dict(y=204.),dict(z=116.),
                               dict(x=np.nextafter(np.float32(128.),np.float32(0.))),
                               dict(x=float("nan")),dict(z=float("inf"))):
                    with self.assertRaises(ValueError):
                        sample(**values)
                self.assertEqual(pool.calls,2)
                self.assertEqual(vm.receipt()["samples"]["ny"]["positions"],2)
                vm._bounds={k:((0,0,0),(256,256,256)) for k in Pool.channels}
                with self.assertRaises(ValueError):
                    sample(x=np.nextafter(np.float32(0.),np.float32(-1.)))
                # A huge batch maximum must never wrap into an apparently
                # supported sample. Negative underflow must still be caught.
                for bad in (2.**63,-2.**63,1.e30,-1.e30):
                    q=torch.tensor([[1.,2.,3.],[bad,2.,3.]],dtype=torch.float32)
                    with self.assertRaises(ValueError):
                        pool.grid_sample(q,torch.zeros(3),torch.ones(3))
                # Exercise large indices using synthetic bounds and no allocation
                # of a large array. Check both faces of each half-open interval.
                pool.chunk_grid=(1,1,1<<21)
                for x,offset,inv,lo,hi in (
                    (838860800.,0.,1/25,33554431,33554434),
                    (33554436.,0.,1.,33554436,33554438),
                    (494929728.,-1.9,2/59,16777278,16777281),
                ):
                    q=torch.tensor([[x,2.,3.]],dtype=torch.float32)
                    o=torch.tensor([offset,0.,0.],dtype=torch.float32)
                    k=torch.tensor([inv,1.,1.],dtype=torch.float32)
                    for start,end in ((lo+1,hi),(lo,hi-1),(lo,hi)):
                        vm._bounds={name:((3,2,start),(5,4,end)) for name in Pool.channels}
                        if (start,end)==(lo,hi):
                            self.assertEqual(pool.grid_sample(q,o,k),99)
                        else:
                            with self.assertRaises(ValueError):
                                pool.grid_sample(q,o,k)
                # Native chunk-count comparison rounds 2**24+1 down to 2**24.
                pool.chunk_grid=(1,1,2**24+1)
                vm._bounds={name:((0,0,0),(32,32,2**29+32)) for name in Pool.channels}
                q=torch.tensor([[2.**29,2.,3.]],dtype=torch.float32)
                with self.assertRaises(ValueError):
                    pool.grid_sample(q,torch.zeros(3),torch.ones(3))
                pool.chunk_grid=(1,1,2**24+2)
                self.assertEqual(pool.grid_sample(q,torch.zeros(3),torch.ones(3)),99)
            with self.assertRaises(ValueError):
                sample()
            self.assertEqual(pool.calls,6)

    def test_interrupted_child(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            p=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"--child",tmp],
                 cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                deadline=time.monotonic()+20.
                while time.monotonic()<deadline and not (root/"ready").exists():
                    if p.poll() is not None:
                        self.fail(p.communicate()[1])
                    time.sleep(.05)
                self.assertTrue((root/"ready").exists())
                self.assertFalse((root/"out").exists())
            finally:
                if p.poll() is None:
                    p.terminate()
                p.communicate(timeout=10)
            self.assertNotEqual(p.returncode,0)
            self.assertFalse((root/"out").exists())
            self.assertFalse(any(root.rglob("receipt.json")))
            self.assertEqual(drive(fixture(root))["status"],"complete")


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--child":
        child_root=Path(sys.argv[2]).resolve()
        if child_root.parent != HERE:
            raise ValueError("Only launcher test temp roots are permitted")
        drive(fixture(child_root),"interrupt")
    else:
        print("launcher SHA256",sha256(SYNTAX.read_bytes()).hexdigest())
        print("real source pin available",(BRIDGE/"pin.py").is_file())
        unittest.main(verbosity=2)

