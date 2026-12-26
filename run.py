"""Continue or create wrapped Lasagna shells with the capped-shell barrier on CPU.

Requires a pinned local Villa source checkout and preprocessed local inputs.
One launcher process per invocation. Does not install anything or fetch data.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time


def complete(items, count, resumed):
    """Never present a partial catalog as a successful operation."""
    names={i["name"]:i for i in items}
    if len(names)!=len(items):raise ValueError("Duplicate shell export")
    expected=set()
    for index in range(1,count+1):
        if index==1 and resumed:
            continue
        for stem,role in ([("shell","cyl_init")] if index==1 else
                          [("interm_shell","cyl_grow"),("shell","cyl_grow_refine")]):
            name=f"{stem}_{index:04d}.tifxyz"
            expected.add(name)
            item=names.get(name)
            if item is None or item['index']!=index-1:
                raise ValueError(f"Missing or misnumbered shell {name}")
            stage='stage0.cyl_init' if index==1 else f"stage{0 if resumed else 1}.{role}_shell{index}"
            if item['stage']!=stage:
                raise ValueError(f"Unexpected stage for {name}")
            if item['scale']!=[.005,.005] or item['shape'][-1]!=3:
                raise ValueError(f"Unexpected native scale or shape at {name}")
    if set(names)!=expected:raise ValueError("Unexpected shell set")


def check_paths(a):
    import user_loader
    # Check direct local paths before creating the staging directory.
    for path in (a.out,a.lasagna,a.input,a.start_shell):
        if path is not None:user_loader._local(path)
    if a.input.name.endswith('.bounded.json') and a.out.resolve().is_relative_to(a.input.parent.resolve()):
        raise ValueError('Keep outputs outside the bounded fixture')
    if a.out.exists() or a.out.is_symlink():raise FileExistsError(f"Use a new directory: {a.out}")
    output=a.out.resolve()
    for ref in [a.lasagna,a.start_shell]:
        if ref and output.is_relative_to(ref.resolve()):
            raise ValueError("Choose an output outside the input shell and the source tree")
    if not (2<=a.count<=64):
        raise ValueError("Choose a total count from 2 to 64 including a starting shell")
    import math
    if getattr(a,'z_range',None) and not (all(math.isfinite(x) for x in a.z_range) and 0<=a.z_range[0]<a.z_range[1]):
        raise ValueError("Use two finite increasing Z coordinates")
    if a.seed and not all(math.isfinite(x) and x>=0 for x in a.seed):
        raise ValueError("Expected a finite non-negative XYZ seed")
    if a.pool_mib<64:raise ValueError("Give the sparse cache at least 64 MiB")

def run(a):
    # Keep this process CPU-only and avoid any runtime compilation trigger.
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1',IGL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1',
                      LASAGNA_DENSE_BATCH_FLOW_AUTOBUILD='0',LASAGNA_COMPILE_CYL_NORMAL='0',
                      LASAGNA_CHECK_SPARSE_CACHE='1',LASAGNA_CYL_OUTSIDE_THREADS='1',LASAGNA_MAX_PRECISION_FLOAT='32')
    check_paths(a)
    import torch
    import numpy as np
    import shell_cpu,user_loader,compact,poolguard
    from pin import verify
    root=a.lasagna.resolve()
    source=verify(root)
    if a.input.name.endswith('.bounded.json'):
        from fixture import verify as check_fixture
        check_fixture(a.input.resolve())
    sys.path.insert(0,str(root))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    config=root/'configs/init_cyl.json'
    raw=config.read_bytes()
    cfg=json.loads(raw)
    if cfg['base']['cyl_outside']<=0:raise ValueError("Previous-shell barrier must be active")
    baseline=getattr(a,'baseline_no_barrier',False)
    if baseline:
        print("Comparison only. The previous-shell barrier is disabled.",flush=True)
        cfg['base']['cyl_outside']=0.
    for stage in cfg['stages']:
        if 'compile_cyl_normal' in stage.get('args',{}):stage['args']['compile_cyl_normal']=False
    doc=json.loads(a.input.read_bytes())
    extent_xyz=user_loader.check_frame(doc,getattr(a,'z_range',None),a.seed)
    if doc.get('validity_channel'):
        raise ValueError('Separate validity channels are unsupported')
    if a.start_shell:
        meta=json.loads(user_loader._local(a.start_shell/'meta.json').read_bytes())
        export_scale=meta.get('export_coordinate_scale',1.0)
        if type(export_scale) not in (int,float) or export_scale!=1.0:
            raise ValueError('Starting shell XYZ must already be in full-resolution base coordinates')
        reference='20250821151803' if a.input.name.endswith('.bounded.json') else doc.get('volume')
        if reference and meta.get('volume') and str(meta['volume'])!=str(reference):
            raise ValueError('Starting shell and input name different volumes')
    for group in doc.get('groups',{}).values():
        path=user_loader._local(group['zarr'],a.input.parent)
        if a.out.resolve().is_relative_to(path):raise ValueError('Output inside an input array')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    with TemporaryDirectory(dir=a.out.parent) as tmp:
        work=Path(tmp)
        job=work/'complete'
        job.mkdir()
        cfg_path=work/'eager.json'
        cfg_path.write_text(json.dumps(cfg,indent=2))
        target=job/'catalog'
        with user_loader.install(a.input,a.start_shell,target) as vm:
            import cyl_init_tool as cyl
            import cyl_sdf_volume
            compact.install_compact()
            footprint=poolguard.cap(a.pool_mib)
            shell_cpu.install(cyl_sdf_volume)
            argv=[str(cfg_path),'--input',str(vm.manifest),'--out-dir',str(vm.output),
                  '--device','cpu','--shell-count',str(a.count)]
            if cyl.optimizer.cyl_sdf_volume is not cyl_sdf_volume or cyl_sdf_volume._ext_module is not shell_cpu:
                raise RuntimeError('Previous-shell backend mismatch')
            original=cyl.optimizer.optimize
            def guard(**kwargs):
                result=original(**kwargs)
                if getattr(kwargs['model'],'cyl_shell_abort',False):
                    raise RuntimeError('Native shell fit aborted on invalid data')
                return result
            cyl.optimizer.optimize=guard
            fields=[]
            implementation=shell_cpu.build_violation_depth_volume
            def recorded(*args,**kwargs):
                result=implementation(*args,**kwargs)
                arr=result[0].numpy()
                fields.append(dict(mode=args[6],shape_zyx=list(arr.shape[-3:]),
                                   sha256=sha256(arr.tobytes()).hexdigest(),
                                   active=int(np.count_nonzero(arr))))
                return result
            shell_cpu.build_violation_depth_volume=recorded
            if a.start_shell:argv+=['--start-shell',str(vm.start_shell)]
            else:argv+=['--z-range',*map(str,a.z_range)]
            if a.inwards:argv.append('--inwards')
            from torch.optim.optimizer import register_optimizer_step_post_hook
            increments=[]
            def count_step(opt,args,kwargs):
                if isinstance(opt,torch.optim.Adam):
                    increments.append(1)
            hook=register_optimizer_step_post_hook(count_step)
            try:
                rc=cyl.main(argv)
            finally:
                hook.remove()
            expected=(a.count-1)*3000+(0 if a.start_shell else 1000)
            if len(increments)!=expected:
                raise RuntimeError(f'Incomplete optimization. Got {len(increments)} of {expected} updates')
            if rc!=0:raise RuntimeError(f"Native CLI exited with code {rc}")
            receipt=vm.receipt()
            receipt['optimizer_updates']=len(increments)
            for channel in ['nx','ny','grad_mag']:
                if receipt['samples'].get(channel,{}).get('positions',0)<=0:
                    raise RuntimeError(f'No measured {channel} queries')
            items=vm.check_exports()
            complete(items,a.count,a.start_shell is not None)
            if len(fields)!=(0 if baseline else a.count-1) or any(f['mode']!=('outside' if a.inwards else 'inside') for f in fields):
                raise RuntimeError("Previous-shell field count or direction mismatch")
            if a.start_shell:
                first=target/'shell_0001.tifxyz'
                first.mkdir()
                for f in ('x.tif','y.tif','z.tif','meta.json'):
                    shutil.copyfile(vm.start_shell/f,first/f)
                xyz,meta=user_loader._shell(first)
                receipt['starting_entry']=dict(name=first.name,source_index=meta.get('cylinder_shell_index'),
                                                source_stage=meta.get('cylinder_stage'),
                                                catalog_ordinal=1,source_metadata_preserved=True)
                if sha256(xyz.tobytes()).hexdigest()!=vm.start_hash:
                    raise RuntimeError("Starting geometry changed")
        if len(list(target.glob('shell_*.tifxyz')))!=a.count:
            raise ValueError("Incomplete catalog")
        directory=job/'intermediate'
        directory.mkdir()
        for p in sorted(target.glob('interm_shell_*.tifxyz')):
            p.rename(directory/p.name)
        receipt['volume_extent_fullres_xyz']=extent_xyz
        receipt['source_to_base']=float(doc.get('source_to_base',1.0))
        receipt['effective_growth']='inward' if a.inwards else 'outward'
        receipt['direction_precedence']='--inwards overrides the outward JSON default before stage creation'
        receipt['compiled_cylinder_normal']=False
        receipt['threads']=1
        receipt['precision_bits']=32
        receipt.update(status="complete",source=source,cyl_outside=cfg["base"]["cyl_outside"],
            effective_config_sha256=sha256(cfg_path.read_bytes()).hexdigest(),shell_count=a.count,inwards=a.inwards,
            seconds=round(time.monotonic()-started,3),pool=footprint(),fields=fields,exports=items,
            torch_version=str(torch.__version__),config_sha256=sha256(raw).hexdigest(),
            advice="Completion measures the requested computation only. Inspect every resulting shell.")
        if a.seed:
            import tifffile
            from vc_reader import images
            from init_shell_index import InitShellIndex
            def read_coordinate(filename):
                path=Path(filename)
                if (path.parent.parent.resolve()!=target.resolve()
                        or not re.fullmatch(r'shell_[0-9]+[.]tifxyz',path.parent.name)
                        or path.name not in ('x.tif','y.tif','z.tif')):
                    raise ValueError('Unexpected coordinate file')
                return tifffile.imread(path,maxworkers=1)
            images.read=read_coordinate
            current=InitShellIndex.from_directory(target)
            best=current.closest_point(tuple(a.seed),device="cpu")
            receipt.update(seed_xyz=a.seed,nearest=best.shell_id,nearest_triangle_vox=best.distance,
                           nearest_xyz=best.closest_xyz)
        (job/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
        if a.out.exists() or a.out.is_symlink():raise FileExistsError(str(a.out))
        job.rename(a.out)
    print('Verified',a.count,'shells at',a.out/'catalog')
    if a.seed:
        print('Seed to nearest triangle',round(receipt['nearest_triangle_vox'],3),'voxels on',receipt['nearest'])
    print(receipt['advice'])
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lasagna",required=True,type=Path,help="Trusted, pinned Villa lasagna source directory")
    p.add_argument("--input",required=True,type=Path,help="Local v2 Lasagna manifest")
    p.add_argument("--out",required=True,type=Path,help="New directory outside the input arrays")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--start-shell",type=Path,help="Continue a closed, seam-wrapped TIFXYZ shell")
    g.add_argument("--z-range",type=float,nargs=2,metavar=("LO","HI"),help="Inclusive Z endpoints in full-resolution base voxels")
    p.add_argument("--count",required=True,type=int,help="Count including the original shell")
    p.add_argument("--inwards",action="store_true")
    p.add_argument("--seed",nargs=3,type=float,metavar=("X","Y","Z"),help="Optional full-resolution XYZ diagnostic after fitting")
    p.add_argument("--baseline-no-barrier",action="store_true",help="For controlled comparisons only. Set cyl_outside to zero")
    p.add_argument("--pool-mib",type=int,default=512,help="Upper limit for live sparse CPU pools, not total RAM")
    run(p.parse_args())


if __name__=="__main__":main()

