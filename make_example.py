"""Make only the documented, unoptimized PHerc. 211 radial example.

The public axis supplies the centerline. No target tracing enters this tool.
"""
from pathlib import Path
import argparse,json,sys
from hashlib import sha256
from tempfile import TemporaryDirectory
import os
from types import SimpleNamespace


def make(lasagna,manifest,out):
    import pin, fixture
    pin.verify(lasagna.resolve())
    verified=fixture.verify(manifest.resolve())
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    if out.resolve().is_relative_to(manifest.parent.resolve()):
        raise ValueError("Keep generated geometry outside the verified fixture")
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]='1'
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',LASAGNA_DENSE_BATCH_FLOW_AUTOBUILD='0',
                      LASAGNA_MAX_PRECISION_FLOAT='32',LASAGNA_COMPILE_CYL_NORMAL='0')
    import numpy as np
    import torch
    import tifffile
    import user_loader
    torch.set_num_threads(1)
    torch.manual_seed(0)
    sys.path.insert(0,str(lasagna.resolve()))
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        tmp=Path(tmp)
        with user_loader.install(manifest,None,tmp/'axis-only') as vm, torch.no_grad():
            import cyl_init_tool as cyl
            import fit_data
            dev=torch.device("cpu")
            axis=Path(json.loads(vm.manifest.read_bytes())["umbilicus_json"])
            vol=SimpleNamespace(umbilicus_abs_path=lambda:axis)
            pts,lookup,z0,step=fit_data._load_umbilicus_lookup(vol,device=dev)
            data=fit_data.FitData3D(None,None,None,None,None,None,None,(0.,0.,0.),(4.,4.,4.),
                umbilicus_points=pts,umbilicus_xy_lookup=lookup,umbilicus_z0=z0,umbilicus_z_step=step)
            seed=cyl._umbilicus_seed_at_z(data,z=8500.,device=dev)
            m=cyl._construct_model(device=dev,scaledown=4.,z_center=8500.,model_step=200.)
            m.init_cylinder_seed(seed=seed,model_w=0.,model_h=960.,volume_extent_fullres=(7948,7948,19416),
                                 exact_z_range=(8020.,8980.))
            m.cyl_shell_initial_radius=500.
            cyl._apply_cylinder_prepare_model_step(m,200.)
            m.prepare_umbilicus_tube_init(data)
            xyz=cyl._wrap_shell_numpy(m.current_cylinder_shell_xyz())
        if xyz.shape!=(6,17,3) or not np.array_equal(xyz[:,0],xyz[:,-1]) or not np.isfinite(xyz).all():
            raise RuntimeError('Unexpected initial surface')
        dst=tmp/'start'
        dst.mkdir()
        for i,k in enumerate('xyz'):
            tifffile.imwrite(dst/(k+'.tif'),xyz[...,i],metadata=None)
        meta=dict(scale=[.005,.005],format="tifxyz",type="seg",cylinder_shell_index=0,source=dict(radius=500,
            axis=sha256(axis.read_bytes()).hexdigest()),volume="20250821151803",
            cylinder_stage="umbilicus_radial_unoptimized",raw_sha256=sha256(xyz.tobytes()).hexdigest())
        (dst/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        if out.exists() or out.is_symlink():raise FileExistsError(out)
        dst.rename(out)
    print("Unoptimized example shell",out,meta["raw_sha256"])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lasagna',required=True,type=Path)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    make(a.lasagna,a.input,a.out)

