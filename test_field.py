"""Local CPU preflight. Synthetic capped shells, no input files or fitted data.

Compare the adapter to direct libigl distance/winding calls and closed-form
distance to an extruded polygon. This does not compile or invoke Villa's C++
extension. Pass the pinned Lasagna source directory as the argument.
"""
from __future__ import annotations

from importlib.metadata import version
import json
import math

import shell_cpu
import igl
import numpy as np
import torch


def prism(concave,reverse):
    ring = ([(-6,-6),(6,-6),(6,6),(-6,6)] if not concave else
            [(8,0),(2,2),(0,8),(-2,2),(-8,0),(-2,-2),(0,-8),(2,-2)])
    if reverse:
        ring = ring[::-1]
    return torch.tensor([[(x,y,z) for x,y in ring] for z in (-6.,6.)],
                        dtype=torch.float64)


def analytic(points,polygon,reverse):
    """Distance to closed prism = separate transverse and axial distances."""
    xy,z = points[:,:2],points[:,2]
    interior = np.zeros(len(xy),bool)
    rim = np.full(len(xy),np.inf)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        edge = b-a
        v = xy-a
        if edge[1] != 0.:
            cut = (a[1]>xy[:,1]) != (b[1]>xy[:,1])
            interior ^= cut & (xy[:,0]<a[0]+edge[0]*v[:,1]/edge[1])
        u = np.clip((v@edge)/(edge@edge),0.,1.)
        rim = np.minimum(rim,np.linalg.norm(v-u[:,None]*edge,axis=1))
    cap = np.abs(z)-6.
    inside = interior & (cap<0.)
    distance = np.where(inside,np.minimum(rim,-cap),
                        np.hypot(np.where(interior,0.,rim),np.maximum(cap,0.)))
    return inside & (not reverse),distance


def encode(active,distance):
    # Nonnegative half-up rounding as in std::lround after float storage.
    stored = np.where(active,np.minimum(distance,2000.),0.).astype(np.float32)
    return np.fromiter((math.floor(255.*math.sqrt(float(v)/2000.)+.5)
                        for v in stored),dtype=np.uint8,count=len(stored))


def direct(points,v,f):
    winding = igl.winding_number(v,f,points)
    distance = np.sqrt(np.maximum(igl.point_mesh_squared_distance(points,v,f)[0],0.))
    signed = igl.signed_distance(points,v,f,igl.SIGNED_DISTANCE_TYPE_WINDING_NUMBER)[0]
    if not (np.isfinite(winding).all() and np.isfinite(distance).all()
            and np.isfinite(signed).all()):
        raise ValueError("Nonfinite binding result")
    return winding,distance,signed


def check(wrapper,concave,reverse,base,spacing,shape):
    tube = prism(concave,reverse)
    v,f = wrapper.capped_shell_mesh(tube)
    vertices = v.numpy().astype(np.float64)
    xyz = (np.indices(shape)[::-1].reshape(3,-1).T*spacing)+base
    w,d,s = direct(xyz,vertices,f.numpy())
    truth,dist = analytic(xyz,tube[0,:,:2].numpy(),reverse)
    boundary = dist<=1e-10
    away = ~boundary
    np.testing.assert_allclose(d,dist,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(w[away]>.5,truth[away])
    np.testing.assert_array_equal(s[away]<0.,truth[away])
    results = dict(points=len(d),boundary=int(boundary.sum()),
                   boundary_w_gt_half=int(np.count_nonzero(boundary & (w>.5))),
                   magnitude_disagreements=int(np.count_nonzero(np.abs(np.abs(s)-d)>1e-8)),
                   max_distance_diff=float(np.max(np.abs(d-dist))),byte_checks=0)
    for mode in ("inside","outside"):
        wanted = encode(truth if mode=="inside" else ~truth,dist)
        bound = encode(w>.5 if mode=="inside" else w<=.5,d)
        np.testing.assert_array_equal(wanted,bound)
        np.testing.assert_array_equal(bound[boundary],np.zeros(boundary.sum(),np.uint8))
        for chunk in (0,3,8):
            # No coarse interpolation here. The separate scalar tests cover it.
            out,cap = shell_cpu.build_violation_depth_volume(
                v,f,torch.tensor(base,dtype=torch.float64),
                torch.tensor(spacing,dtype=torch.float64),torch.tensor(shape),
                mode=mode,chunk_size=chunk,deep_interp_chunks=0.)
            if cap != 2000. or tuple(out.shape)!=(1,*shape):
                raise AssertionError("Unexpected field geometry")
            np.testing.assert_array_equal(out.numpy().ravel(),wanted)
            results["byte_checks"] += len(wanted)
    return results


def verify():
    wrapper = shell_cpu.install()
    records = []
    # Unit steps cover exact cap vertices, edges and face interiors. The
    # second lattice resolves subvoxel offsets around cap and wall crossings.
    for concave in (False,True):
        for reverse in (False,True):
            for base,step,shape in (((-10.,-10.,-8.),(1.,1.,1.),(17,21,21)),
                                    ((-.25,-.25,5.875),(.03125,.03125,.015625),(17,17,17)),
                                    ((5.875,-.125,-.125),(.015625,.03125,.03125),(9,9,17))):
                result = check(wrapper,concave,reverse,base,step,shape)
                records.append(dict(concave=concave,reversed=reverse,**result))
    return dict(libigl=version("libigl"),torch=torch.__version__,
                unique_geometry_grids=len(records),
                points=sum(t["points"] for t in records),
                exact_boundary_cases=sum(t["boundary"] for t in records),
                winding_gt_half_on_boundary=sum(t["boundary_w_gt_half"] for t in records),
                off_surface_winding_mismatches=0,
                signed_magnitude_disagreements=sum(t["magnitude_disagreements"] for t in records),
                max_analytic_distance_error=max(t["max_distance_diff"] for t in records),
                byte_comparisons=sum(t["byte_checks"] for t in records),byte_mismatches=0)


if __name__=="__main__":
    import sys
    from pathlib import Path
    from pin import verify as verify_source
    verify_source(sys.argv[1])
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
    torch.set_num_threads(1)
    print(json.dumps(verify(),indent=2,allow_nan=False))
