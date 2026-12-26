"""Local CPU adapter for Villa's capped-shell violation field, using libigl 2.6.3.

Call install(cyl_sdf_volume) before building any fields. The upstream Python
wrapper still constructs the mesh, caps, bounding box, lattice and metadata.
This module substitutes for the optional C++ extension in this process only.
It accepts closed, consistently oriented capped surfaces in L0 XYZ units.
See NOTES.md for provenance, test scope and deviations.
"""
from __future__ import annotations

import importlib
import math
import os
import sys

os.environ["IGL_NUM_THREADS"] = "1"
import igl
import numpy as np

BATCH = 65536


def install(module=None):
    """Install in the exact Python module consumed by optimizer.py."""
    if module is None:
        module = importlib.import_module("cyl_sdf_volume")
    if module._ext_module is not None and module._ext_module is not sys.modules[__name__]:
        raise RuntimeError("A different cylinder extension is already loaded")
    module._ext_module = sys.modules[__name__]
    return module


def _xyz(lo,hi,shape):
    # Flatten the ZYX raster with X fastest, returning XYZ triples.
    x,y,z = (int(d) for d in shape)
    k = np.arange(lo,hi,dtype=np.int64)
    return np.column_stack((k%x,k//x%y,k//(x*y)))


def _byte(depth,cap):
    # Native code saturates to float32 before converting back to double for
    # std::lround. Unlike torch.round, positive half ties round upward.
    stored = np.clip(depth,0.,cap).astype(np.float32).astype(np.float64)
    y = 255*np.sqrt(np.minimum(1.,stored/cap))
    whole = np.floor(y)
    return (whole + ((y-whole)>=.5)).astype(np.uint8)


def _interpolate(v,t):
    # Bit order for the corners is x + 2*y + 4*z.
    for w in t.T:
        v = v[:,::2]*(1.-w[:,None]) + v[:,1::2]*w[:,None]
    return v[:,0]


class _Surface:
    def __init__(self,v,f,mode):
        if mode not in ("inside","outside"):
            raise ValueError("Expected inside or outside mode")
        if (v.ndim!=2 or f.ndim!=2 or v.shape[1]!=3 or f.shape[1]!=3
                or min(len(v),len(f))<4 or not np.isfinite(v).all()
                or f.min()<0 or f.max()>=len(v)):
            raise ValueError("Invalid capped triangle mesh")
        self.v,self.f,self.mode = v,f,mode
        self.tree = igl.AABB()
        self.tree.init(v,f)
        self.lower,self.upper = v.min(0),v.max(0)

    def active(self,pts):
        # A closed oriented triangular surface has winding 0 outside its AABB.
        within = ((pts>=self.lower)&(pts<=self.upper)).all(axis=1)
        inside = np.zeros(len(pts),bool)
        if within.any():
            winding = igl.winding_number(self.v,self.f,pts[within])
            if not np.isfinite(winding).all():
                raise ValueError("Nonfinite winding number")
            inside[within] = winding>.5
        return inside if self.mode=="inside" else ~inside

    def distance(self,pts):
        if not len(pts):
            return np.empty(0)
        sq = self.tree.squared_distance(self.v,self.f,np.ascontiguousarray(pts))[0]
        if not np.isfinite(sq).all():
            raise ValueError("Nonfinite surface distance")
        return np.sqrt(np.maximum(0.,sq))


def _chunks(surface,dims,origin,spacing,cap,size,deep,blend):
    counts = (dims+size-1)//size
    count = math.prod(map(int,counts))
    start = _xyz(0,count,counts)*size
    stop = np.minimum(start+size,dims)
    span = stop-start
    mid = origin + .5*(start+stop)*spacing
    radius = np.sqrt(np.sum((.5*span*spacing)**2,axis=1))
    distance = surface.distance(mid)
    known = distance > radius
    active = surface.active(mid)
    low = distance-radius
    high = distance+radius
    threshold = max(deep,0.)*size*max(spacing)
    width = max(blend,0.)*size*max(spacing)
    use = known & active & (deep>0.)
    coarse = use & (low>=threshold+width)
    mixed = use & ~coarse & (high>threshold)
    far = known & active & ~mixed & ~coarse & (low>=cap)
    corners = np.zeros((count,8))
    correction = np.zeros(count)
    ids = np.flatnonzero(coarse|mixed)
    if len(ids):
        for i,bit in enumerate(_xyz(0,8,[2,2,2])):
            points = np.where(bit,stop[ids],start[ids])
            corners[ids,i] = surface.distance(origin+points*spacing)
        correction[ids] = distance[ids]-_interpolate(corners[ids],np.full((len(ids),3),.5))

    def query(grid,pts):
        cx,cy,cz = (grid//size).T
        idx = cx + counts[0]*(cy + counts[1]*cz)
        result = np.zeros(len(grid))
        selected = active[idx]
        uncertain = ~known[idx]
        if uncertain.any():
            selected[uncertain] = surface.active(pts[uncertain])
        exact = selected & ~coarse[idx] & ~far[idx]
        result[exact] = surface.distance(pts[exact])
        result[far[idx]] = cap
        take = coarse[idx] | mixed[idx]
        if take.any():
            h = idx[take]
            t = (grid[take]-start[h])/span[h]
            bubble = np.prod(4*t*(1.-t),axis=1)
            approx = np.maximum(0.,_interpolate(corners[h],t)+bubble*correction[h])
            dist = result[take]
            if width>0:
                u = np.clip((dist-threshold)/width,0.,1.)
                weight = u*u*(3.-2.*u)
            else:
                weight = (dist>=threshold).astype(np.float64)
            weight[coarse[h]] = 1.
            result[take] = dist*(1.-weight) + approx*weight
        return result
    return query


def build_violation_depth_volume(vertices, faces, origin_xyz, spacing_xyz, shape_zyx,
                                 depth_max=2000., mode="inside", progress_label="",
                                 requested_threads=0, chunk_size=8, deep_interp_chunks=10.,
                                 deep_blend_chunks=2.):
    """Return (CPU uint8 Tensor of shape 1,Z,Y,X, depth_max)."""
    import torch
    def array(x,dtype):
        if x.device.type!="cpu":
            raise ValueError("CPU tensors only")
        return np.ascontiguousarray(x.detach().numpy(),dtype=dtype)
    origin = array(origin_xyz,np.float64).reshape(3)
    spacing = array(spacing_xyz,np.float64).reshape(3)
    shape = array(shape_zyx,np.int64).reshape(3)
    cap = float(depth_max)
    if (not np.isfinite([*origin,*spacing,cap,deep_interp_chunks,deep_blend_chunks]).all()
            or cap<=0 or (shape<=0).any() or (spacing<=0).any()):
        raise ValueError("Invalid field geometry")
    surface = _Surface(array(vertices,np.float64),array(faces,np.int64),mode)
    dims = shape[::-1]
    count = math.prod(map(int,dims))
    result = np.empty(count,dtype=np.uint8)
    size = int(chunk_size)
    query = (_chunks(surface,dims,origin,spacing,cap,size,deep_interp_chunks,deep_blend_chunks)
             if size>0 else None)
    for lo in range(0,count,BATCH):
        hi = min(count,lo+BATCH)
        grid = _xyz(lo,hi,dims)
        pts = origin + grid*spacing
        if query is None:
            depth = np.zeros(hi-lo)
            use = surface.active(pts)
            depth[use] = surface.distance(pts[use])
        else:
            depth = query(grid,pts)
        result[lo:hi] = _byte(depth,cap)
    return torch.from_numpy(result.reshape(1,*shape)),cap


def build_inside_depth_volume(vertices,faces,origin_xyz,spacing_xyz,shape_zyx,
                              progress_label="",requested_threads=0,chunk_size=8,
                              deep_interp_chunks=10.,deep_blend_chunks=2.):
    return build_violation_depth_volume(
        vertices,faces,origin_xyz,spacing_xyz,shape_zyx,2000.,"inside",
        progress_label,requested_threads,chunk_size,deep_interp_chunks,deep_blend_chunks)
