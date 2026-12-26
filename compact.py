"""Opt-in containment-only prefetch on CPU. Keep the native sampler and abort on misses."""
import os

import numpy as np
import torch


def required_chunks(xyz,chunk_table,origin,spacing):
    """Native _locate uses float32 global coordinates to select one 34-cube per sample."""
    if (xyz.device.type!="cpu" or xyz.dtype!=torch.float32 or xyz.shape[-1]!=3 or
            chunk_table.dtype!=torch.int32 or chunk_table.ndim!=3 or chunk_table.device.type!="cpu"):
        raise ValueError("Expected native CPU 32-bit sample grid and integer slots")
    p=xyz.detach().reshape(-1,3).numpy()
    sp=spacing.detach().reshape(3) if isinstance(spacing,torch.Tensor) else spacing
    step=torch.as_tensor(sp,dtype=torch.float32,device="cpu").reshape(3).numpy()
    shift=torch.as_tensor(origin,dtype=torch.float32,device="cpu").detach().reshape(1,3).numpy()
    if (not np.isfinite(p).all() or not np.isfinite(shift).all()
            or not np.isfinite(step).all() or not (step>0).all()):
        raise ValueError("Nonfinite prefetch geometry or invalid sampling pitch")
    # Match FitData3D._grid_sample_sparse. Rounding the spacing before
    # inversion can move a sample into the adjacent chunk.
    inv=torch.tensor([1.0 / s for s in sp],dtype=torch.float32,device="cpu").numpy()
    ijk=np.floor(((p-shift)*inv)/np.float32(32.0))
    if not np.all((ijk>=0)&(ijk<np.array(chunk_table.shape[::-1]))):
        raise IndexError("Prefetch requested coordinates outside the global native chunk grid")
    xyz_idx=ijk.astype(np.int64)
    x,y,z=xyz_idx.T
    pending=chunk_table.numpy()[z,y,x]<0
    if not pending.any():
        return torch.empty((0,3),dtype=torch.long)
    coords=np.unique(xyz_idx[pending,::-1],axis=0)
    return torch.from_numpy(np.ascontiguousarray(coords))


def _prefetch(self,xyz_fullres,origin,spacing):
    """Receive the original spacing before the native prefetch casts it."""
    if self.device.type!="cpu":
        raise ValueError("Compact prefetch requires a CPU cache")
    with torch.no_grad():
        coords=required_chunks(xyz_fullres,self._table_host,origin,spacing)
    self._pending.update(dict.fromkeys(tuple(int(v) for v in row) for row in coords.tolist()))


def install_compact():
    """Process-wide opt-in before loading any pools. No optimizer or interpolation edits."""
    import sparse_pool_ops
    from sparse_pool_cache import PooledChunkGroupCache
    if sparse_pool_ops.CHUNK!=32 or sparse_pool_ops.PADDED!=34:
        raise ValueError("Unexpected native chunk scheme")
    os.environ["LASAGNA_CHECK_SPARSE_CACHE"]="1"
    PooledChunkGroupCache.prefetch=_prefetch
