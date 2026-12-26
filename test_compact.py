"""Offline CPU regression. Run python -B -s test_compact.py PATH_TO_VILLA/lasagna.

Exercise the pinned prefetch, sync, sampling and gradient paths with generated
bytes. All stock controls run before the process-wide compact installation.
"""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest import TestCase

from pin import verify


def main(root):
    verify(root)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["LASAGNA_CHECK_SPARSE_CACHE"] = "1"
    import numpy as np
    import torch
    import compact

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(root))

    # fit_data imports vc_reader, but this test supplies the sole reader.
    def forbid_io(*args, **kwargs):
        raise AssertionError("Unexpected volume access")

    vc = ModuleType("vc_reader")
    vc.__path__ = []
    vc.reader = ModuleType("vc_reader.reader")
    vc.reader.open_zarr = forbid_io
    sys.modules.update({"vc_reader": vc, "vc_reader.reader": vc.reader})
    import fit_data
    import sparse_pool_cache as pool
    import sparse_pool_ops as ops

    check = TestCase()
    for module in (fit_data, pool, ops):
        check.assertEqual(Path(module.__file__).resolve().parent, root)

    class Synthetic:
        dtype = np.uint8
        location = "synthetic"

        def read_regions(self, regions, *, out):
            for ((z, y, x), shape), dst in zip(regions, out, strict=True):
                k, j, i = np.ogrid[0:shape[0], 0:shape[1], 0:shape[2]]
                dst[:] = (3*(z+k) + 5*(y+j) + 7*(x+i) + 11) % 251
            return out

    def cases():
        for factor, level, x in (
            (1., 0, 32.), (2., 0, 64.), (.5, 0, 16.), (1.25, 0, 40.),
            (1.7, 0, 54.4), (1.7, 0, 54.39), (1.7, 0, 54.41),
            (1.7, 2, 217.6), (2.3, 0, 73.6), (1., 2, 128.),
            # Same float32 pitch as 1.7, opposite owner for x=54.4.
            (float(np.float32(1.7)), 0, 54.4),
        ):
            yield (factor, level, x), factor, (factor*2**level,)*3, (0.,)*3, [
                (x, 6., 6.), (x, 9., 6.), (x, 9., 9.)]
        for factor, level in ((1.7, 0), (1.7, 2), (2.3, 0), (2.3, 1)):
            step = factor*2**level
            for edge in (32, 64):
                for sign in (-1, 1):
                    x = float(np.nextafter(np.float32(edge*step), np.float32(sign*np.inf)))
                    yield (factor, level, x), factor, (step,)*3, (0.,)*3, [(x, 9., 6.)]
        yield "mixed XYZ", 1., (1.7, 2.3, .5), (10., -2., 100.), [
            (64.4, 71.6, 132.25), (64.39, 71.61, 132.25), (64.4, 71.6, 132.25)]

    def sample(case, *, compact_mode):
        label, factor, spacing, origin, points = case
        xyz = torch.tensor([[points]], dtype=torch.float32, requires_grad=True)
        shape = (96, 96, 96)
        with redirect_stdout(StringIO()):
            cache = pool.PooledChunkGroupCache(
                channels=["grad_mag"], reader=Synthetic(), vol_shape_zyx=shape,
                channel_indices={"grad_mag": 0}, is_3d_zarr=True, device=torch.device("cpu"))
        field = fit_data.FitData3D(
            None, None, None, None, None, None, None, origin, spacing,
            channel_spacing={"grad_mag": spacing}, source_to_base=factor,
            _vol_size=shape, sparse_caches={"grad_mag": cache})
        if compact_mode and label == (1., 0, 32.):
            with check.assertRaisesRegex(RuntimeError, "sparse chunk cache miss before"):
                field.grid_sample_fullres(xyz, channels={"grad_mag"})
        cache.prefetch(xyz, origin, field._spacing_for("grad_mag"))
        cache.sync()
        value = field.grid_sample_fullres(xyz, channels={"grad_mag"}).grad_mag
        diff = field.grid_sample_fullres(xyz, channels={"grad_mag"}, diff=True).grad_mag
        gradient, = torch.autograd.grad(diff.sum(), xyz)
        if compact_mode:
            # Each of the eight native taps addresses a slot in the padded pool.
            # All must exist, and every loaded slot must actually be used.
            valid, offsets, *_ = ops._locate(
                xyz.detach().reshape(-1, 3), cache.chunk_table, 1, torch.tensor(origin),
                torch.tensor([1./s for s in spacing], dtype=torch.float32), clamp_first=False)
            check.assertTrue(valid.all().item(), label)
            check.assertEqual(set((offsets // ops.BRICK).flatten().tolist()), set(range(cache._used)), label)
            cache.prefetch(xyz, origin, spacing)
            check.assertFalse(cache._pending, label)
        result = (value, diff, gradient)
        check.assertTrue(all(torch.isfinite(v).all().item() for v in result), label)
        return tuple(v.detach().numpy().tobytes() for v in result)

    controls = [(case, sample(case, compact_mode=False)) for case in cases()]
    compact.install_compact()
    misses = []
    for case, reference in controls:
        try:
            check.assertEqual(sample(case, compact_mode=True), reference, case[0])
        except RuntimeError as err:
            if "sparse chunk cache miss before" not in str(err):
                raise
            misses.append(case[0])
    check.assertEqual(misses, [], "Cold-cache misses at (scale, level, X) or named probe")
    print(f"PASS {len(controls)} cold caches matched stock values, gradients and required slots")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
