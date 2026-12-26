"""Audit two local wrapped shell catalogs with a common start."""

from __future__ import annotations

import argparse
import json
import os
import re
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "IGL_NUM_THREADS"):
        os.environ[key] = "1"

import itertools

import igl
import numpy as np
import tifffile


def edge_turns(side, normals):
    """Conservative fold warning on shared side edges, excluding cap seams."""
    length = np.linalg.norm(normals, axis=1)
    unit = normals / np.maximum(length[:, None], 1.0e-10)
    edge = np.sort(np.column_stack((side.ravel(), np.roll(side, -1, 1).ravel())), axis=1)
    order = np.lexsort(edge.T)
    shared = np.all(edge[order[1:]] == edge[order[:-1]], axis=1)
    a, b = order[:-1][shared] // 3, order[1:][shared] // 3
    valid = (length[a] > 1.0e-10) & (length[b] > 1.0e-10)
    dots = np.sum(unit[a[valid]] * unit[b[valid]], axis=1)
    return {
        "side_edge_pairs": int(dots.size),
        "fold_candidates": int((dots <= 0).sum()),
        "max_normal_turn_degrees": float(np.degrees(np.arccos(dots.min().clip(-1.0, 1.0))))
        if dots.size
        else None,
    }


EPS = 1.0e-4


def read(path):
    a = [tifffile.imread(Path(path) / (k + ".tif"), maxworkers=1).astype(np.float32) for k in "xyz"]
    return np.stack(a, -1)


def vectors(v, f):
    a, b, c = np.moveaxis(v[f], 1, 0)
    return np.cross(b - a, c - a)


def mesh(raw):
    a = np.asarray(raw, np.float32)
    if (
        a.ndim != 3
        or a.shape[2] != 3
        or a.shape[0] < 2
        or a.shape[1] < 4
        or np.any(a == -1.0)
        or not np.isfinite(a).all()
        or not np.allclose(a[:, 0], a[:, -1], atol=0.001, rtol=0.00001)
    ):
        raise ValueError("Malformed wrapped coordinates")
    seam = float(np.linalg.norm(a[:, 0] - a[:, -1], axis=-1).max())
    q = a[:, :-1].astype(np.float64)
    h, w = q.shape[:2]
    rings = q[[0, -1]]
    caps = rings.mean(1)
    v = np.concatenate((q.reshape(-1, 3), caps))
    ids = np.arange(h * w, dtype=np.int64).reshape(h, w)
    east = np.roll(ids, -1, 1)
    p, r, t, s = (u.ravel() for u in (ids[:-1], east[:-1], east[1:], ids[1:]))
    side = np.concatenate((np.stack((p, t, s), 1), np.stack((p, r, t), 1)))
    fans = np.concatenate(
        (
            np.stack((np.full(w, h * w), east[0], ids[0]), 1),
            np.stack((np.full(w, h * w + 1), ids[-1], east[-1]), 1),
        )
    )
    f = np.concatenate((side, fans)).astype(np.int64)
    cross = vectors(v, f)
    signed = float(np.sum((v[f[:, 0]] - v.mean(0)) * cross) / 6.0)
    edges = np.column_stack((f.ravel(), np.roll(f, -1, 1).ravel()))
    key = np.sort(edges, axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    balanced = np.bincount(inv.reshape(-1), weights=np.sign(edges[:, 1] - edges[:, 0]))
    bad_edge = int(np.sum((counts != 2) | (balanced != 0)))
    deg = np.linalg.norm(cross, axis=1) <= 1.0e-10
    axis = caps[1] - caps[0]
    fan_bad = int(np.count_nonzero((cross[len(side) :] @ axis) * np.repeat([-1.0, 1.0], w) <= 0))
    z0, z1 = float(rings[0, :, 2].max()), float(rings[1, :, 2].min())
    checks = {
        "shape": [h, w],
        "max_seam": seam,
        "signed_volume": signed,
        "edge_issues": bad_edge,
        "degenerate_sides": int(deg[: len(side)].sum()),
        "degenerate_caps": int(deg[len(side) :].sum()),
        "cap_orientation_issues": fan_bad,
        "end_z_spread": np.ptp(rings[:, :, 2], axis=1).tolist(),
        "nonpositive_volume": signed <= 0.0,
        "z_reversed": bool(axis[2] <= 0.0),
        "end_ranges_overlap": z0 >= z1,
    }
    checks.update(edge_turns(side, cross[: len(side)]))
    checks["warnings"] = [
        k
        for k in (
            "nonpositive_volume",
            "edge_issues",
            "degenerate_sides",
            "degenerate_caps",
            "cap_orientation_issues",
            "z_reversed",
            "end_ranges_overlap",
            "fold_candidates",
        )
        if checks[k]
    ]
    area = np.linalg.norm(cross[: len(side)], axis=1) / 2.0
    if area.sum() <= 0:
        raise ValueError("Zero-area sides")
    return {"v": v, "f": f, "side": side, "area": area, "z0": z0, "z1": z1, "checks": checks}


def bary(n):
    a = []
    for i in range(n):
        for j in range(n - i):
            for d in (1 / 3, 2 / 3) if i + j + 2 <= n else (1 / 3,):
                u = (i + d) / n
                v = (j + d) / n
                a.append([1 - u - v, u, v])
    assert len(a) == n * n
    return np.array(a)


def quant(x, weights, qs):
    if not len(x):
        return None
    order = np.argsort(x)
    c = np.cumsum(weights[order])
    where = np.searchsorted(c, np.asarray(qs) * c[-1])
    return x[order[np.minimum(where, len(x) - 1)]].tolist()


def scores(signed, w, direction):
    if not len(w):
        return None
    total = float(w.sum())
    wrong = direction * signed < -EPS
    out = {
        "area": total,
        "signed_quantiles_01_05_50_95_99": quant(signed, w, [0.01, 0.05, 0.50, 0.95, 0.99]),
        "min_signed": float(signed.min()),
        "max_signed": float(signed.max()),
    }
    for key, mask in (
        ("outside", signed > EPS),
        ("inside", signed < -EPS),
        ("contact", abs(signed) <= EPS),
        ("wrong", wrong),
    ):
        out[key + "_area"] = float(w[mask].sum())
        out[key + "_fraction"] = out[key + "_area"] / total
    bad = abs(signed[wrong])
    out["wrong_depth_50_95_99"] = quant(bad, w[wrong], [0.5, 0.95, 0.99])
    out["max_wrong_depth"] = float(bad.max()) if len(bad) else None
    out["mean_penetration"] = float(np.sum(bad * w[wrong]) / total)
    return out


def order(previous, new, direction, subdiv):
    if direction not in (-1, 1):
        raise ValueError("Direction must be +1 outward, -1 inward")
    v, f = previous["v"], previous["f"]
    tree = igl.AABB()
    tree.init(v, f)
    ok = new["area"] > 0
    xyz = new["v"][new["side"][ok]]
    sub = bary(subdiv)
    weights = np.repeat(new["area"][ok] / len(sub), len(sub))
    fields = []
    for i in range(0, len(xyz), 128):
        p = np.ascontiguousarray((sub @ xyz[i : i + 128]).reshape(-1, 3))
        d2, nearest, _ = tree.squared_distance(v, f, p)
        wind = np.asarray(igl.winding_number(v, f, p)).reshape(-1)
        if not (np.isfinite(d2).all() and np.isfinite(wind).all()):
            raise ValueError("Invalid libigl response")
        signed = np.where(wind > 0.5, -1.0, 1.0) * np.sqrt(np.maximum(d2, 0.0))
        cap = nearest >= len(previous["side"])
        core = (~cap) & (p[:, 2] > previous["z0"]) & (p[:, 2] < previous["z1"])
        warn = np.minimum(abs(wind), abs(wind - 1)) > 0.001
        fields.append(np.stack((signed, cap, core, warn)))
    signed, cap, core, warn = np.concatenate(fields, axis=1)
    core = core.astype(bool)
    total = float(weights.sum())
    return {
        "samples": len(weights),
        "per_triangle": len(sub),
        "side": scores(signed, weights, direction),
        "core": scores(signed[core], weights[core], direction),
        "cap_nearest_area": float(weights @ cap),
        "cap_nearest_fraction": float(weights @ cap) / total,
        "nonbinary_winding_area": float(weights @ warn),
        "nonbinary_winding_fraction": float(weights @ warn) / total,
    }


def seed_misses(s, seeds):
    v, f = s["v"], s["side"]
    tree = igl.AABB()
    tree.init(v, f)
    d2, _, _ = tree.squared_distance(v, f, np.ascontiguousarray(seeds, np.float64).reshape(-1, 3))
    return np.sqrt(np.maximum(d2, 0.0)).reshape(-1)


def describe(d):
    return {
        "misses": d.tolist(),
        "median": float(np.median(d)),
        "maximum": float(np.max(d)),
        "beyond50": int(np.sum(d > 50)),
        "beyond96": int(np.sum(d > 96)),
    }


def catalog(grids, seeds, direction):
    items = [mesh(g) for g in grids]
    transitions = []
    for old, new in itertools.pairwise(items):
        a = order(old, new, direction, 8)
        b = order(old, new, direction, 4)
        transitions.append(
            {
                "fine": a,
                "coarse": b,
                "wrong_fraction_difference": a["side"]["wrong_fraction"] - b["side"]["wrong_fraction"],
            }
        )
    area = sum(t["fine"]["side"]["area"] for t in transitions)
    wrong = sum(t["fine"]["side"]["wrong_area"] for t in transitions)

    report = {
        "shells": [s["checks"] for s in items],
        "transitions": transitions,
        "side_area": area,
        "wrong_area": wrong,
        "wrong_fraction": wrong / area if area else None,
    }
    if seeds is not None:
        d = np.array([seed_misses(x, seeds) for x in items])
        report.update(per_shell_miss=d.tolist(), first=describe(d[0]), best=describe(d.min(axis=0)))
    return report


def paired(a, b):
    changes = []
    for x, y in zip(a["transitions"], b["transitions"], strict=True):
        shell, control = x["fine"]["side"], y["fine"]["side"]
        changes.append(
            {
                "wrong_fraction_change": shell["wrong_fraction"] - control["wrong_fraction"],
                "mean_penetration_change": shell["mean_penetration"] - control["mean_penetration"],
            }
        )
    result = {"matched": changes}
    if "best" in a:
        delta = np.array(a["best"]["misses"]) - b["best"]["misses"]
        result.update(
            seed_change=delta.tolist(), improved=int(np.sum(delta < -EPS)), worse=int(np.sum(delta > EPS))
        )
    return result


def folders(root, count):
    """Read final ordinals only. Gaps and unexpected final names are errors."""
    if count < 2 or not root.is_dir():
        raise ValueError("Expected a catalog directory and at least two shells")
    entries = {}
    for path in root.glob("shell_*.tifxyz"):
        key = re.fullmatch(r"shell_([0-9]+)\.tifxyz", path.name)
        if not key or not path.is_dir():
            raise ValueError("Malformed final shell folder")
        index = int(key.group(1))
        if path.name != f"shell_{index:04d}.tifxyz" or index in entries:
            raise ValueError("Expected unique final shell_0001.tifxyz style names")
        entries[index] = path
    if sorted(entries) != list(range(1, count + 1)):
        raise ValueError("Missing or unexpected final shell ordinal")
    return [entries[i + 1] for i in range(count)]


def compare(barrier, disabled, direction, count, seeds=None, reverse=False):
    if direction not in ("inward", "outward"):
        raise ValueError("Choose inward or outward")
    if seeds is not None:
        s = np.asarray(seeds, float)
        if s.ndim != 2 or s.shape[1] != 3 or not len(s) or not np.isfinite(s).all():
            raise ValueError("Expected one or more finite XYZ seeds")
    paths = [folders(Path(root), count) for root in (barrier, disabled)]
    if reverse:
        paths = [p[::-1] for p in paths]
    first = [read(p[0]) for p in paths]
    if not np.array_equal(*first):
        raise ValueError("Different starting XYZ grids in the chosen order")
    sign = 1 if direction == "outward" else -1
    a, b = [catalog([q] + [read(x) for x in p[1:]], seeds, sign) for q, p in zip(first, paths, strict=True)]
    return {
        "direction": direction,
        "ordinals": list(range(count, 0, -1) if reverse else range(1, count + 1)),
        "same_start": True,
        "barrier": a,
        "disabled": b,
        "paired": paired(a, b),
        "versions": {
            "libigl": version("libigl"),
            "numpy": np.__version__,
            "tifffile": tifffile.__version__,
        },
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--barrier", type=Path, required=True)
    p.add_argument("--disabled", type=Path, required=True)
    p.add_argument("--count", type=int, required=True, help="Total including starting shell")
    p.add_argument("--direction", choices=("inward", "outward"), required=True)
    p.add_argument("--reverse", action="store_true", help="Traverse highest ordinal first in both catalogs")
    p.add_argument("--seed", nargs=3, metavar=("X", "Y", "Z"), type=float, action="append")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.output.exists() or any(
        a.output.resolve().is_relative_to(x.resolve()) for x in (a.barrier, a.disabled)
    ):
        p.error("Choose a fresh output outside both input folders")
    try:
        report = compare(a.barrier, a.disabled, a.direction, a.count, a.seed, a.reverse)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with a.output.open("x", encoding="utf-8") as f:
            f.write(text)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    for arm in ("barrier", "disabled"):
        block = report[arm]
        print(f"{arm} pooled wrong-side area {block['wrong_fraction']:.4%}")
        for i, t in enumerate(block["transitions"]):
            pair = report["ordinals"][i : i + 2]
            s = t["fine"]["side"]
            print(
                f"  {pair[0]} -> {pair[1]}   outside {s['outside_fraction']:.4%}   "
                f"inside {s['inside_fraction']:.4%}   contact {s['contact_fraction']:.4%}   "
                f"nonbinary winding {t['fine']['nonbinary_winding_fraction']:.4%}"
            )
        for i, checks in zip(report["ordinals"], block["shells"], strict=True):
            if checks["warnings"]:
                print(f"  Shell {i} warnings include " + ", ".join(checks["warnings"]))
        if "best" in block:
            print(f"  Median nearest seed miss {block['best']['median']:.3f} voxels")


if __name__ == "__main__":
    main()
