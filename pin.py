"""Offline Lasagna source preflight. Network activity requires explicit --fetch."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
MANIFEST_SHA256 = "a85c74e6c82d4271ff85b2354912841954dbc7c8c7588b899b2bb47307200231"
NOTICE_SHA256 = "87070eec603117b5365e2172999e81b08890aef91c1673383cf9779ee9c89976"
HERE = Path(__file__).resolve().parent


def _read(path, limit):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or linked source file: {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    if len(raw)>limit:
        raise ValueError(f"Oversized source file: {path.name}")
    return raw.replace(b"\r\n",b"\n")


def _files():
    raw = _read(HERE/"sources.json",16384)
    if sha256(raw).hexdigest()!=MANIFEST_SHA256:
        raise ValueError("Lasagna source manifest digest mismatch")
    index = json.loads(raw)
    if index["commit"]!=COMMIT or len(index["files"])!=46:
        raise ValueError("Wrong Villa source revision")
    return index["files"]


def _validate(name, raw, expected):
    digest,size = expected
    if len(raw)!=size or sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Missing or changed Villa source: {name}")


def verify(lasagna_dir):
    """Check only the native CPU cylinder subset. Never import or fetch Villa."""
    root = Path(lasagna_dir).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    files = _files()
    for name,spec in files.items():
        path = root/name
        if path.resolve()!=path:
            raise ValueError(f"Linked or redirected Villa source: {name}")
        _validate(name,_read(path,2*spec[1]),spec)
    return dict(commit=COMMIT, manifest_sha256=MANIFEST_SHA256, files=len(files),
                bytes=sum(size for _,size in files.values()))


def check_dependencies(*, barrier=True, seed=False):
    """Optional metadata check for the local Python reader. Never install packages."""
    expected = {"numpy":"numpy","torch":"torch","tifffile":"tifffile",
                "zarr":"zarr","numcodecs":"numcodecs"}
    if barrier:
        expected.update(libigl="igl",scipy="scipy")
    if seed:
        expected["scipy"]="scipy"
    versions,missing = {},[]
    for dist,module in expected.items():
        try:
            versions[dist] = metadata.version(dist)
            if util.find_spec(module) is None:
                missing.append(dist)
        except metadata.PackageNotFoundError:
            missing.append(dist)
    if missing:
        raise ImportError("Missing CPU runtime dependencies: "+", ".join(missing))
    if versions["zarr"].split(".")[0]!="3":
        raise ImportError("The local field reader requires Zarr Python 3")
    if barrier and versions["libigl"]!="2.6.3":
        raise ImportError("The CPU barrier was checked with libigl==2.6.3")
    return versions


def _remote(name, spec):
    """One public, commit-pinned text file. No ambient credentials or redirects."""
    from http.client import HTTPSConnection
    conn = HTTPSConnection("raw.githubusercontent.com",timeout=30)
    try:
        conn.request("GET",f"/ScrollPrize/villa/{COMMIT}/lasagna/{name}",
                     headers={"Accept-Encoding":"identity","User-Agent":"lasagna-source-pin/1"})
        with conn.getresponse() as reply:
            if reply.status!=200:
                raise RuntimeError(f"Villa source {name} returned HTTP {reply.status}")
            raw = reply.read(spec[1]+1)
    finally:
        conn.close()
    _validate(name,raw,spec)
    return raw


def fetch(destination):
    """Create a new Villa source root with lasagna/ and LICENSE. No existing target."""
    dst = Path(destination).absolute()
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    files = _files()
    notice = _read(HERE/"LICENSE.villa",4096)
    if sha256(notice).hexdigest()!=NOTICE_SHA256:
        raise ValueError("Villa license digest mismatch")
    with TemporaryDirectory(prefix=".villa-",dir=dst.parent) as tmp:
        stage = Path(tmp)/"checkout"
        stage.mkdir()
        (stage/"LICENSE").write_bytes(notice)
        root = stage/"lasagna"
        for name,spec in files.items():
            path = root/name
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(_remote(name,spec))
        result = verify(root)
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        stage.rename(dst)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lasagna_dir",nargs="?",type=Path,help="Existing Villa lasagna/ directory")
    ap.add_argument("--fetch",metavar="NEW_VILLA_ROOT",type=Path,
                    help="Explicitly fetch the pinned subset into a new root, including lasagna/")
    ap.add_argument("--check-deps",action="store_true",help="Also check local CPU package metadata")
    args = ap.parse_args(argv)
    if (args.fetch is None)==(args.lasagna_dir is None):
        ap.error("Provide an existing lasagna directory or --fetch NEW_VILLA_ROOT")
    deps = check_dependencies() if args.check_deps else None
    result = verify(args.lasagna_dir) if args.fetch is None else fetch(args.fetch)
    if deps is not None:
        result["dependencies"] = deps
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
