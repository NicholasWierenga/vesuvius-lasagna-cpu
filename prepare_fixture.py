"""Recreate a single bounded PHerc0211 example from a local mirror or explicit public GETs."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fixture import (AXIS, AXIS_HASH, CHANNELS, KEY_RANGES, MANIFEST, MANIFEST_HASH,
                     _read, chunk_keys, local_path, verify)

HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
URL = f"https://{HOST}/"
PREFIX = "PHerc0211/representations/predictions/lasagna/20250821151803-lasagna-20260419180421/"
DOC = PREFIX + "PHerc0211.lasagna.json"
LINE = "PHerc0211/representations/umbilicus/" + AXIS
SOURCE_HASH = "559e59ea44574280e900ad04bd9157f2df867d77016ac34859a7f43c8c3b2970"
ZARRAY = "0ad6d070c7164de9ce873a6cf18633223733b2481739453c53874a71174069ea"
ATTRS = {
    "nx": "b6987b478ec07f4fcce8cce231f5a2ea994743fc8f2b0d133251a32cdf297c20",
    "ny": "4996ab17b8aba7ae3bd85de2ed329af4bb8181b2b89b4e69f73fec7f82c2bb43",
    "grad_mag": "b049e7bcf70bb31dfe5968dbc69d7b7c4f1e2ab10e34610c2e42ab16382d374e",
}
BOX = [[r.start * 32 for r in KEY_RANGES], [r.stop * 32 for r in KEY_RANGES]]


def _checked(data, pin):
    if sha256(data).hexdigest() != pin:
        raise ValueError("The published source or local storage contract changed")
    return data


def _json(value):
    return json.dumps(value, indent=2, allow_nan=False).encode("utf8")


def _notice():
    window = ",".join(f"{a}:{b}" for a, b in zip(*BOX))
    return (
        "Partial PHerc0211 prediction arrays. Use only with the checked bounded loader.\n"
        "An ordinary Zarr reader silently fills missing chunks. Never rename the manifest.\n"
        "Each array retains global ZYX indices. The sole measured L2 window is\n"
        f"[{window}]. Require every trilinear stencil inside this box.\n"
        "Physical pitch 9.362 um native and 37.448 um L2. No spatial offset applied.\n"
        "Derived locally from Giorgio Angelotti et al., Vesuvius Challenge - CT Scans of\n"
        "Herculaneum Papyri. CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/\n"
        "https://scrollprize.org/data#how-to-cite\n"
        f"{URL}{DOC}\n{URL}{LINE}\n"
        "Only grad_mag, nx and ny L2 retained. Original axis and compressed chunks unchanged.\n"
    ).encode()


def _files(read):
    doc = json.loads(_checked(read(DOC), SOURCE_HASH))
    flags = dict(partial_data=True, requires_coverage_guard=True, sample="PHerc0211",
                 volume="20250821151803", voxel_um=9.362)
    groups = {name: doc["groups"][name] for name in CHANNELS}
    doc["umbilicus_json"] = AXIS
    doc["groups"] = groups
    # Canonical field order is part of the frozen, byte-for-byte manifest contract.
    doc.update(coverage_zyx={name: BOX for name in CHANNELS}, **flags)
    yield MANIFEST, _checked(_json(doc), MANIFEST_HASH)
    yield AXIS, _checked(read(LINE), AXIS_HASH)
    yield "BOUNDED.txt", _notice()
    for name in CHANNELS:
        parent = f"PHerc0211_{name}.ome.zarr"
        arr = parent + "/2/"
        attrs = json.loads(_checked(read(PREFIX + parent + "/.zattrs"), ATTRS[name]))
        level = attrs["multiscales"][0]
        level["datasets"] = [ds for ds in level["datasets"] if ds["path"] == "2"]
        attrs.update(coverage_zyx=BOX, **flags)
        yield parent + "/.zgroup", _json({"zarr_format": 2})
        yield parent + "/.zattrs", _json(attrs)
        yield arr + ".zarray", _checked(read(PREFIX + arr + ".zarray"), ZARRAY)
        yield arr + ".zattrs", _json(dict(coverage_zyx=BOX, native_spacing=4, level_voxel_um=37.448,
                                         sha256_rows=CHANNELS[name], **flags))
    for name in CHANNELS:
        for key in chunk_keys(name):
            yield key, read(PREFIX + key)


class _PublicRead:
    """Anonymous HTTPS, no redirects or credentials. At most one active request."""

    def __init__(self):
        from http.client import HTTPSConnection
        self.conn = HTTPSConnection(HOST, timeout=30)
        self.requests = self.reserved = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.conn.close()

    def __call__(self, key):
        from http.client import HTTPException
        from time import sleep
        for attempt in range(3):
            if self.requests >= 6250:
                raise RuntimeError("Request budget exhausted")
            self.requests += 1
            if self.requests % 500 == 0:
                import sys
                print(f"GET {self.requests}, {self.reserved:,} bytes reserved", file=sys.stderr, flush=True)
            try:
                self.conn.request("GET", "/" + key, headers={"Accept-Encoding": "identity"})
                with self.conn.getresponse() as response:
                    if response.status in (408, 429, 500, 502, 503, 504):
                        raise OSError(f"Temporary HTTP {response.status}")
                    if response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity":
                        raise ValueError(f"Unexpected HTTP {response.status} for {key}")
                    n = int(response.getheader("Content-Length", "0"))
                    if not 0 < n <= 65536 or self.reserved + n > 164_000_000:
                        raise RuntimeError("Unexpected object size or transfer budget exhausted")
                    self.reserved += n
                    data = response.read(n)
                    if len(data) != n:
                        raise OSError("Incomplete public object")
                    return data
            except (OSError, HTTPException):
                self.conn.close()
                if attempt == 2:
                    raise
                sleep(2 ** attempt)


def prepare(destination, *, mirror=None, fetch=False):
    """Stage, verify and publish to one new local directory. Select exactly one source."""
    if type(fetch) is not bool or fetch == (mirror is not None):
        raise ValueError("Specify either a local mirror or explicit public fetching")
    dest = local_path(destination)
    if dest.exists():
        raise FileExistsError(dest)
    if fetch:
        source = _PublicRead()
    else:
        base = local_path(mirror)
        if not base.is_dir() or dest.is_relative_to(base):
            raise ValueError("Use an existing mirror and a separate output directory")
        source = nullcontext(lambda key: _read(local_path(base / key), 65536))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bounded"
        with source as read:
            for key, data in _files(read):
                p = stage / key
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(data)
        receipt = verify(stage / MANIFEST)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", help="New, private output directory")
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--mirror", help="Local directory containing the public PHerc0211 tree")
    choices.add_argument("--fetch", action="store_true",
                         help="Explicitly GET only the fixed CC BY-NC example from the official public bucket")
    print(json.dumps(prepare(**vars(parser.parse_args())), sort_keys=True))

