"""Offline preflight tests, without installing or executing Villa."""
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import pin


@pytest.fixture
def scratch():
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        yield Path(tmp)


@pytest.fixture
def tiny(monkeypatch):
    toy = {"demo.py":b"raise AssertionError('not imported')\n","configs/demo.json":b"{}\n"}
    specs = {k:[sha256(v).hexdigest(),len(v)] for k,v in toy.items()}
    monkeypatch.setattr(pin,"_files",lambda:specs)
    monkeypatch.setattr(pin,"_remote",lambda name,spec:toy[name])
    return toy


def test_pin_integrity(monkeypatch,scratch):
    assert len(pin._files())==46
    assert "configs/init_cyl.json" in pin._files()
    assert "init_shell_index.py" in pin._files()
    assert "fit.py" not in pin._files()
    assert "vc3d_fiber_format_adapter.py" not in pin._files()
    monkeypatch.setattr(pin,"HERE",scratch)
    (scratch/"sources.json").write_bytes(b'{"files":{"../../wrong":true}}')
    with pytest.raises(ValueError,match="digest"):
        pin.verify(scratch)


def test_materialize_and_tamper(scratch,tiny):
    dst = scratch/"villa"
    receipt = pin.fetch(dst)
    assert (dst/"LICENSE").read_bytes().startswith(b"MIT License")
    root = dst/"lasagna"
    assert pin.verify(root)==receipt
    with pytest.raises(FileExistsError):
        pin.fetch(dst)
    f = root/"demo.py"
    f.write_bytes(tiny["demo.py"].replace(b"\n",b"\r\n"))
    assert pin.verify(root)==receipt
    f.write_bytes(tiny["demo.py"].replace(b"not",b"yes"))
    with pytest.raises(ValueError,match="changed"):
        pin.verify(root)
    f.unlink()
    with pytest.raises(ValueError,match="Missing"):
        pin.verify(root)


def test_bad_fetch_leaves_no_output(scratch,tiny,monkeypatch):
    monkeypatch.setattr(pin,"_remote",lambda name,spec:b"bad")
    with pytest.raises(ValueError):
        pin.fetch(scratch/"villa")
    assert not list(scratch.iterdir())


def test_missing_dep_and_wrong_zarr(monkeypatch):
    def package(name):
        if name=="libigl":
            raise metadata.PackageNotFoundError(name)
        return "3.1.0"
    monkeypatch.setattr(pin.metadata,"version",package)
    monkeypatch.setattr(pin.util,"find_spec",lambda k:True)
    assert pin.check_dependencies(barrier=False)["zarr"]=="3.1.0"
    with pytest.raises(ImportError,match="libigl"):
        pin.check_dependencies()
    monkeypatch.setattr(pin.metadata,"version",lambda k:"2.6.3")
    with pytest.raises(ImportError,match="Zarr"):
        pin.check_dependencies()


def test_no_default_network(scratch,tiny,monkeypatch):
    monkeypatch.setattr(pin,"_remote",lambda *args:pytest.fail("unexpected fetch"))
    with pytest.raises(ValueError,match="Missing"):
        pin.main([str(scratch)])
    with pytest.raises(SystemExit):
        pin.main([])
