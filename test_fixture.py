"""Offline, standard-library fixture checks. No connection or real inputs required."""
from hashlib import sha256
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fixture
import prepare_fixture as build


class FixtureTest(unittest.TestCase):
    def test_only_the_fixed_inputs(self):
        keys = {k for name in fixture.CHANNELS for k in fixture.chunk_keys(name)}
        self.assertEqual(len(keys), 6048)
        self.assertEqual(set(fixture.CHANNELS), {"nx", "ny", "grad_mag"})
        with self.assertRaises(ValueError):
            list(fixture.chunk_keys("unknown"))
        with self.assertRaises(ValueError):
            fixture.local_path("https://example.invalid/input")
        with self.assertRaises(ValueError):
            fixture.local_path("//example.invalid/input")

    def test_missing_extra_and_altered_files(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                fixture._layout(d, ["piece"])
            (d / "piece").write_bytes(b"a")
            digest = sha256(f"piece\t1\t{sha256(b'a').hexdigest()}\n".encode()).hexdigest()
            self.assertEqual(fixture._aggregate(d, ["piece"], digest, "test"), 1)
            (d / "piece").write_bytes(b"b")
            with self.assertRaises(ValueError):
                fixture._aggregate(d, ["piece"], digest, "test")
            (d / "unexpected").mkdir()
            with self.assertRaises(ValueError):
                fixture._layout(d, ["piece"])
            (d / fixture.MANIFEST).write_bytes(b"{}")
            with self.assertRaises(ValueError):
                fixture.verify(d / fixture.MANIFEST)

    def test_source_required_and_no_overwrites(self):
        with TemporaryDirectory() as tmp, patch("http.client.HTTPSConnection") as network:
            d = Path(tmp).resolve()
            mirror = d / "mirror"
            mirror.mkdir()
            with self.assertRaises(ValueError):
                build.prepare(d / "new")
            with self.assertRaises(ValueError):
                build.prepare(d / "new", mirror=mirror, fetch=True)
            with self.assertRaises(FileExistsError):
                build.prepare(mirror, fetch=True)
            with self.assertRaises(FileNotFoundError):
                build.prepare(d / "new", mirror=mirror)
            self.assertEqual(list(d.iterdir()), [mirror])
            network.assert_not_called()

    def test_http_limits_without_network(self):
        class Response(io.BytesIO):
            status = 200
            size = 3

            def getheader(self, name, default):
                return str(self.size) if name == "Content-Length" else default

        def response(status, size):
            obj = Response(b"abc")
            obj.status, obj.size = status, size
            return obj

        with patch("http.client.HTTPSConnection") as net, patch("time.sleep"):
            conn = net.return_value
            conn.getresponse.side_effect = [response(503, 0), response(200, 3),
                                            response(302, 3), response(200, 70000)]
            with build._PublicRead() as read:
                self.assertEqual(read(build.DOC), b"abc")
                self.assertEqual((read.requests, read.reserved), (2, 3))
                with self.assertRaises(ValueError):
                    read(build.DOC)
                with self.assertRaises(RuntimeError):
                    read(build.DOC)
                read.requests = 6250
                with self.assertRaises(RuntimeError):
                    read(build.DOC)
                self.assertEqual(conn.request.call_count, 4)

    @unittest.skipUnless(os.environ.get("CHECK_BOUNDED_MANIFEST"), "optional local fixture")
    def test_real_fixture_with_read_faults(self):
        path = os.environ["CHECK_BOUNDED_MANIFEST"]
        self.assertEqual(fixture.verify(path)["chunks"], 6048)
        original = fixture._read
        for target in (fixture.AXIS, ".zarray", next(fixture.chunk_keys("nx"))):
            def changed(file, limit):
                data = original(file, limit)
                if file.as_posix().endswith("/" + target):
                    return data[:-1] + bytes([data[-1] ^ 1])
                return data

            with patch.object(fixture, "_read", changed), self.assertRaises(ValueError):
                fixture.verify(path)


if __name__ == "__main__":
    unittest.main()

