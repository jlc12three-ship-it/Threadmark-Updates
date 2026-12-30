"""Deterministic download failures with a disposable model directory, no network."""
from contextlib import ExitStack
from hashlib import sha256
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

sys.path.insert(0, str(Path.cwd() / "engine"))
import model_cache as cache

DATA = b"0123456789"
URL = "https://models.invalid/weights?token=private-value"
SPEC = dict(url=URL, size=len(DATA), sha256=sha256(DATA).hexdigest())


class Response(io.BytesIO):
    def __init__(self, data, span=None, length=None, url=URL, fault=None):
        super().__init__(data)
        self.url = url
        self.status = 206 if span else 200
        self.headers = {}
        if span:
            self.headers["Content-Range"] = span
        if length is not None:
            self.headers["Content-Length"] = str(length)
        self.fault = fault

    def geturl(self):
        return self.url

    def read1(self, size):
        block = super().read1(size)
        if not block and self.fault:
            raise self.fault
        return block


class DownloadTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.file = self.folder / "model.bin"
        self.file.write_bytes(b"prior")
        self.open = stack.enter_context(patch.object(cache.urllib.request, "urlopen"))
        self.backoff = stack.enter_context(patch.object(cache.time, "sleep"))
        stack.enter_context(patch.object(cache.ssl, "create_default_context"))
        self.clock = stack.enter_context(patch.object(cache.time, "monotonic", return_value=0))

    def download(self, responses, ranges, spec=SPEC, expected=DATA, fail=False):
        self.open.side_effect = responses
        progress = []

        def report(received):
            self.assertEqual(self.file.read_bytes(), b"prior")
            self.assertLessEqual(received, spec.get("archive_size", spec["size"]))
            progress.append(received)

        if fail:
            with self.assertRaises(RuntimeError) as result:
                cache.install(self.file, spec, report)
            self.assertNotIn("private-value", str(result.exception))
            self.assertTrue(result.exception.__suppress_context__)
            expected = b"prior"
        else:
            cache.install(self.file, spec, report)
        self.assertEqual(self.file.read_bytes(), expected)
        self.assertEqual(list(self.folder.iterdir()), [self.file])
        requests = [c.args[0] for c in self.open.call_args_list]
        self.assertEqual([r.get_header("Range") for r in requests], ranges)
        self.assertTrue(all(r.full_url == URL for r in requests))
        self.assertEqual(self.backoff.call_count, len(requests)-1)
        return progress

    def test_disconnect_and_truncated_range(self):
        received = self.download([
            Response(DATA[:3], length=10, fault=TimeoutError()),
            Response(DATA[3:6], "bytes 3-9/10", length=7),
            Response(DATA[6:], "bytes 6-9/10", length=4),
        ], [None, "bytes=3-", "bytes=6-"])
        self.assertEqual(received, [3, 6, 10])

    def test_ignored_range_starts_at_zero(self):
        received = self.download([Response(DATA[:4]), Response(DATA)], [None, "bytes=4-"])
        self.assertEqual(received, [4, 0, 10])

    def test_wrong_offset_never_appended(self):
        self.download([Response(DATA[:3]), Response(DATA[3:], "bytes 2-8/10"),
                       Response(DATA)], [None, "bytes=3-", None])

    def test_bad_checksum_restarts_cleanly(self):
        self.download([Response(DATA[:3]), Response(b"x"*7, "bytes 3-9/10"),
                       Response(DATA)], [None, "bytes=3-", None])

    def test_range_not_supported(self):
        error = urllib.error.HTTPError(URL, 416, "range unavailable", {}, io.BytesIO())
        self.download([Response(DATA[:2]), error, Response(DATA)], [None, "bytes=2-", None])
        self.assertTrue(error.closed)

    def test_stall_reconnects(self):
        self.clock.side_effect = [0, 47, 50, 51]
        self.download([Response(DATA[:3], fault=AssertionError("stall ignored")),
                       Response(DATA[3:], "bytes 3-9/10")], [None, "bytes=3-"])

    def test_steady_slow_transfer_continues(self):
        data = DATA * 64000
        spec = dict(url=URL, size=len(data), sha256=sha256(data).hexdigest())
        self.clock.side_effect = [0, 26, 52, 78, 104, 130]
        self.download([Response(data)], [None], spec, data)

    def test_bounded_and_atomic(self):
        self.download([Response(DATA, url="http://models.invalid/"), Response(DATA, length=12),
                       Response(DATA+b"x"), Response(b"x"*10)], [None]*4, fail=True)
        self.assertEqual([c.args[0] for c in self.backoff.call_args_list], [1, 2, 4])

    def test_speaker_archive_resume_and_verify(self):
        member = tarfile.TarInfo("weights/segmentation.onnx")
        member.size = len(DATA)
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:bz2") as z:
            z.addfile(member, io.BytesIO(DATA))
        archive = stream.getvalue()
        size = len(archive)
        spec = dict(SPEC, member=member.name, archive_size=size,
                    archive_sha256=sha256(archive).hexdigest())
        self.download([Response(archive[:8]), Response(archive[8:], f"bytes 8-{size-1}/{size}")],
                      [None, "bytes=8-"], spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
