import gzip
import hashlib
import io
import itertools
import struct
import unittest
import urllib.error
from pathlib import Path

import numpy as np

import support
from cc001 import mnist
from cc001.config import TRAIN_ROLES, AcquisitionConfig, FileSpec, IdxConfig
from cc001.hashing import sha256_file
from cc001.mnist import (
    ChecksumMismatchError, DownloadError, IdxFormatError, TestSplitLockedError,
    check_image_label_consistency, class_counts_of, ensure_file, ensure_training_files,
    load_test_split, load_training_data, parse_idx_images, parse_idx_labels,
    read_gzip_payload, verify_training_files,
)

IDX = IdxConfig(image_magic=2051, label_magic=2049, train_count=20, test_count=10, rows=4, cols=3, label_min=0, label_max=9)


def image_bytes(count=20, rows=4, cols=3, magic=2051, trim=0, extra=0):
    body = bytes((i * 7) % 256 for i in range(count * rows * cols))
    data = struct.pack(">IIII", magic, count, rows, cols) + body
    return data[: len(data) - trim] + b"\x00" * extra


def label_bytes(count=20, magic=2049, labels=None, trim=0, extra=0):
    body = bytes(labels if labels is not None else [i % 10 for i in range(count)])
    data = struct.pack(">II", magic, count) + body
    return data[: len(data) - trim] + b"\x00" * extra


class FakeResponse:
    def __init__(self, data, address="https://example.org/mnist/file.gz", error=None):
        self._stream = io.BytesIO(data)
        self._address = address
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        if self._error is not None:
            raise self._error
        return self._stream.read(size)

    def geturl(self):
        return self._address


class FakeOpener:
    def __init__(self, files, **options):
        self.files = files
        self.options = options
        self.requests = []

    def __call__(self, url, timeout):
        self.requests.append((url, timeout))
        return FakeResponse(self.files[url.rsplit("/", 1)[1]], **self.options)


def acquisition_for(payloads, base="https://example.org/mnist/", max_bytes=10_000, total=300):
    names = {
        "train_images": "train-images-idx3-ubyte.gz", "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz", "test_labels": "t10k-labels-idx1-ubyte.gz",
    }
    files = tuple(FileSpec(name=names[r], role=r, sha256=hashlib.sha256(payloads[names[r]]).hexdigest()) for r in names)
    return AcquisitionConfig(base_url=base, files=files, network_timeout_seconds=30,
                             total_download_timeout_seconds=total, max_download_bytes=max_bytes)


def gz(data):
    return gzip.compress(data, mtime=0)


class IdxParserTests(unittest.TestCase):
    def test_valid_images_and_labels(self):
        images = parse_idx_images(image_bytes(), IDX, 20)
        labels = parse_idx_labels(label_bytes(), IDX, 20)
        self.assertEqual(images.shape, (20, 12))
        self.assertEqual(images.dtype, np.uint8)
        self.assertEqual(labels.shape, (20,))
        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(int(images[1, 0]), (12 * 7) % 256)
        check_image_label_consistency(images, labels)

    def test_arrays_are_read_only_views_of_the_payload(self):
        images = parse_idx_images(image_bytes(), IDX, 20)
        self.assertFalse(images.flags.writeable)
        with self.assertRaises(ValueError):
            images[0, 0] = 1

    def test_image_errors(self):
        cases = [
            (image_bytes(magic=2049), "magic number"),
            (image_bytes(count=19), "image count is 19"),
            (image_bytes(rows=5), "dimensions"),
            (image_bytes(cols=2), "dimensions"),
            (image_bytes(trim=1), "truncated"),
            (image_bytes(extra=1), "trailing"),
            (b"\x00\x00\x08", "too short"),
            (b"", "too short"),
        ]
        for payload, expected in cases:
            with self.subTest(expected=expected, size=len(payload)):
                with self.assertRaisesRegex(IdxFormatError, expected):
                    parse_idx_images(payload, IDX, 20)

    def test_label_errors(self):
        cases = [
            (label_bytes(magic=2051), "magic number"),
            (label_bytes(count=19), "label count is 19"),
            (label_bytes(trim=1), "truncated"),
            (label_bytes(extra=2), "trailing"),
            (b"\x00\x00", "too short"),
            (label_bytes(labels=[0] * 19 + [10]), "outside"),
            (label_bytes(labels=[255] * 20), "outside"),
        ]
        for payload, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(IdxFormatError, expected):
                    parse_idx_labels(payload, IDX, 20)

    def test_image_and_label_counts_must_agree(self):
        images = parse_idx_images(image_bytes(count=20), IDX, 20)
        labels = parse_idx_labels(label_bytes(count=10), IDX, 10)
        with self.assertRaisesRegex(IdxFormatError, "20 images but 10 labels"):
            check_image_label_consistency(images, labels)

    def test_class_counts_require_every_class(self):
        counts = class_counts_of(parse_idx_labels(label_bytes(), IDX, 20), IDX)
        self.assertEqual(counts, (2,) * 10)
        with self.assertRaisesRegex(IdxFormatError, "absent"):
            class_counts_of(parse_idx_labels(label_bytes(labels=[0, 1] * 10), IDX, 20), IDX)

    def test_gzip_payload_limits(self):
        with support.scratch_dir() as folder:
            good = Path(folder) / "good.gz"
            good.write_bytes(gz(image_bytes()))
            self.assertEqual(read_gzip_payload(good, len(image_bytes())), image_bytes())
            with self.assertRaisesRegex(IdxFormatError, "longer than"):
                read_gzip_payload(good, len(image_bytes()) - 1)
            truncated = Path(folder) / "truncated.gz"
            truncated.write_bytes(gz(image_bytes())[:-12])
            with self.assertRaisesRegex(IdxFormatError, "truncated or corrupt"):
                read_gzip_payload(truncated, 10_000)
            junk = Path(folder) / "junk.gz"
            junk.write_bytes(b"not a gzip file at all")
            with self.assertRaisesRegex(IdxFormatError, "truncated or corrupt"):
                read_gzip_payload(junk, 10_000)


class ChecksumAndDownloadTests(unittest.TestCase):
    def setUp(self):
        self.payloads = {
            "train-images-idx3-ubyte.gz": gz(image_bytes()),
            "train-labels-idx1-ubyte.gz": gz(label_bytes()),
            "t10k-images-idx3-ubyte.gz": gz(image_bytes(count=10)),
            "t10k-labels-idx1-ubyte.gz": gz(label_bytes(count=10)),
        }
        self.acq = acquisition_for(self.payloads)

    def test_sha256_file_matches_hashlib(self):
        with support.scratch_dir() as folder:
            path = Path(folder) / "x.bin"
            path.write_bytes(b"abc" * 100000)
            self.assertEqual(sha256_file(path), hashlib.sha256(b"abc" * 100000).hexdigest())
            self.assertEqual(sha256_file(path, chunk_size=7), sha256_file(path))

    def test_verified_download_is_renamed_only_after_the_checksum_matches(self):
        with support.scratch_dir() as folder:
            opener = FakeOpener(self.payloads)
            record = ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=opener)
            self.assertEqual(record.status, "downloaded")
            self.assertEqual(record.observed_sha256, record.expected_sha256)
            final = Path(folder) / "train-images-idx3-ubyte.gz"
            self.assertEqual(final.read_bytes(), self.payloads["train-images-idx3-ubyte.gz"])
            self.assertFalse((Path(folder) / "train-images-idx3-ubyte.gz.part").exists())
            self.assertEqual(opener.requests[0][1], 30, "the configured network timeout must be passed to the opener")

    def test_existing_verified_file_is_not_downloaded_again(self):
        with support.scratch_dir() as folder:
            ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=FakeOpener(self.payloads))
            def forbidden(url, timeout):
                raise AssertionError("a verified file must not be downloaded again")
            record = ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=forbidden)
            self.assertEqual(record.status, "already_verified")

    def test_checksum_mismatch_stops_and_discards_the_download(self):
        with support.scratch_dir() as folder:
            tampered = dict(self.payloads)
            original = self.payloads["train-images-idx3-ubyte.gz"]
            tampered["train-images-idx3-ubyte.gz"] = bytes([original[0] ^ 0xFF]) + original[1:]
            self.assertNotEqual(tampered["train-images-idx3-ubyte.gz"], original)
            with self.assertRaisesRegex(ChecksumMismatchError, "does not match"):
                ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=FakeOpener(tampered))
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [], "neither the final nor the temporary file may remain")

    def test_existing_file_with_a_wrong_checksum_is_reported_and_left_in_place(self):
        with support.scratch_dir() as folder:
            existing = Path(folder) / "train-images-idx3-ubyte.gz"
            existing.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ChecksumMismatchError, "left in place"):
                ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=FakeOpener(self.payloads))
            self.assertEqual(existing.read_bytes(), b"corrupted")

    def test_oversized_response_is_rejected_and_cleaned_up(self):
        with support.scratch_dir() as folder:
            small = acquisition_for(self.payloads, max_bytes=10)
            with self.assertRaisesRegex(DownloadError, "byte download limit"):
                ensure_file(small.spec("train_images"), small, folder, opener=FakeOpener(self.payloads))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_network_errors_become_download_errors_and_are_cleaned_up(self):
        errors = [TimeoutError("timed out"), urllib.error.URLError("unreachable"), ConnectionResetError("reset")]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                with support.scratch_dir() as folder:
                    opener = FakeOpener(self.payloads, error=error)
                    with self.assertRaisesRegex(DownloadError, "download failed"):
                        ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=opener)
                    self.assertEqual(list(Path(folder).iterdir()), [])

    def test_total_time_limit_is_enforced(self):
        with support.scratch_dir() as folder:
            ticks = itertools.chain([0], itertools.repeat(10_000))
            with self.assertRaisesRegex(DownloadError, "download limit"):
                ensure_file(self.acq.spec("train_images"), self.acq, folder, opener=FakeOpener(self.payloads), clock=lambda: next(ticks))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_only_https_is_accepted(self):
        insecure = acquisition_for(self.payloads, base="http://example.org/mnist/")
        with support.scratch_dir() as folder:
            with self.assertRaisesRegex(DownloadError, "non-https"):
                ensure_file(insecure.spec("train_images"), insecure, folder, opener=FakeOpener(self.payloads))
            with self.assertRaisesRegex(DownloadError, "non-https"):
                ensure_file(self.acq.spec("train_images"), self.acq, folder,
                            opener=FakeOpener(self.payloads, address="http://elsewhere.example/file.gz"))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_training_download_requests_only_the_two_training_files(self):
        with support.scratch_dir() as folder:
            opener = FakeOpener(self.payloads)
            records = ensure_training_files(self.acq, folder, opener=opener)
            self.assertEqual(sorted(records), sorted(TRAIN_ROLES))
            urls = [url for url, _ in opener.requests]
            self.assertEqual(len(urls), 2)
            self.assertFalse(any("t10k" in url for url in urls))
            self.assertTrue(all(url.startswith("https://") for url in urls))

    def test_offline_verification(self):
        with support.scratch_dir() as folder:
            with self.assertRaises(FileNotFoundError):
                verify_training_files(self.acq, folder)
            ensure_training_files(self.acq, folder, opener=FakeOpener(self.payloads))
            records = verify_training_files(self.acq, folder)
            self.assertTrue(all(r.status == "verified_existing" for r in records.values()))
            (Path(folder) / mnist.SUBDIRECTORY / "train-labels-idx1-ubyte.gz").write_bytes(b"x")
            with self.assertRaises(ChecksumMismatchError):
                verify_training_files(self.acq, folder)

    def test_load_training_data_from_verified_files(self):
        with support.scratch_dir() as folder:
            ensure_training_files(self.acq, folder, opener=FakeOpener(self.payloads))
            data = load_training_data(self.acq, IDX, folder)
            self.assertEqual(data.images.shape, (20, 12))
            self.assertEqual(data.class_counts, (2,) * 10)


class TestSplitLockTests(unittest.TestCase):
    def test_the_test_split_loader_always_refuses(self):
        for args, kwargs in [((), {}), (("anywhere",), {}), ((), {"unlock": True}), ((), {"authorized": True, "root": "x"})]:
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(TestSplitLockedError):
                    load_test_split(*args, **kwargs)

    def test_test_files_cannot_be_fetched(self):
        payloads = {"t10k-images-idx3-ubyte.gz": gz(image_bytes(count=10)), "t10k-labels-idx1-ubyte.gz": gz(label_bytes(count=10)),
                    "train-images-idx3-ubyte.gz": gz(image_bytes()), "train-labels-idx1-ubyte.gz": gz(label_bytes())}
        acq = acquisition_for(payloads)
        calls = []
        def opener(url, timeout):
            calls.append(url)
            raise AssertionError("no request may be made for a test file")
        with support.scratch_dir() as folder:
            for role in ("test_images", "test_labels"):
                with self.assertRaises(TestSplitLockedError):
                    ensure_file(acq.spec(role), acq, folder, opener=opener)
            self.assertEqual(calls, [])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_only_training_roles_are_downloadable(self):
        self.assertEqual(TRAIN_ROLES, ("train_images", "train_labels"))

    def test_package_source_never_names_the_test_files(self):
        for path in sorted(support.SOURCE_DIR.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("t10k", text, f"{path.name} must not name the test files")


if __name__ == "__main__":
    unittest.main()
