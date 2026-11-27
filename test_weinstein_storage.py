import gzip
import tempfile
import unittest
from pathlib import Path

from weinstein_storage import (
    resolve_csv,
    csv_exists,
    read_csv_any,
    compress_verified,
    sha256_file,
)


class StorageTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.csv = self.root / "events.csv"
        self.csv.write_text(
            "Ticker,Signal,Price\n"
            "TEST,BUY,100\n"
        )

    def test_plain_csv(self):
        self.assertEqual(resolve_csv(self.csv), self.csv)
        self.assertTrue(csv_exists(self.csv))

    def test_verified_compression(self):
        archive = compress_verified(self.csv)

        self.assertTrue(archive.exists())
        self.assertTrue(self.csv.exists())

        self.assertEqual(
            sha256_file(self.csv),
            sha256_file(archive, compressed=True),
        )

    def test_compressed_fallback(self):
        archive = compress_verified(self.csv)
        self.csv.unlink()

        self.assertEqual(resolve_csv(self.csv), archive)
        self.assertTrue(csv_exists(self.csv))

        result = read_csv_any(self.csv)
        self.assertEqual(result.iloc[0]["Ticker"], "TEST")
        self.assertEqual(result.iloc[0]["Price"], 100)

    def test_missing_file(self):
        missing = self.root / "missing.csv"

        self.assertFalse(csv_exists(missing))

        with self.assertRaises(FileNotFoundError):
            resolve_csv(missing)

    def test_idempotent_compression(self):
        first = compress_verified(self.csv)
        second = compress_verified(self.csv)

        self.assertEqual(first, second)

    def test_conflicting_archive_preserves_source(self):
        archive = Path(f"{self.csv}.gz")

        with gzip.open(archive, "wb") as stream:
            stream.write(b"Different content")

        with self.assertRaises(ValueError):
            compress_verified(self.csv)

        self.assertTrue(self.csv.exists())

        with gzip.open(archive, "rb") as stream:
            self.assertEqual(
                stream.read(), b"Different content"
            )

    def test_dataframe_equivalence(self):
        plain = read_csv_any(self.csv)
        archive = compress_verified(self.csv)
        compressed = read_csv_any(archive)

        self.assertTrue(plain.equals(compressed))


if __name__ == "__main__":
    unittest.main()
