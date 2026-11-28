import gzip
import tempfile
import unittest
from pathlib import Path

from weinstein_retention import (
    EVENT_FILES,
    REQUIRED_FILES,
    historical_runs,
    optimize,
)

from build_stock_profile_research_archive import compress_copy


class RetentionTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = []

        for day in range(20, 25):
            run = self.root / f"202611{day}_214501"
            run.mkdir()
            self.runs.append(run)

            for name in REQUIRED_FILES:
                (run / name).write_text(
                    "Ticker,Signal\n" + "TEST,BUY\n" * 1000
                )

    def test_selects_three_historical_runs(self):
        self.assertEqual(
            historical_runs(self.root),
            list(reversed(self.runs[:3])),
        )

    def test_dry_run_preserves_originals(self):
        optimize(self.root)

        for run in self.runs:
            for name in EVENT_FILES:
                self.assertTrue((run / name).exists())
                self.assertFalse((run / (name + ".gz")).exists())

    def test_apply_preserves_latest_two_runs(self):
        saved = optimize(self.root, apply=True)
        self.assertGreater(saved, 0)

        for run in self.runs[-2:]:
            for name in EVENT_FILES:
                self.assertTrue((run / name).exists())

    def test_historical_compression_is_lossless(self):
        expected = (
            self.runs[0] / EVENT_FILES[0]
        ).read_bytes()

        optimize(self.root, apply=True)

        for run in self.runs[:3]:
            for name in EVENT_FILES:
                self.assertFalse((run / name).exists())

                with gzip.open(
                    run / (name + ".gz"), "rb"
                ) as stream:
                    self.assertEqual(stream.read(), expected)

    def test_incomplete_run_is_preserved(self):
        run = self.runs[0]
        (run / REQUIRED_FILES[-1]).unlink()

        optimize(self.root, apply=True)

        for name in EVENT_FILES:
            self.assertTrue((run / name).exists())

    def test_repeated_execution_is_safe(self):
        optimize(self.root, apply=True)

        self.assertEqual(
            optimize(self.root, apply=True), 0
        )

    def test_research_archive_accepts_gzip_source(self):
        source = self.root / "source.csv.gz"
        destination = self.root / "archive.csv.gz"
        expected = b"Ticker,Signal\nTEST,BUY\n"

        with gzip.open(source, "wb") as stream:
            stream.write(expected)

        compress_copy(source, destination)

        with gzip.open(destination, "rb") as stream:
            self.assertEqual(stream.read(), expected)

        self.assertTrue(source.exists())


if __name__ == "__main__":
    unittest.main()
