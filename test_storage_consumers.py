import os
import tempfile
import unittest
from pathlib import Path

from weinstein_storage import compress_verified
from weinstein_attribution_engine import (
    latest_dir,
    latest_file,
    read_csv,
)


class AttributionStorageTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def create_csv(self):
        source = self.root / "sim_F_effective_events.csv"
        source.write_text("Ticker,Signal\nTEST,BUY\n")
        return source

    def test_latest_run_ignores_modified_time(self):
        older = self.root / "20261120_214501"
        newer = self.root / "20261126_214501"

        older.mkdir()
        newer.mkdir()

        os.utime(newer, (1000, 1000))
        os.utime(older, (2000, 2000))

        self.assertEqual(latest_dir(self.root), newer)

    def test_compressed_event_discovery(self):
        source = self.create_csv()
        archive = compress_verified(source)
        source.unlink()

        found = latest_file(self.root, source.name)

        self.assertEqual(found, archive)
        self.assertEqual(
            read_csv(found).iloc[0]["Ticker"], "TEST"
        )

    def test_plain_file_preferred(self):
        source = self.create_csv()
        compress_verified(source)

        self.assertEqual(
            latest_file(self.root, source.name),
            source,
        )

    def test_missing_optional_report(self):
        self.assertTrue(read_csv(None).empty)

    def test_compressed_dataframe_equivalence(self):
        source = self.create_csv()
        expected = read_csv(source)

        compress_verified(source)
        source.unlink()

        self.assertTrue(
            expected.equals(read_csv(source))
        )


if __name__ == "__main__":
    unittest.main()
