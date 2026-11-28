import os
import tempfile
import unittest
from pathlib import Path

from weinstein_storage import compress_verified
from weinstein_prod_account_router import (
    read_latest_parity,
    latest_parity_dir,
)
from weinstein_prod_sim_timing_research import (
    read_csv_safe,
    infer_sim_first_dates_from_events,
)


class CompressedParityTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def create_csv(self, name, ticker, compress=False):
        path = self.root / name
        path.write_text(
            "Ticker,Signal,Price,Reason,date\n"
            f"{ticker},BUY,100,test,2026-11-26\n"
        )

        if compress:
            archive = compress_verified(path)
            path.unlink()
            return archive

        return path

    def test_router_reads_compressed_d(self):
        self.create_csv(
            "sim_D_replay_events.csv", "D", True
        )
        self.create_csv(
            "sim_F_base_events.csv", "F"
        )

        sim_d, _, _, _ = read_latest_parity(
            str(self.root)
        )

        self.assertEqual(set(sim_d["Ticker"]), {"D"})

    def test_router_prefers_compressed_effective_f(self):
        self.create_csv("sim_D_replay_events.csv", "D")
        self.create_csv("sim_F_base_events.csv", "RAW")
        self.create_csv(
            "sim_F_effective_events.csv", "EFFECTIVE", True
        )

        _, sim_f, _, info = read_latest_parity(
            str(self.root)
        )

        self.assertEqual(
            set(sim_f["Ticker"]), {"EFFECTIVE"}
        )
        self.assertTrue(info["sim_f_path"].endswith(".gz"))

    def test_router_falls_back_to_compressed_raw_f(self):
        self.create_csv("sim_D_replay_events.csv", "D")
        self.create_csv(
            "sim_F_base_events.csv", "RAW", True
        )

        _, sim_f, _, _ = read_latest_parity(
            str(self.root)
        )

        self.assertEqual(set(sim_f["Ticker"]), {"RAW"})

    def test_latest_run_ignores_modified_time(self):
        old = self.root / "20261120_214501"
        new = self.root / "20261126_214501"

        old.mkdir()
        new.mkdir()

        for folder in (old, new):
            source = folder / "sim_D_replay_events.csv"
            source.write_text("Ticker,Signal\nTEST,BUY\n")
            compress_verified(source)
            source.unlink()

        os.utime(old, (2000, 2000))
        os.utime(new, (1000, 1000))

        self.assertEqual(
            latest_parity_dir(str(self.root)),
            str(new),
        )

    def test_timing_reads_compressed_csv(self):
        path = self.create_csv(
            "sim_F_base_events.csv", "RAW", True
        )

        result = read_csv_safe(
            Path(str(path)[:-3])
        )

        self.assertEqual(set(result["Ticker"]), {"RAW"})

    def test_timing_preserves_raw_f_preference(self):
        self.create_csv(
            "sim_D_replay_events.csv", "D", True
        )
        self.create_csv(
            "sim_F_base_events.csv", "RAW", True
        )
        self.create_csv(
            "sim_F_effective_events.csv", "EFFECTIVE"
        )

        result = infer_sim_first_dates_from_events(
            str(self.root)
        )

        self.assertFalse(result.empty)
        self.assertIn("RAW", set(result["Ticker"]))
        self.assertNotIn("EFFECTIVE", set(result["Ticker"]))


if __name__ == "__main__":
    unittest.main()
