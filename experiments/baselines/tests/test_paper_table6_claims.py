from __future__ import annotations

import json
import hashlib
import unittest
from pathlib import Path


SUBMISSION_ROOT = Path(__file__).resolve().parents[3]
BASELINE_ROOT = SUBMISSION_ROOT / "experiments" / "baselines"


class PaperTable6ClaimsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paper = (SUBMISSION_ROOT / "paper.tex").read_text(encoding="utf-8")
        summary = json.loads(
            (
                BASELINE_ROOT
                / "reports"
                / "table6_final"
                / "table6_baselines.json"
            ).read_text(encoding="utf-8")
        )
        cls.rows = {row["label"]: row for row in summary["rows"]}
        cls.generated_table = (
            BASELINE_ROOT
            / "reports"
            / "table6_final"
            / "paper_baseline_table.tex"
        ).read_text(encoding="utf-8")
        cls.manifests = {
            target: json.loads(
                (
                    BASELINE_ROOT
                    / "artifacts"
                    / "global_donor_id"
                    / artifact_target
                    / "script_aware_target_reset"
                    / "manifest.json"
                ).read_text(encoding="utf-8")
            )
            for target, artifact_target in (
                ("nemotron", "nemotron"),
                ("gpt_oss", "gpt_oss"),
            )
        }

    def test_final_ours_counts_and_deltas(self) -> None:
        expected = {
            "nemotron_script_aware": {
                "tokens_uk": 41_303_450,
                "tokens_en": 47_646_064,
                "tokens_eu_micro": 365_264_894,
                "delta_percent_uk": -33.47504167,
                "delta_percent_en": 0.03343471,
                "delta_percent_eu_micro": 0.01266365,
                "delta_percent_neighbors_micro": 6.65331738,
            },
            "gpt_script_aware": {
                "tokens_uk": 37_686_906,
                "tokens_en": 45_445_165,
                "tokens_eu_micro": 335_247_179,
                "delta_percent_uk": -36.60423036,
                "delta_percent_en": 0.04675950,
                "delta_percent_eu_micro": 0.01745047,
                "delta_percent_neighbors_micro": 10.05915067,
            },
        }
        for label, values in expected.items():
            row = self.rows[label]
            for key, expected_value in values.items():
                if isinstance(expected_value, int):
                    self.assertEqual(row[key], expected_value)
                else:
                    self.assertAlmostEqual(
                        row[key],
                        expected_value,
                        places=6,
                    )

    def test_exact_appendix_counts_are_current(self) -> None:
        for value in (
            "41,303,450",
            "47,646,064",
            "365,264,894",
            "37,686,906",
            "45,445,165",
            "335,247,179",
        ):
            self.assertIn(value, self.paper)
        for stale in (
            "37,679,507",
            "45,445,425",
            "335,248,951",
            "46,456,626",
            "47,650,584",
            "365,285,307",
        ):
            self.assertNotIn(stale, self.paper)

    def test_generated_baseline_table_matches_headlines(self) -> None:
        for row in (
            "Ours: script-aware & fixed & 78.5\\% & -33.48\\% & "
            "+0.03\\% & +0.01\\% & +6.65\\%",
            "Ours: script-aware & fixed & 77.3\\% & -36.60\\% & "
            "+0.05\\% & +0.02\\% & +10.06\\%",
            "Global last-ID after reset & fixed & 78.5\\% & -33.41\\% & "
            "+0.97\\% & +2.08\\% & +6.74\\%",
            "Global last-ID after reset & fixed & 77.3\\% & -36.56\\% & "
            "+0.78\\% & +2.20\\% & +10.10\\%",
        ):
            self.assertIn(row, self.generated_table)

    def test_primary_script_counts_are_mutually_exclusive(self) -> None:
        expected = {
            "nemotron": {
                "budget": 28_134,
                "Japanese": 962,
                "Cyrillic": 7_686,
            },
            "gpt_oss": {
                "budget": 45_398,
                "Japanese": 559,
                "Cyrillic": 14_214,
            },
        }
        for target, values in expected.items():
            manifest = self.manifests[target]
            counts = manifest["selected_script_counts"]
            self.assertEqual(sum(counts.values()), values["budget"])
            self.assertEqual(manifest["slot_budget"], values["budget"])
            self.assertEqual(counts["Japanese"], values["Japanese"])
            self.assertEqual(counts["Cyrillic"], values["Cyrillic"])
            self.assertNotIn("Latin", counts)

    def test_changed_selector_results_pin_current_tokenizers(self) -> None:
        for label in (
            "nemotron_script_aware",
            "gpt_script_aware",
            "nemotron_alabi_frequency",
            "gpt_alabi_frequency",
        ):
            report = json.loads(
                (
                    BASELINE_ROOT
                    / "reports"
                    / "table6_final"
                    / "results"
                    / f"{label}.json"
                ).read_text(encoding="utf-8")
            )
            pin = report["artifact_pins"]["tokenizer_json"]
            digest = hashlib.sha256()
            with Path(pin["path"]).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            self.assertEqual(digest.hexdigest(), pin["sha256"])


if __name__ == "__main__":
    unittest.main()
