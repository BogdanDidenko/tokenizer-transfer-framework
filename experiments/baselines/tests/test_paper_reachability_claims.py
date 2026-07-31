from __future__ import annotations

import json
import unittest
from pathlib import Path


SUBMISSION_ROOT = Path(__file__).resolve().parents[3]
BASELINE_ROOT = SUBMISSION_ROOT / "experiments" / "baselines"


class PaperReachabilityClaimsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paper = (SUBMISSION_ROOT / "paper.tex").read_text(encoding="utf-8")
        main = json.loads(
            (
                BASELINE_ROOT
                / "reports"
                / "reachability_audit_v1"
                / "report.json"
            ).read_text(encoding="utf-8")
        )
        cls.main = {row["label"]: row for row in main["reports"]}

    def test_final_claims_match_audit(self) -> None:
        nemotron = self.main["nemotron_script_aware"]["scopes"]
        gpt = self.main["gpt_script_aware"]["scopes"]
        self.assertEqual(
            nemotron["strict_backend_inserted_nodes"]["broken"], 0
        )
        self.assertEqual(
            nemotron["strict_backend_inserted_nodes"]["checked"], 28_134
        )
        self.assertEqual(
            gpt["strict_backend_inserted_nodes"]["broken"], 0
        )
        self.assertEqual(
            gpt["strict_backend_inserted_nodes"]["checked"], 45_398
        )
        self.assertEqual(
            nemotron[
                "operational_ignore_merges_false_donor_surfaces"
            ]["checked"],
            27_975,
        )
        self.assertEqual(
            gpt[
                "operational_ignore_merges_false_donor_surfaces"
            ]["checked"],
            45_232,
        )
        self.assertEqual(
            nemotron[
                "strict_backend_retained_same_id_model_vocab"
            ]["newly_broken"],
            0,
        )
        self.assertEqual(
            gpt[
                "strict_backend_retained_same_id_model_vocab"
            ]["newly_broken"],
            0,
        )
        self.assertEqual(
            nemotron[
                "strict_backend_full_model_vocab_excluding_added"
            ]["broken"],
            0,
        )
        self.assertEqual(
            nemotron[
                "strict_backend_full_model_vocab_excluding_added"
            ]["checked"],
            130_072,
        )
        self.assertEqual(
            gpt[
                "strict_backend_full_model_vocab_excluding_added"
            ]["broken"],
            0,
        )
        self.assertEqual(
            gpt[
                "strict_backend_full_model_vocab_excluding_added"
            ]["checked"],
            199_998,
        )
        self.assertIn("0/28,134 and 0/45,398 broken inserted nodes", self.paper)
        self.assertIn("27,975/45,232 donor surfaces", self.paper)
        self.assertIn(
            "0/101,938 and 0/154,600 newly broken",
            self.paper,
        )
        self.assertIn(
            "0/130,072 and 0/199,998 broken",
            self.paper,
        )

    def test_paper_contains_only_one_experimental_version(self) -> None:
        forbidden = (
            "submitted artifact",
            "legacy",
            "post-review",
            "reimplementation",
            "historical tokenizer",
            "recovered evaluation",
            "corrected_v2",
            "dorofeeva",
            "karpotron",
        )
        lower = self.paper.lower()
        for stale in forbidden:
            self.assertNotIn(stale, lower)

    def test_main_text_uses_neutral_neighboring_cyrillic_label(self) -> None:
        for explicit_name in ("Russian", "Bulgarian", "Belarusian"):
            self.assertNotIn(explicit_name, self.paper)
        self.assertIn(
            "three-language Cyrillic micro-aggregate",
            self.paper,
        )

    def test_unevaluated_scripts_are_not_preservation_claims(self) -> None:
        for stale_policy_claim in (
            "Nemotron build protects Latin and Greek",
            "GPT-OSS build additionally protects Georgian",
            "Neither build protects Armenian or Japanese",
            "European and neighboring-script preservation",
        ):
            self.assertNotIn(stale_policy_claim, self.paper)
        self.assertIn(
            "quantitative collateral-preservation claims are limited to "
            "English and the four Latin-script corpora",
            self.paper,
        )
        self.assertIn(
            "not evaluated preservation targets",
            self.paper,
        )
        self.assertIn(
            "a construction breakdown, not an evaluation of language preservation",
            self.paper,
        )

    def test_hf_lookup_config_is_defined_once_not_used_as_prose(self) -> None:
        self.assertEqual(
            self.paper.count(r"\texttt{ignore\_merges}"),
            1,
        )
        self.assertNotIn(r"ignore\_merges=true", self.paper)
        self.assertNotIn(r"ignore\_merges=false", self.paper)
        self.assertIn("exact whole-piece vocabulary lookup", self.paper)
        self.assertIn(
            "if an entire pre-tokenized piece is already a vocabulary entry, "
            "the model returns its ID before applying BPE merges",
            self.paper,
        )
        abstract = self.paper.split(r"\begin{abstract}", 1)[1].split(
            r"\end{abstract}", 1
        )[0]
        self.assertNotIn("lookup", abstract.lower())
        self.assertNotIn("ignore", abstract.lower())
        self.assertIn(
            "Structural audits find all 28,134/45,398 inserted BPE nodes",
            abstract,
        )
        self.assertIn(
            "construction-time compatibility property",
            abstract,
        )
        self.assertIn(
            "Constraint-matched global and frequency-based removal",
            abstract,
        )
        self.assertIn(
            r"\subsection{Auxiliary Runtime Analysis: "
            r"Exact Whole-Piece Lookup}",
            self.paper,
        )

    def test_final_budget_breakdown_matches_surgery_manifests(self) -> None:
        targets = {
            "nemotron": {
                "donor": 27_975,
                "base": 152,
                "prerequisite": 7,
                "total": 28_134,
            },
            "gpt_oss": {
                "donor": 45_232,
                "base": 153,
                "prerequisite": 13,
                "total": 45_398,
            },
        }
        for target, expected in targets.items():
            surgery_info = json.loads(
                (
                    BASELINE_ROOT
                    / "artifacts"
                    / "global_donor_id"
                    / target
                    / "script_aware_target_reset"
                    / "tokenizer"
                    / "tokenizer_surgery_info.json"
                ).read_text(encoding="utf-8")
            )
            inserted = surgery_info["inserted_bpe_tokens"]
            actual = {
                "donor": surgery_info["donor_tokens_inserted"],
                "base": surgery_info["base_rebuild"]["tokens_inserted"],
                "prerequisite": sum(
                    row.get("intermediate") is True for row in inserted
                ),
                "total": surgery_info["bpe_tokens_inserted_total"],
            }
            self.assertEqual(actual, expected)
            self.assertEqual(
                actual["donor"]
                + actual["base"]
                + actual["prerequisite"],
                actual["total"],
            )

        self.assertIn(
            "Inserted target-script base nodes & 152 & 153",
            self.paper,
        )
        self.assertIn(
            "Inserted intermediate prerequisite nodes & 7 & 13",
            self.paper,
        )

    def test_constraint_matched_selector_baselines_are_strict_valid(self) -> None:
        for label in (
            "nemotron_reset_global",
            "nemotron_alabi_frequency",
            "gpt_reset_global",
            "gpt_alabi_frequency",
        ):
            scopes = self.main[label]["scopes"]
            self.assertEqual(
                scopes[
                    "strict_backend_full_model_vocab_excluding_added"
                ]["broken"],
                0,
            )
            self.assertEqual(
                scopes[
                    "strict_backend_retained_same_id_model_vocab"
                ]["newly_broken"],
                0,
            )
        self.assertNotIn("15/7", self.paper)

    def test_withdrawn_mixed_protocol_headlines_do_not_return(self) -> None:
        for stale in (
            "18,244",
            "35,173",
            "13,563",
            "13,567",
            "2/130,072",
            "6/199,998",
        ):
            self.assertNotIn(stale, self.paper)
        for stale_percent in (r"(?<![\d.])65\\%", r"(?<![\d.])85\\%"):
            self.assertNotRegex(self.paper, stale_percent)

    def test_shortcut_rescue_claim_is_exact_and_not_a_fertility_comparison(self) -> None:
        rescue = json.loads(
            (
                BASELINE_ROOT
                / "reports"
                / "direct_merge_transfer"
                / "ignore_merges_rescue.json"
            ).read_text(encoding="utf-8")
        )
        reports = {row["target"]: row for row in rescue["reports"]}
        expected = {
            "nemotron": {
                "inserted": 28_134,
                "strict_broken": 4_513,
                "checked": 28_126,
                "false_broken": 4_512,
                "true_broken": 0,
                "rescued": 4_512,
            },
            "gpt_oss": {
                "inserted": 45_398,
                "strict_broken": 104,
                "checked": 45_387,
                "false_broken": 104,
                "true_broken": 0,
                "rescued": 104,
            },
        }
        for target, values in expected.items():
            report = reports[target]
            operational = report["all_inserted_operational"]
            self.assertEqual(report["inserted_nodes"], values["inserted"])
            self.assertEqual(
                report["strict_broken_inserted"],
                values["strict_broken"],
            )
            self.assertEqual(
                operational["checked_valid_utf8_surfaces"],
                values["checked"],
            )
            self.assertEqual(
                operational["ignore_merges_false_broken"],
                values["false_broken"],
            )
            self.assertEqual(
                operational["ignore_merges_true_broken"],
                values["true_broken"],
            )
            self.assertEqual(
                operational["rescued_by_true"],
                values["rescued"],
            )

        for claim in (
            "4,513/28,134",
            "104/45,398",
            "4,512/28,126",
            "104/45,387",
            "0/28,126",
            "0/45,387",
        ):
            self.assertIn(claim, self.paper)

        # The direct-transfer donor inventory and order differ, so its
        # fertility gap must not be presented as a causal method result.
        for direct_fertility_value in (
            "44,538,773",
            "54,793,062",
            "38,808,511",
            "38,816,288",
            "7.83\\%",
            "2.98\\%",
        ):
            self.assertNotIn(direct_fertility_value, self.paper)

        self.assertIn(
            "Reachability failures/tested items",
            self.paper,
        )
        self.assertIn(
            "not a matched-inventory compression baseline",
            self.paper,
        )
        self.assertIn(
            "inserted-node totals exceed the donor-surface totals by 159/166",
            self.paper,
        )
        self.assertNotIn("paper-facing artifacts", self.paper)


if __name__ == "__main__":
    unittest.main()
