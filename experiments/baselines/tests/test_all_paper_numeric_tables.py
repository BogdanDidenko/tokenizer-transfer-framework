from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from tokenizers import Tokenizer


SUBMISSION_ROOT = Path(__file__).resolve().parents[3]
BASELINE_ROOT = SUBMISSION_ROOT / "experiments" / "baselines"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_body(paper: str, label: str) -> str:
    marker = rf"\label{{{label}}}"
    end = paper.index(marker)
    start = paper.rfind(r"\begin{table", 0, end)
    return paper[start:end]


class AllPaperNumericTablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paper = (SUBMISSION_ROOT / "paper.tex").read_text(encoding="utf-8")
        cls.eval_manifest = read_json(
            BASELINE_ROOT / "data/table6_recovered_v1/manifest.json"
        )
        cls.eval_sources = {
            row["label"]: row for row in cls.eval_manifest["sources"]
        }
        cls.config = read_json(
            BASELINE_ROOT / "configs/table6_tokenizers_final.json"
        )
        cls.input_lock = read_json(BASELINE_ROOT / "artifacts/inputs_lock.json")
        cls.summary = read_json(
            BASELINE_ROOT / "reports/table6_final/table6_baselines.json"
        )
        cls.summary_rows = {
            row["label"]: row for row in cls.summary["rows"]
        }
        cls.results = {
            candidate["label"]: read_json(
                BASELINE_ROOT
                / "reports/table6_final/results"
                / f"{candidate['label']}.json"
            )
            for candidate in cls.config["tokenizers"]
        }
        cls.id_rows = {
            row["label"]: row
            for row in read_json(
                BASELINE_ROOT / "reports/id_preservation_audit_v1/report.json"
            )["rows"]
        }
        cls.reachability_rows = {
            row["label"]: row
            for row in read_json(
                BASELINE_ROOT / "reports/reachability_audit_v1/report.json"
            )["reports"]
        }
        cls.direct_transfer_rows = {
            row["target"]: row
            for row in read_json(
                BASELINE_ROOT
                / "reports/direct_merge_transfer/ignore_merges_rescue.json"
            )["reports"]
        }
        cls.manifests = {
            target: read_json(
                BASELINE_ROOT
                / "artifacts/global_donor_id"
                / target
                / "script_aware_target_reset/manifest.json"
            )
            for target in ("nemotron", "gpt_oss")
        }
        cls.surgery = {
            target: read_json(
                BASELINE_ROOT
                / "artifacts/global_donor_id"
                / target
                / "script_aware_target_reset/tokenizer/tokenizer_surgery_info.json"
            )
            for target in ("nemotron", "gpt_oss")
        }

    def test_every_fertility_result_is_pinned_and_arithmetically_exact(self) -> None:
        expected_versions = self.config["runtime"]
        for label, report in self.results.items():
            self.assertTrue(report["complete"], label)
            self.assertEqual(report["software"]["transformers"], expected_versions["transformers"])
            self.assertEqual(report["software"]["tokenizers"], expected_versions["tokenizers"])
            manifest_pin = report["artifact_pins"]["evaluation_manifest"]
            config_pin = report["artifact_pins"]["tokenizer_config"]
            self.assertEqual(sha256(Path(manifest_pin["path"])), manifest_pin["sha256"])
            self.assertEqual(sha256(Path(config_pin["path"])), config_pin["sha256"])
            tokenizer_pin = report["artifact_pins"]["tokenizer_json"]
            self.assertEqual(sha256(Path(tokenizer_pin["path"])), tokenizer_pin["sha256"])
            if report["artifact_pins"].get("adapter_spec"):
                adapter_pin = report["artifact_pins"]["adapter_spec"]
                self.assertEqual(sha256(Path(adapter_pin["path"])), adapter_pin["sha256"])
            for row in report["rows"]:
                source = self.eval_sources[row["language"]]["corpus"]
                self.assertEqual(row["sentences"], source["rows"], (label, row["language"]))
                self.assertEqual(row["words"], source["words"], (label, row["language"]))
                self.assertEqual(row["characters"], source["characters"], (label, row["language"]))
                self.assertEqual(row["utf8_bytes"], source["utf8_bytes"], (label, row["language"]))
                self.assertEqual(row["corpus_sha256"], source["sha256"], (label, row["language"]))
                self.assertEqual(
                    row["fertility_tokens_per_whitespace_word"],
                    row["tokens"] / row["words"],
                    (label, row["language"]),
                )
                self.assertEqual(
                    row["characters_per_token"],
                    row["characters"] / row["tokens"],
                    (label, row["language"]),
                )
                self.assertEqual(
                    row["utf8_bytes_per_token"],
                    row["utf8_bytes"] / row["tokens"],
                    (label, row["language"]),
                )

    def test_public_snapshot_has_no_machine_local_paths(self) -> None:
        roots = (
            BASELINE_ROOT / "configs",
            BASELINE_ROOT / "data",
            BASELINE_ROOT / "reports",
        )
        for root in roots:
            for path in root.rglob("*"):
                if path.is_file():
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotIn("/Users/", text, str(path))
                    self.assertNotIn("\\Users\\", text, str(path))

        for candidate in self.config["tokenizers"]:
            self.assertFalse(Path(candidate["source"]).is_absolute(), candidate)
        for target in self.input_lock["targets"].values():
            self.assertFalse(Path(target["resolved_base_dir"]).is_absolute())
        self.assertFalse(Path(self.input_lock["donor"]["resolved_file"]).is_absolute())

        release = read_json(BASELINE_ROOT / "release-manifest.json")
        self.assertEqual(release["release_tag"], "tokshop-colm2026-repro-v1")
        self.assertEqual(len(release["assets"]), 1)
        self.assertRegex(release["assets"][0]["sha256"], r"^[0-9a-f]{64}$")

    def test_compatibility_special_token_flag_adds_no_sequence_tokens(self) -> None:
        sequence_special_processors = {
            "TemplateProcessing",
            "BertProcessing",
            "RobertaProcessing",
        }

        def processor_types(value) -> set[str]:
            found: set[str] = set()
            if isinstance(value, dict):
                if isinstance(value.get("type"), str):
                    found.add(value["type"])
                for child in value.values():
                    found.update(processor_types(child))
            elif isinstance(value, list):
                for child in value:
                    found.update(processor_types(child))
            return found

        for label, report in self.results.items():
            self.assertTrue(report["compatibility_mode"]["add_special_tokens"])
            tokenizer_json = read_json(
                Path(report["artifact_pins"]["tokenizer_json"]["path"])
            )
            observed = processor_types(tokenizer_json.get("post_processor"))
            self.assertFalse(
                observed & sequence_special_processors,
                (label, observed),
            )

    def test_retraining_sources_are_disjoint_from_evaluation_sources(self) -> None:
        training = read_json(
            BASELINE_ROOT
            / "data/multilingual_uk50_eu50_100000000_chars.manifest.json"
        )
        training_repos = {
            row["repo_id"] for row in training["mixture"].values()
        }
        evaluation_repos = {
            row["repo"] for row in read_json(
                BASELINE_ROOT / "configs/table6_evaluation.json"
            )["sources"]
        }
        self.assertTrue(training_repos.isdisjoint(evaluation_repos))
        self.assertEqual(training["characters"], 100_000_000)
        self.assertEqual(training["language_characters"]["uk"], 50_000_000)
        self.assertEqual(
            sum(
                count
                for language, count in training["language_characters"].items()
                if language != "uk"
            ),
            50_000_000,
        )

    def test_table_1_is_derived_from_raw_results_and_physical_id_audit(self) -> None:
        body = table_body(self.paper, "tab:results")
        targets = {
            "nemotron": ("Nemotron", "nemotron_base", "nemotron_script_aware"),
            "gpt_oss": ("GPT-OSS", "gpt_base", "gpt_script_aware"),
        }
        for target, (display, base_label, ours_label) in targets.items():
            base = self.summary_rows[base_label]
            ours = self.summary_rows[ours_label]
            inserted = self.surgery[target]["donor_tokens_inserted"]
            ids_kept = 100 * self.id_rows[ours_label][
                "same_token_same_id_fraction_of_base_vocab"
            ]
            self.assertIn(
                f"{display} & {base['fertility_uk']:.2f} & "
                f"{base['fertility_en']:.2f} & {base['fertility_eu_micro']:.2f} "
                r"& --- & 100\%",
                body,
            )
            self.assertIn(
                f"{ours['fertility_uk']:.2f}".join(
                    (r"\textbf{Script-aware (ours)} & \textbf{", "}")
                )
                + f" & {ours['fertility_en']:.2f} & {ours['fertility_eu_micro']:.2f} "
                + f"& {inserted:,} & {ids_kept:.1f}\\%",
                body,
            )

    def test_table_2_rows_are_recomputed_from_counts_and_id_rows(self) -> None:
        generated = (
            BASELINE_ROOT / "reports/table6_final/paper_baseline_table.tex"
        ).read_text(encoding="utf-8")
        methods = {
            "nemotron": (
                ("nemotron_script_aware", "Ours: script-aware", "fixed"),
                ("nemotron_reset_global", "Global last-ID after reset", "fixed"),
                ("nemotron_alabi_frequency", "Alabi-style frequency", "fixed"),
                ("nemotron_adaptbpe_fixed", "AdaptBPE runtime", "fixed"),
                ("nemotron_purason_frequency", "Purason leaf-frequency", "fixed"),
                ("nemotron_retrained_multilingual", "Same-size BPE (UK50/EU50)", "fixed"),
                ("nemotron_adaptbpe", "AdaptBPE runtime", "+28,134"),
            ),
            "gpt_oss": (
                ("gpt_script_aware", "Ours: script-aware", "fixed"),
                ("gpt_reset_global", "Global last-ID after reset", "fixed"),
                ("gpt_alabi_frequency", "Alabi-style frequency", "fixed"),
                ("gpt_adaptbpe_fixed", "AdaptBPE runtime", "fixed"),
                ("gpt_purason_frequency", "Purason leaf-frequency", "fixed"),
                ("gpt_retrained_multilingual", "Same-size BPE (UK50/EU50)", "fixed"),
                ("gpt_adaptbpe", "AdaptBPE runtime", "+45,398"),
            ),
        }
        for target, target_methods in methods.items():
            for label, method, budget in target_methods:
                row = self.summary_rows[label]
                ids_kept = 100 * self.id_rows[label][
                    "same_token_same_id_fraction_of_base_vocab"
                ]
                expected = (
                    f"{method} & {budget} & {ids_kept:.1f}\\% & "
                    f"{row['delta_percent_uk']:+.2f}\\% & "
                    f"{row['delta_percent_en']:+.2f}\\% & "
                    f"{row['delta_percent_eu_micro']:+.2f}\\% & "
                    f"{row['delta_percent_neighbors_micro']:+.2f}\\%"
                )
                self.assertIn(expected, generated, (target, label))

    def test_table_4_and_table_5_equal_final_selection_manifests(self) -> None:
        removal = table_body(self.paper, "tab:ua_removal")
        scripts = table_body(self.paper, "tab:script_selected")
        script_names = sorted(
            set(self.manifests["nemotron"]["selected_script_counts"])
            | set(self.manifests["gpt_oss"]["selected_script_counts"])
        )
        selected = {}
        for target in ("nemotron", "gpt_oss"):
            counts = self.manifests[target]["selected_script_counts"]
            self.assertEqual(sum(counts.values()), self.manifests[target]["slot_budget"])
            selected[target] = self.manifests[target]["slot_budget"]
        self.assertIn(
            f"Cyrillic target reset & {self.manifests['nemotron']['selected_script_counts']['Cyrillic']:,} "
            f"& {self.manifests['gpt_oss']['selected_script_counts']['Cyrillic']:,}",
            removal,
        )
        self.assertIn(
            f"Other selected writing systems & "
            f"{selected['nemotron'] - self.manifests['nemotron']['selected_script_counts']['Cyrillic']:,} & "
            f"{selected['gpt_oss'] - self.manifests['gpt_oss']['selected_script_counts']['Cyrillic']:,}",
            removal,
        )
        for script in script_names:
            display = "Japanese (Hiragana/Katakana)" if script == "Japanese" else script
            nem = self.manifests["nemotron"]["selected_script_counts"].get(script, 0)
            gpt = self.manifests["gpt_oss"]["selected_script_counts"].get(script, 0)
            self.assertIn(f"{display} & {nem:,} & {gpt:,}", scripts, script)

    def test_table_3_is_derived_from_both_reachability_protocols(self) -> None:
        body = table_body(self.paper, "tab:reachability")
        guided = {
            target: self.reachability_rows[f"{target}_script_aware"]
            for target in ("nemotron", "gpt")
        }
        direct = {
            "nemotron": self.direct_transfer_rows["nemotron"],
            "gpt": self.direct_transfer_rows["gpt_oss"],
        }

        def guided_scope(target: str, name: str) -> dict:
            return guided[target]["scopes"][name]

        expected_rows = (
            (
                "Full model-vocabulary entries & merge graph",
                guided_scope("nemotron", "strict_backend_full_model_vocab_excluding_added"),
                guided_scope("gpt", "strict_backend_full_model_vocab_excluding_added"),
                "broken",
                "denominator",
            ),
            (
                "Inserted BPE nodes & merge graph",
                guided_scope("nemotron", "strict_backend_inserted_nodes"),
                guided_scope("gpt", "strict_backend_inserted_nodes"),
                "broken",
                "denominator",
            ),
            (
                "Transferred donor surfaces & full pipeline: ordinary merge path",
                guided_scope("nemotron", "operational_ignore_merges_false_donor_surfaces"),
                guided_scope("gpt", "operational_ignore_merges_false_donor_surfaces"),
                "broken",
                "denominator",
            ),
            (
                "Retained same-ID rows & newly broken in merge graph",
                guided_scope("nemotron", "strict_backend_retained_same_id_model_vocab"),
                guided_scope("gpt", "strict_backend_retained_same_id_model_vocab"),
                "newly_broken",
                "denominator",
            ),
        )
        for label, nem, gpt, broken_key, denominator_key in expected_rows:
            expected = (
                f"{label} & {nem[broken_key]:,} / {nem[denominator_key]:,} & "
                f"{gpt[broken_key]:,} / {gpt[denominator_key]:,}"
            )
            self.assertIn(expected, body)

        self.assertIn(
            "Inserted BPE nodes & merge graph & "
            f"{direct['nemotron']['strict_broken_inserted']:,} / "
            f"{direct['nemotron']['inserted_nodes']:,} & "
            f"{direct['gpt']['strict_broken_inserted']:,} / "
            f"{direct['gpt']['inserted_nodes']:,}",
            body,
        )
        for path_label, key in (
            ("ordinary merge path", "ignore_merges_false_broken"),
            ("whole-piece lookup", "ignore_merges_true_broken"),
        ):
            nem = direct["nemotron"]["all_inserted_operational"]
            gpt = direct["gpt"]["all_inserted_operational"]
            expected = (
                "Decodable isolated inserted surfaces & full pipeline: "
                f"{path_label} & {nem[key]:,} / "
                f"{nem['checked_valid_utf8_surfaces']:,} & {gpt[key]:,} / "
                f"{gpt['checked_valid_utf8_surfaces']:,}"
            )
            self.assertIn(expected, body)

    def test_table_6_exact_counts_and_rounding_come_from_raw_rows(self) -> None:
        body = table_body(self.paper, "tab:extended_metrics")
        columns = (
            ("nemotron_base", False),
            ("nemotron_script_aware", False),
            ("gpt_base", False),
            ("gpt_script_aware", False),
        )
        result_rows = {
            label: {row["language"]: row for row in self.results[label]["rows"]}
            for label, _ in columns
        }
        groups = (
            ("uk", ("uk",)),
            ("en", ("en",)),
            ("eu", ("es", "fr", "it", "de")),
            ("crh", ("crh",)),
            ("ru", ("ru",)),
            ("bg", ("bg",)),
            ("be", ("be",)),
        )
        for group, languages in groups:
            for label, _ in columns:
                tokens = sum(result_rows[label][lang]["tokens"] for lang in languages)
                words = sum(result_rows[label][lang]["words"] for lang in languages)
                self.assertIn(
                    rf"\shortstack{{{tokens:,}\\{tokens / words:.3f}}}",
                    body,
                    (group, label),
                )

    def test_table_7_uses_model_vocab_not_len_tokenizer(self) -> None:
        body = table_body(self.paper, "tab:ua_stats")
        targets = ("nemotron", "gpt_oss")
        expected = {}
        for target in targets:
            info = self.surgery[target]
            manifest = self.manifests[target]
            expected[target] = {
                "model_vocab": info["model_vocab_entries"],
                "selected": manifest["slot_budget"],
                "donor": info["donor_tokens_inserted"],
                "base": info["base_rebuild"]["tokens_inserted"],
                "prerequisite": sum(
                    row.get("intermediate") is True
                    for row in info["inserted_bpe_tokens"]
                ),
                "total": info["bpe_tokens_inserted_total"],
                "restored": manifest["budget_spec"]["dependency_safety"][
                    "restored_optional_rows"
                ],
            }
        row_labels = (
            ("Base model-vocabulary size", "model_vocab"),
            ("Selected replacement rows", "selected"),
            ("Inserted donor surfaces", "donor"),
            ("Inserted target-script base nodes", "base"),
            ("Inserted intermediate prerequisite nodes", "prerequisite"),
            ("Total inserted BPE nodes", "total"),
            ("Dependency candidates restored/replaced", "restored"),
            ("Final model-vocabulary size", "model_vocab"),
        )
        for row_label, key in row_labels:
            self.assertIn(
                f"{row_label} & {expected['nemotron'][key]:,} & "
                f"{expected['gpt_oss'][key]:,}",
                body,
            )
        self.assertEqual(self.surgery["gpt_oss"]["len_tokenizer"], 200_019)
        self.assertEqual(self.surgery["gpt_oss"]["model_vocab_entries"], 199_998)
        self.assertNotIn("Final vocab size", body)

    def test_same_size_retraining_uses_equal_total_active_id_budgets(self) -> None:
        for target in ("nemotron", "gpt_oss"):
            report = read_json(
                BASELINE_ROOT
                / "artifacts/retrained_multilingual"
                / target
                / "report.json"
            )
            self.assertEqual(
                report["budget_definition"],
                "total active tokenizer ID space (BPE model plus added-token rows)",
            )
            self.assertEqual(
                report["base_tokenizer_length"],
                report["final_tokenizer_length"],
                target,
            )

    def test_every_fixed_row_has_the_base_total_active_id_budget(self) -> None:
        fixed_labels = {
            "nemotron_script_aware",
            "nemotron_reset_global",
            "nemotron_alabi_frequency",
            "nemotron_adaptbpe_fixed",
            "nemotron_purason_frequency",
            "nemotron_retrained_multilingual",
            "gpt_script_aware",
            "gpt_reset_global",
            "gpt_alabi_frequency",
            "gpt_adaptbpe_fixed",
            "gpt_purason_frequency",
            "gpt_retrained_multilingual",
        }

        def tokenizer_json(candidate: dict) -> Path:
            source = Path(candidate["source"]).expanduser()
            if not source.is_absolute():
                source = BASELINE_ROOT / source
            return source / "tokenizer.json" if source.is_dir() else source

        def active_ids(candidate: dict) -> set[int]:
            data = read_json(tokenizer_json(candidate))
            ids = {int(value) for value in data["model"]["vocab"].values()}
            ids.update(int(row["id"]) for row in data.get("added_tokens", []))
            if candidate.get("runtime_adapter") == "adaptbpe":
                spec = Path(candidate["adapter_spec"])
                if not spec.is_absolute():
                    spec = BASELINE_ROOT / spec
                adapter = read_json(spec)
                replacement_ids = {
                    int(value) for value in adapter.get("replacement_token_ids", [])
                }
                self.assertTrue(replacement_ids <= ids, candidate["label"])
            return ids

        candidates = {row["label"]: row for row in self.config["tokenizers"]}
        base_id_sets = {
            "nemotron": active_ids(candidates["nemotron_base"]),
            "gpt_oss": active_ids(candidates["gpt_base"]),
        }
        for target, ids in base_id_sets.items():
            self.assertEqual(ids, set(range(len(ids))), target)
        for label in fixed_labels:
            candidate = candidates[label]
            ids = active_ids(candidate)
            self.assertEqual(ids, base_id_sets[candidate["target"]], label)

    def test_adaptbpe_expansion_adds_the_declared_active_ids_without_collision(self) -> None:
        candidates = {row["label"]: row for row in self.config["tokenizers"]}
        expected = {
            "nemotron_adaptbpe": 28_134,
            "gpt_adaptbpe": 45_398,
        }
        for label, expansion in expected.items():
            candidate = candidates[label]
            source = Path(candidate["source"])
            if not source.is_absolute():
                source = BASELINE_ROOT / source
            tokenizer = read_json(source / "tokenizer.json")
            base_ids = {
                int(value) for value in tokenizer["model"]["vocab"].values()
            }
            base_ids.update(
                int(row["id"]) for row in tokenizer.get("added_tokens", [])
            )
            self.assertEqual(base_ids, set(range(len(base_ids))), label)

            spec_path = Path(candidate["adapter_spec"])
            if not spec_path.is_absolute():
                spec_path = BASELINE_ROOT / spec_path
            spec = read_json(spec_path)
            self.assertEqual(len(spec["donor_model_tokens"]), expansion)
            self.assertEqual(spec["requested_expansion"], expansion)
            self.assertEqual(
                spec["final_model_vocab_size"] - spec["base_model_vocab_size"],
                expansion,
            )
            first_new_id = max(base_ids) + 1
            active_ids = base_ids | set(
                range(first_new_id, first_new_id + expansion)
            )
            self.assertEqual(
                active_ids,
                set(range(len(base_ids) + expansion)),
                label,
            )

    def test_worked_merge_ordering_example_matches_real_tokenizers(self) -> None:
        expected_target_tokens = ["ÐºÑĢÐ°", "ÑĹÐ½"]
        for target in ("nemotron", "gpt_oss"):
            tokenizer_path = (
                Path(self.input_lock["targets"][target]["resolved_base_dir"])
                / "tokenizer.json"
            )
            encoded = Tokenizer.from_file(str(tokenizer_path)).encode(
                "країн", add_special_tokens=False
            )
            self.assertEqual(encoded.tokens, expected_target_tokens, target)
            self.assertEqual(encoded.offsets, [(0, 3), (3, 5)], target)

        donor = read_json(Path(self.input_lock["donor"]["resolved_file"]))
        merges = {
            tuple(row) if isinstance(row, list) else tuple(row.split(" ", 1))
            for row in donor["model"]["merges"]
        }
        self.assertIn(("краї", "н"), merges)
        self.assertIn("The required donor operands", self.paper)
        self.assertNotIn(r"\cy{кра}\textbullet{} consumes byte", self.paper)

    def test_repeated_prose_numbers_are_derived_from_artifacts(self) -> None:
        self.assertNotIn("measuring 64\\% on LLaMA-2-7B", self.paper)
        self.assertIn("BART/RoBERTa (64.13\\% ill-tokenization", self.paper)
        self.assertIn("27.76\\% under standard LLaMA-2-7B", self.paper)
        ours = {
            "nemotron": self.summary_rows["nemotron_script_aware"],
            "gpt_oss": self.summary_rows["gpt_script_aware"],
        }
        self.assertIn(
            f"{abs(ours['nemotron']['delta_percent_uk']):.1f}\\% and "
            f"{abs(ours['gpt_oss']['delta_percent_uk']):.1f}\\%",
            self.paper,
        )
        self.assertLessEqual(
            max(
                abs(ours[target][metric])
                for target in ours
                for metric in ("delta_percent_en", "delta_percent_eu_micro")
            ),
            0.05,
        )
        self.assertIn("within 0.05\\%", self.paper)
        self.assertIn(
            f"{100 * self.id_rows['nemotron_script_aware']['same_token_same_id_fraction_of_base_vocab']:.1f}\\%/"
            f"{100 * self.id_rows['gpt_script_aware']['same_token_same_id_fraction_of_base_vocab']:.1f}\\%",
            self.paper,
        )
        self.assertIn(
            f"+{ours['nemotron']['delta_percent_neighbors_micro']:.2f}\\%/"
            f"+{ours['gpt_oss']['delta_percent_neighbors_micro']:.2f}\\%",
            self.paper,
        )
        self.assertIn(
            f"{self.id_rows['nemotron_script_aware']['same_token_same_id_rows']:,}/"
            f"{self.id_rows['nemotron_script_aware']['base_model_vocab_entries']:,} and "
            f"{self.id_rows['gpt_script_aware']['same_token_same_id_rows']:,}/"
            f"{self.id_rows['gpt_script_aware']['base_model_vocab_entries']:,}",
            self.paper,
        )

        for target, prefix in (("nemotron", "nemotron"), ("gpt_oss", "gpt")):
            reachability = self.reachability_rows[f"{prefix}_script_aware"]
            inserted = reachability["scopes"]["strict_backend_inserted_nodes"]
            donor = reachability["scopes"][
                "operational_ignore_merges_false_donor_surfaces"
            ]
            self.assertEqual(inserted["broken"], 0)
            self.assertEqual(donor["broken"], 0)
            direct = self.direct_transfer_rows[target]
            self.assertIn(
                f"{direct['strict_broken_inserted']:,}/{direct['inserted_nodes']:,}",
                self.paper,
            )
            self.assertIn(
                f"{100 * direct['strict_broken_fraction']:.2f}\\%",
                self.paper,
            )

        donor_json = read_json(Path(self.input_lock["donor"]["resolved_file"]))
        self.assertEqual(len(donor_json["model"]["vocab"]), 150_000)
        self.assertIn("150,000 entries", self.paper)
        for target in ("nemotron", "gpt_oss"):
            port = read_json(
                BASELINE_ROOT
                / "reports/adaptbpe_port_validation"
                / f"{target}.json"
            )
            self.assertEqual(port["pieces_checked"], 500)
            self.assertEqual(port["mismatches"], 0)
        self.assertIn("500 Ukrainian pre-tokenized pieces per target (0 mismatches)", self.paper)


if __name__ == "__main__":
    unittest.main()
