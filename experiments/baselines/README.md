# TokShop 2026 tokenizer experiments

This directory contains the paper-facing implementations, pinned evaluation
suite, tokenizer artifacts, and audit reports for
*Writing-System-Level Tokenizer Adaptation for Byte-Level BPE*.

## Experimental design

- Targets: pinned Nemotron-3-Nano and GPT-OSS-20B tokenizers from
  `configs/main.json`.
- Fixed replacement budgets: 28,134 Nemotron rows and 45,398 GPT-OSS rows.
- Donor: the pinned `lapa-llm/tokenizer` artifact.
- Alabi-style selection, Purason continued BPE, and the direct-transfer
  control use the same pinned 100M-character Ukrainian HPLT slice. AdaptBPE
  and our method use the released donor. Fresh retraining uses a separately
  pinned 100M-character UK50/EU50 mixture.
- Evaluation: 100k documents each from Ukrainian Malyuk and C4
  EN/ES/FR/IT/DE/RU/BG/BE, plus all 94 available Cyrillic Crimean-Tatar
  documents.
- Fertility: tokens divided by maximal non-whitespace spans (`\S+`).
- ID preservation: base model-vocabulary rows retaining the same raw token at
  the same numeric ID.

The samples, repository revisions, sampling order, text hashes, and runtime
(Transformers 4.57.3; Tokenizers 0.22.1) are pinned. EU is the
micro-aggregate of ES/FR/IT/DE.

## Released artifacts

`release-manifest.json` pins the GitHub release tag, asset URL, byte size, and
SHA-256 for all serialized tokenizers used by the final tables. Download,
extract, and verify the per-file inventory with:

```bash
python -m src.fetch_release_assets
```

The archive contains the pinned base and donor serializations, the final
script-aware/global/Alabi/Purason/retraining/AdaptBPE artifacts, and the
direct-transfer diagnostic. Raw corpora are not redistributed: the commands
below reconstruct them from immutable upstream dataset revisions and verify
their ordered-text and file hashes against the committed manifests.

## Methods

The three selector comparisons share the same target tokenizer, donor order,
slot budget, target pre-tokenizer eligibility check, Cyrillic reset,
dependency-safe merge cleanup, and BPE-guided insertion:

1. script-aware selection (ours);
2. global descending-ID selection after the same Cyrillic reset;
3. Alabi-style adaptation-corpus frequency selection.

The remaining baselines keep their own published construction logic:

4. Purason et al. continued BPE with leaf-frequency pruning;
5. AdaptBPE recursive longest-substring initialization, both a
   constraint-matched runtime arm and its published vocabulary-expansion arm;
6. fresh same-size BPE retraining on the UK50/EU50 mixture.

For Table 2, `fixed` means the same total active tokenizer-ID budget as the
corresponding base: the union of IDs in the BPE model vocabulary and the
added-token overlay. It does not mean that the old assignments are preserved;
that property is reported separately as `IDs kept`.

TokenAdapt is an embedding-initialization method for an already selected
destination tokenizer, so it has no independent token-count row. Its valid
comparison requires equal continued-pretraining compute and model-level
evaluation; see `reports/tokenadapt_scope.md`.

## Dependency-safe selection

Three-component merge cleanup is necessary but insufficient: deleting an
internal merge-graph node can leave a retained parent without any derivation.
The script-aware selector therefore:

1. constructs the tentative tokenizer and disables `ignore_merges`;
2. audits every retained same-ID model key with the Rust BPE backend;
3. restores an optional removed prerequisite and replaces it with the next
   eligible descending-ID candidate, or adds the dependent to the removal
   closure if the prerequisite belongs to the mandatory target reset;
4. repeats until the retained scope has zero newly broken entries.

The final manifests record 2 restored/replaced prerequisite candidates for
Nemotron and 14 for GPT-OSS; neither target required a mandatory-reset
closure. Exact slot budgets and vocabulary sizes are preserved.

## Environment and pinned data

Create the construction and evaluation environments:

```bash
python -m venv ../../.venv
../../.venv/bin/pip install -r requirements.txt
../../.venv/bin/pip install -e ../..

git clone https://github.com/taidopurason/tokenizer-extension ../tokenizer-extension
git -C ../tokenizer-extension checkout 15e9ed7f5f1e736790e977534d9613b1a8bfc82c
../../.venv/bin/pip install -e ../tokenizer-extension

python -m venv ../../.venv-table6-evaluation
../../.venv-table6-evaluation/bin/pip install \
  -r requirements-table6-evaluation.txt
```

Prepare and verify the pinned evaluation suite:

```bash
../../.venv-table6-evaluation/bin/python -m src.prepare_table6_evaluation
../../.venv-table6-evaluation/bin/python -m src.verify_table6_evaluation
```

The suite definition is `configs/table6_evaluation.json`; materialized inputs
and manifests are in `data/table6_recovered_v1`.

Prepare construction inputs:

```bash
../../.venv/bin/python -m src.prepare_inputs
../../.venv/bin/python -m src.prepare_training_corpus --profile production \
  --output data/hplt_uk_production_100000000_chars.jsonl
../../.venv/bin/python -m src.prepare_multilingual_training_corpus
```

## Build the paper tokenizers

```bash
PYTHONPATH=../..:. ../../.venv/bin/python \
  -m src.run_global_baseline \
  --target nemotron \
  --mode script_aware_target_reset \
  --output-root artifacts/global_donor_id

PYTHONPATH=../..:. ../../.venv/bin/python \
  -m src.run_global_baseline \
  --target gpt_oss \
  --mode script_aware_target_reset \
  --output-root artifacts/global_donor_id
```

Other entry points are `src.run_global_baseline`,
`src.run_alabi_baseline`, `src.run_purason_baseline`,
`src.prepare_adaptbpe_baseline`, and `src.run_same_size_retraining`.

## Evaluate and audit

The complete paper tokenizer list is
`configs/table6_tokenizers_final.json`. Run:

```bash
PYTHONPATH=. ../../.venv-table6-evaluation/bin/python \
  -m src.evaluate_table6_fertility \
  --tokenizer-config configs/table6_tokenizers_final.json \
  --output-dir reports/table6_final/results

PYTHONPATH=. ../../.venv-table6-evaluation/bin/python \
  -m src.summarize_table6_results \
  --tokenizer-config configs/table6_tokenizers_final.json \
  --results-dir reports/table6_final/results \
  --output-prefix reports/table6_final/table6_baselines

PYTHONPATH=. ../../.venv-table6-evaluation/bin/python \
  -m src.reachability_audit \
  --tokenizer-config configs/table6_tokenizers_final.json

PYTHONPATH=. ../../.venv-table6-evaluation/bin/python \
  -m src.id_preservation_audit \
  --tokenizer-config configs/table6_tokenizers_final.json

PYTHONPATH=. ../../.venv-table6-evaluation/bin/python \
  -m src.generate_paper_baseline_table \
  --summary reports/table6_final/table6_baselines.json \
  --output reports/table6_final/paper_baseline_table.tex
```

Paper-facing outputs:

- `reports/table6_final/table6_baselines.json`;
- `reports/table6_final/table6_baselines_raw_counts.md`;
- `reports/table6_final/paper_baseline_table.tex`;
- `reports/reachability_audit_v1/report.json`;
- `reports/id_preservation_audit_v1/report.json`.

The strict audit calls `Tokenizer.model.tokenize()` with
`ignore_merges=false`. The operational audit calls the full
`Tokenizer.encode()` pipeline on raw donor surfaces. Added-token contents are
excluded from the strict BPE denominator and are checked operationally.

Run the complete regression suite in the construction environment (which
contains `unicodedataplus` and the local framework dependencies):

```bash
PYTHONPATH=../..:. ../../.venv/bin/python -m unittest discover -s tests -v
```

These experiments establish tokenizer structure, compression, and numeric-ID
compatibility. They do not establish downstream task quality or quantify how
much continued pretraining ID preservation saves.
