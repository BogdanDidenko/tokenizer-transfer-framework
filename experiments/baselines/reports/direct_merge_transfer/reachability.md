# Reachability audit

All strict measurements call the pinned Rust `tokenizers` BPE backend with `ignore_merges=false`. Operational measurements call the full `Tokenizer.encode()` pipeline. Added-token contents are excluded from the strict model-vocabulary denominator and audited separately.

| Target | Candidate | Strict full | Strict inserted | Newly broken retained | Donor default | Donor strict-mode | New-key default | New-key strict-mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nemotron | nemotron_direct_merge_true | 4513/130072 | 4513/28134 | 0/101938 | 0/0 | 0/0 | — | — |
| nemotron | nemotron_direct_merge_false | 4513/130072 | 4513/28134 | 0/101938 | 0/0 | 0/0 | — | — |
| gpt_oss | gpt_direct_merge_true | 104/199998 | 104/45398 | 0/154600 | 0/0 | 0/0 | — | — |
| gpt_oss | gpt_direct_merge_false | 104/199998 | 104/45398 | 0/154600 | 0/0 | 0/0 | — | — |

Cells report broken/checked; any exclusions are shown explicitly. `Strict full` means all BPE model-vocabulary entries except contents registered as added tokens. `Strict inserted` is available only when the exact surgery manifest is present. `Newly broken retained` counts same-token/same-ID rows that were strict-reachable in the base but not in the candidate. `New-key` operational columns are optional diagnostics for configs that explicitly request them; invalid UTF-8 model keys are reported as exclusions in the JSON.
