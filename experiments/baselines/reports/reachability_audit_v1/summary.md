# Reachability audit

All strict measurements call the pinned Rust `tokenizers` BPE backend with `ignore_merges=false`. Operational measurements call the full `Tokenizer.encode()` pipeline. Added-token contents are excluded from the strict model-vocabulary denominator and audited separately.

| Target | Candidate | Strict full | Strict inserted | Newly broken retained | Donor default | Donor strict-mode | New-key default | New-key strict-mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nemotron | nemotron_base | 0/130072 | — | 0/130072 | — | — | — | — |
| nemotron | nemotron_global | 0/130072 | 0/28134 | 0/101938 | 0/26415 | 0/26415 | — | — |
| nemotron | nemotron_reset_global | 0/130072 | 0/28134 | 0/101938 | 0/27975 | 0/27975 | — | — |
| nemotron | nemotron_script_aware | 0/130072 | 0/28134 | 0/101938 | 0/27975 | 0/27975 | — | — |
| nemotron | nemotron_alabi_frequency | 0/130072 | 0/28134 | 0/101938 | 0/27975 | 0/27975 | — | — |
| nemotron | nemotron_adaptbpe_fixed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| nemotron | nemotron_purason_frequency | 0/130072 | — | 0/96367 | — | — | — | — |
| nemotron | nemotron_retrained_multilingual | 0/130078 | — | 0/1 | — | — | — | — |
| nemotron | nemotron_adaptbpe | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| gpt_oss | gpt_base | 0/199998 | — | 0/199998 | — | — | — | — |
| gpt_oss | gpt_global | 0/199998 | 0/45398 | 0/154600 | 0/40073 | 0/40073 | — | — |
| gpt_oss | gpt_reset_global | 0/199998 | 0/45398 | 0/154600 | 0/45232 | 0/45232 | — | — |
| gpt_oss | gpt_script_aware | 0/199998 | 0/45398 | 0/154600 | 0/45232 | 0/45232 | — | — |
| gpt_oss | gpt_alabi_frequency | 0/199998 | 0/45398 | 0/154600 | 0/45232 | 0/45232 | — | — |
| gpt_oss | gpt_adaptbpe_fixed | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |
| gpt_oss | gpt_purason_frequency | 0/199998 | — | 0/147715 | — | — | — | — |
| gpt_oss | gpt_retrained_multilingual | 0/199977 | — | 0/2 | — | — | — | — |
| gpt_oss | gpt_adaptbpe | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |

Cells report broken/checked; any exclusions are shown explicitly. `Strict full` means all BPE model-vocabulary entries except contents registered as added tokens. `Strict inserted` is available only when the exact surgery manifest is present. `Newly broken retained` counts same-token/same-ID rows that were strict-reachable in the base but not in the candidate. `New-key` operational columns are optional diagnostics for configs that explicitly request them; invalid UTF-8 model keys are reported as exclusions in the JSON.
