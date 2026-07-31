# ID-preservation audit

`IDs kept` is measured from the actual standalone vocabularies or, for AdaptBPE, from the pinned runtime replacement/expansion spec. No paper-table value is inferred from a target-name budget formula.

| Target | Candidate | Artifact | Base rows | Candidate rows | Same token + same ID | IDs kept |
|---|---|---|---:|---:|---:|---:|
| nemotron | nemotron_base | standalone_tokenizer | 131072 | 131072 | 131072 | 100.000000% |
| nemotron | nemotron_global | standalone_tokenizer | 131072 | 131072 | 102938 | 78.535461% |
| nemotron | nemotron_reset_global | standalone_tokenizer | 131072 | 131072 | 102938 | 78.535461% |
| nemotron | nemotron_script_aware | standalone_tokenizer | 131072 | 131072 | 102938 | 78.535461% |
| nemotron | nemotron_alabi_frequency | standalone_tokenizer | 131072 | 131072 | 102938 | 78.535461% |
| nemotron | nemotron_adaptbpe_fixed | runtime_adapter_spec | 131072 | 131072 | 102939 | 78.536224% |
| nemotron | nemotron_purason_frequency | standalone_tokenizer | 131072 | 131072 | 97367 | 74.285126% |
| nemotron | nemotron_retrained_multilingual | standalone_tokenizer | 131072 | 131066 | 13 | 0.009918% |
| nemotron | nemotron_adaptbpe | runtime_adapter_spec | 131072 | 159206 | 131072 | 100.000000% |
| gpt_oss | gpt_base | standalone_tokenizer | 199998 | 199998 | 199998 | 100.000000% |
| gpt_oss | gpt_global | standalone_tokenizer | 199998 | 199998 | 154600 | 77.300773% |
| gpt_oss | gpt_reset_global | standalone_tokenizer | 199998 | 199998 | 154600 | 77.300773% |
| gpt_oss | gpt_script_aware | standalone_tokenizer | 199998 | 199998 | 154600 | 77.300773% |
| gpt_oss | gpt_alabi_frequency | standalone_tokenizer | 199998 | 199998 | 154600 | 77.300773% |
| gpt_oss | gpt_adaptbpe_fixed | runtime_adapter_spec | 199998 | 199998 | 154600 | 77.300773% |
| gpt_oss | gpt_purason_frequency | standalone_tokenizer | 199998 | 199998 | 147715 | 73.858239% |
| gpt_oss | gpt_retrained_multilingual | standalone_tokenizer | 199998 | 200019 | 2 | 0.001000% |
| gpt_oss | gpt_adaptbpe | runtime_adapter_spec | 199998 | 245396 | 199998 | 100.000000% |
