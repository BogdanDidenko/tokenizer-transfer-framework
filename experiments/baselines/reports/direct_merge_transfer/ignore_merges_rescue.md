# `ignore_merges=true` operational rescue audit

Strict-broken means the inserted model-vocabulary key does not reduce to its assigned ID through the BPE model with the shortcut disabled. Operational rescue means its valid UTF-8 isolated surface encodes as that exact ID with `ignore_merges=true` but not with `false`.

| Target | Inserted | Strict-broken | Valid strict-broken surfaces | Broken with `false` | Broken with `true` | Rescued by `true` | Rescue rate among `false` failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| nemotron | 28,134 | 4,513 | 4,512 | 4,512 | 0 | 4,512 | 100.00% |
| gpt_oss | 45,398 | 104 | 104 | 104 | 0 | 104 | 100.00% |

Invalid UTF-8 merge nodes are excluded from the operational surface denominator and remain part of the strict model-level denominator.
