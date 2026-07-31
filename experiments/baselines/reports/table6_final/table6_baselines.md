# Baselines on the pinned evaluation suite

Counts use the pinned samples and the declared compatibility setting (`add_special_tokens=True`). EU is the micro-aggregate of ES/FR/IT/DE; EN is reported separately. Percentages are relative to the corresponding unmodified target tokenizer, and lower is better.

| Target | Method | UK tokens | ΔUK | EU tokens | ΔEU | EN tokens | ΔEN | CRH tokens | ΔCRH | ΔRU/BG/BE micro |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nemotron | Base | 62,087,149 | +0.00% | 365,218,644 | +0.00% | 47,630,139 | +0.00% | 6,623,516 | +0.00% | +0.00% |
| nemotron | Global last-ID | 41,683,211 | -32.86% | 375,496,243 | +2.81% | 48,259,964 | +1.32% | 6,254,421 | -5.57% | -3.62% |
| nemotron | Target reset + global last-ID | 41,342,391 | -33.41% | 372,824,514 | +2.08% | 48,093,906 | +0.97% | 6,641,099 | +0.27% | +6.74% |
| nemotron | Script-aware (ours; donor-ID order) | 41,303,450 | -33.48% | 365,264,894 | +0.01% | 47,646,064 | +0.03% | 6,639,984 | +0.25% | +6.65% |
| nemotron | Alabi-style frequency + target reset (100M; donor-ID order) | 41,327,209 | -33.44% | 372,393,998 | +1.96% | 48,021,244 | +0.82% | 6,640,651 | +0.26% | +6.67% |
| nemotron | AdaptBPE runtime (fixed budget) | 45,199,763 | -27.20% | 365,307,650 | +0.02% | 47,663,857 | +0.07% | 8,688,862 | +31.18% | +33.16% |
| nemotron | Purason leaf-frequency (100M) | 41,734,441 | -32.78% | 375,486,827 | +2.81% | 48,193,769 | +1.18% | 6,385,959 | -3.59% | -5.38% |
| nemotron | Same-size BPE (UK50/EU50) | 39,474,456 | -36.42% | 363,629,028 | -0.44% | 51,731,975 | +8.61% | 6,757,497 | +2.02% | +3.23% |
| nemotron | AdaptBPE runtime (+28,134 vocab) | 41,666,591 | -32.89% | 365,218,899 | +0.00% | 47,630,843 | +0.00% | 6,403,126 | -3.33% | +2.45% |
| gpt_oss | Base | 59,447,036 | +0.00% | 335,188,687 | +0.00% | 45,423,925 | +0.00% | 5,995,822 | +0.00% | +0.00% |
| gpt_oss | Global last-ID | 38,931,392 | -34.51% | 345,548,183 | +3.09% | 45,922,805 | +1.10% | 5,629,677 | -6.11% | -2.14% |
| gpt_oss | Target reset + global last-ID | 37,710,657 | -36.56% | 342,560,320 | +2.20% | 45,776,646 | +0.78% | 6,194,829 | +3.32% | +10.10% |
| gpt_oss | Script-aware (ours; donor-ID order) | 37,686,906 | -36.60% | 335,247,179 | +0.02% | 45,445,165 | +0.05% | 6,192,238 | +3.28% | +10.06% |
| gpt_oss | Alabi-style frequency + target reset (100M; donor-ID order) | 37,699,615 | -36.58% | 342,282,676 | +2.12% | 45,741,913 | +0.70% | 6,193,900 | +3.30% | +10.06% |
| gpt_oss | AdaptBPE runtime (fixed budget) | 41,563,993 | -30.08% | 335,287,594 | +0.03% | 45,464,343 | +0.09% | 8,121,395 | +35.45% | +39.47% |
| gpt_oss | Purason leaf-frequency (100M) | 38,215,582 | -35.71% | 345,821,454 | +3.17% | 45,906,828 | +1.06% | 5,848,001 | -2.47% | -4.10% |
| gpt_oss | Same-size BPE (UK50/EU50) | 36,764,249 | -38.16% | 332,619,002 | -0.77% | 48,892,437 | +7.64% | 6,584,469 | +9.82% | +7.14% |
| gpt_oss | AdaptBPE runtime (+45,398 vocab) | 37,717,860 | -36.55% | 335,188,735 | +0.00% | 45,424,573 | +0.00% | 5,719,898 | -4.60% | +2.76% |
