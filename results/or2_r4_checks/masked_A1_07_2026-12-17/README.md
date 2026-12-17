# OR2 masked development decision

Decision on 17 December 2026, archived on 18 December 2026 (Brisbane) · RC4 Section 5 · [中文报告](review.zh.md)

**A passes.** The first prespecified configuration and the first planned sample size passed for all three models. Select A1, all Search steps, temperature 0.7 and 400 new questions each from HotpotQA, MuSiQue and 2Wiki. Use the same 1,200 questions for all three models. No configuration was rejected. The procedure did not need a larger sample, a first-step restriction, temperature 1.0, A2 or a fallback primary test.

The primary contrast is `Q1_logprob` for the pairwise selector, comparing T + L + H with T + L while keeping the current thought fixed. A support hit means that the retriever returns a paragraph listed as supporting by the dataset. A search that returns no match scores zero. The minimum useful effects remain 0.01 for Q1 and 0.01 F1 for U1.

## Evidence for the decision

All fits used the full tuning grid and the OR1 training split. Five outer folds of 80 questions per dataset kept each MuSiQue component together. All design decisions used masked summaries. The table shows the projected 95% interval half-widths for the primary contrast and the conditional difference in choice accuracy. The grouped, paired bootstrap used 2,000 replicates and seed 0.

| Model | Eligible prefixes ≥85% | Discordant groups ≥40 | Q1 ≤0.005 | Conditional ≤0.08 | Invalid replicates, Q1 / conditional |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 100% | 286 | 0.001782 | 0.038142 | 0 / 0 |
| Llama 3.1-8B | 100% | 383 | 0.002365 | 0.037436 | 0 / 0 |
| Qwen3-8B | 100% | 174 | 0.001536 | 0.057409 | 0 / 0 |

The mass of outcome-changing disagreements was nonzero in each model. The [primary summary](summary.json) includes concentration, counts, fold sizes and software versions. The [decision log](decision.json) records the single combination considered. Other sizes and the first-step scope appear in the program's routine diagnostics only.

## C1 capacity

| Model | Selection shift Δ | 1.96 × σΔ | Projected nonzero coefficients |
|---|---:|---:|---:|
| Qwen2.5-7B | 0.091402 | 0.008150 | 6,165 |
| Llama 3.1-8B | 0.120965 | 0.009537 | 9,466 |
| Qwen3-8B | 0.086877 | 0.007610 | 8,019 |

Allow for 23,650 branch terms across three models if all qualify. Determine coverage separately per model, using the upper endpoint of the paired 95% interval for Δ on the scored test candidates, before any continuation. Run C1 if that endpoint reaches 0.01. The pilot does not determine coverage.

## B1 replication

D1 is secondary. Its half-width uses the development group sizes. B1 fits retain the five title features. Only fresh reference searches that returned a result enter the replication subset. Re-query is zero by construction. The empty-title count is empirical.

| Model | Steps by dataset in the order above | Steps | Contributing questions | Re-query / empty title | D1 half-width | Invalid replicates |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 687 / 906 / 924 | 2,517 | 1,199 | 0 / 0 | 0.024675 | 0 |
| Llama 3.1-8B | 721 / 980 / 978 | 2,679 | 1,200 | 0 / 0 | 0.020166 | 0 |
| Qwen3-8B | 674 / 860 / 923 | 2,457 | 1,199 | 0 / 0 | 0.025079 | 0 |

The [independent checkpoint counts](coverage_check.json) agree with the [B1 reports](b1_summary.json) for all nine cells. Adding this analysis left the primary decision unchanged.

For the Llama B1 input reader, identical strings within each field were encoded once using the pinned encoder and restored to their original order. A synthetic test confirmed identical B1 predictions with access to sentence embeddings blocked. The sequential queue started a second Qwen3 B1 run while the parallel run was still active. Both logged 2,457 steps, a half-width of 0.025078832103 and no invalid replicates. Only the final file was retained, and it contributes once.

## Provenance and limits

- The [pre-pilot record](pilot_record.2026-12-17.json) was present in commit `59d84d2b8c30300298e06384309efd9c40e85bff`. The [settings](pilot_settings.json) identify the R4 archive, its 41 analysis source files, model revisions, training configurations, tuning grids, index schema and test results. The development root was `runs/or2_r4`.
- The planned sample sizes use empirical training group sizes. The initial MuSiQue inventory contained 445 questions in 263 components, compared with 321 components among 400 training questions. Recheck the final sample and component counts. The ID lists from the three earlier 500-question gold-title checks were unavailable, leaving overlap unknown.
- These results establish projected precision only. Effects remain masked. The final Section 8 registration, evaluation manifest, full-development refit, evaluation trajectories and C1 remain outstanding.
- [SHA256SUMS](SHA256SUMS) covers the eight files archived at the primary decision, including both interim reviews. [ARCHIVE.sha256](ARCHIVE.sha256) covers the complete review, excluding the checksum file itself. From the extracted folder, `sha256sum -c ARCHIVE.sha256` verifies every listed file.
