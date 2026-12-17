# OR2 final registration · RC4 Section 8

**Registered 18 December 2026, Brisbane, before OR2 evaluation collection.** The sole primary test is the pairwise selector's `Q1_logprob` under A1, all Search steps, temperature 0.7. The three models share 1,200 evaluation questions. [RC4 with Amendment 1](open_retrieval_v2.md) governs the estimands and claims. The [dated declaration](../configs/or2/registration.2026-12-18.json) binds the recovered overlap counts to the [ordered sample and component map](../manifests/open_retrieval/or2_freeze.2026-12-18.json).

The LF-normalized SHA-256 of the frozen manifest is
`944cc90851675f0521e0c3a211cdc9ad5d98089f76c49872d580f5bfc2fc2eb7`.

## 1. Questions and historical exposure

| Dataset | Selected | Resampling groups | Shared IDs with the 500-question title check | Outside that check |
|---|---:|---:|---:|---:|
| HotpotQA | 400 | 400 | 26 (6.50%) | 374 |
| MuSiQue | 400 | 245 | 79 (19.75%) | 321 |
| 2Wiki | 400 | 400 | 13 (3.25%) | 387 |
| Total | 1,200 | 1,045 | 118 (9.83%) | 1,082 |

**Historical exclusions.** The OR1 loader reproduced the pinned question manifest. Exclusions include 900 legacy and 800 held-out HotpotQA questions, 4,200 earlier 2Wiki source questions, all OR1 train, test and pilot splits, and all 6,100 OR1 matched-source questions including the reserve. The text comparison includes 9,960 TriviaQA references. The [independent audit](../results/or2_r4_checks/registration_2026-12-18/selection_audit.json) checks the three new splits against twelve OR1 splits, four reference pools and each other, including within-split checks. Across 54 comparisons it found no shared IDs in comparable namespaces, no identical normalized text and no pair at or above cosine 0.8. The maximum was 0.798426 within MuSiQue. These exclusions and comparisons are separate from the title checks below.

The deterministic order is HotpotQA, MuSiQue, 2Wiki. Before the similarity screen the three candidate lists contained 4,605, 447 and 1,226 questions. Before reaching 400 acceptances in each, the selector skipped 0, 2 and 108 near duplicates respectively. The original salt and word unigram/bigram TF–IDF rules apply. The manifest records each ordered ID list, the reference and historical ID digests, exclusions, and group assignments. The audit provides an additional SHA-256 digest of each ordered ID list.

**MuSiQue grouping.** The complete official development split has 2,417 questions in 544 components. The 600 OR1 test questions form 298 components if grouped in isolation. They touch 280 components on the full development graph because other questions can connect them. Exclude all 280 before selecting OR2. An independent graph walk reproduced the full-graph group label of every selected question. No selected component touches OR1 test, and no selected single-hop ID occurs in OR1 test, train or pilot.

| Selected questions per component | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Components | 170 | 27 | 26 | 17 | 2 | 2 | 0 | 1 |

**Title checks of 7 December.** On 18 December the author supplied the [regenerated ID lists](../results/or2_gold_title_checks_2026-12-07/ids.json) and the original [HotpotQA and 2Wiki](../results/or2_gold_title_checks_2026-12-07/pool_check.py) and [MuSiQue](../results/or2_gold_title_checks_2026-12-07/musique_check.py) scripts. Replaying just the draws against the pinned data reproduced all 1,500 IDs in order and all three ID digests. HotpotQA and 2Wiki each use a fresh seed-0 generator and sample 500 indices without replacement. MuSiQue takes the first 500 positions of the third permutation from a seed-0 generator. The earlier counts of 315/4,605, 87/445 and 47/1,014 refer to the provisional pools. The table above uses the locked sample.

In MuSiQue, 68 selected components contain a directly shared question. In total 71 selected components touch the title-check sample on the full graph, covering 160 selected questions. Of these, 79 are direct overlaps and 81 are connected only. RC4 Section 2 requires disclosure of these feasibility checks. They used gold-title queries and involved no new agent trajectories. Retain the prespecified sample and report this exposure. Do not describe the sample as entirely unseen in prior feasibility work.

**Which overlap fields to use.** The frozen manifest's `declaration.overlap_audit` is authoritative for these checks. Its counts and source hashes supersede the historical nulls and fixed no-list message under `selection`, which R4 emits unconditionally, and the earlier inventory and masked-review notes. This preserves the exact R4 source and sample. The [additional verifier](../scripts/or2_registration_audit_2026-12-18.py) recomputes both the selected rows and the title-check evidence. The audit file's LF SHA-256 is `1aa01c1f9d70724a2345b0d75f6295294a8ebaf66d7379f5c171d17f30400717`.

## 2. Audit, selection and precision

The [OR1 audit entry](open_retrieval_v2_record.md#or1-audit) records completion of the 50-item blind repeat on 17 December and the limits of the label audit. See the [OR1 results](open_retrieval_v1_results.md) for checksums and agreement. Y is one when the returned paragraph is in the dataset support set. A valid no-match search or an unlisted paragraph scores zero. Claim support hits only. The audit does not establish human usefulness or recalibrate Y.

The [14 December declaration](../configs/or2/pilot_record.2026-12-14.json) fixed εQ = 0.01 in support hit rate, εU = 0.01 F1, the unconditional Q1 half-width target 0.005, seed 0 and the Section 5 mask before training collection. The [17 December record](../configs/or2/pilot_record.2026-12-17.json) added the blind repeat and pre-pilot registration dates before fitting. The [masked decision](../results/or2_r4_checks/masked_A1_07_2026-12-17/decision.json) passed on 17 December at the first configuration and first size. No configuration was rejected. The fixed order stopped before larger samples, temperature 1.0, the first-step restriction or A2. B1 remains secondary.

| Model | Eligible prefixes | Projected discordant groups | Q1 half-width | Conditional half-width | Δ | 1.96 × σΔ | C1 terms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 100% | 286 | 0.001782 | 0.038142 | 0.091402 | 0.008150 | 6,165 |
| Llama 3.1-8B | 100% | 383 | 0.002365 | 0.037436 | 0.120965 | 0.009537 | 9,466 |
| Qwen3-8B | 100% | 174 | 0.001536 | 0.057409 | 0.086877 | 0.007610 | 8,019 |

The [masked review](../results/or2_r4_checks/masked_A1_07_2026-12-17/README.md) documents the nonzero outcome-changing disagreements and all interval checks. Projections use training group sizes. MuSiQue has 321 components in training, 263 in the provisional inventory and 245 in the locked sample. No precision guarantee follows for the test sample. Use the 245 actual components at inference. No effect estimate informed selection.

## 3. Candidates, fitting and inference

- Keep the current thought and original prefix through the opening bracket of `Search[`. Re-encode the shared text once only when a token straddles that boundary. Sample the argument alone. Pool each original token intersecting a span once, including a token crossing the closing bracket.
- Generate exactly six attempts per reference Search. Use top-p 1, disabled top-k, repetition penalty 1 and a 128-token limit. Stop at the first closing bracket, line break, EOS or limit. Require closure and a nonempty trimmed argument. Retain repetitions, same-document returns and valid no-match searches. Use the greedy reference if fewer than two attempts are valid. Derive each seed from the first eight SHA-256 bytes of the JSON list of base seed, model, dataset, question ID, step, design and zero-based attempt, in big-endian order.
- Pool within model. Use the [fixed assignments](../results/or2_r4_checks/registration_2026-12-18/development_folds.json) for all models and arms. Each dataset contributes 80 questions per outer fold. MuSiQue contributes 64, 64, 64, 64 and 65 groups. Use the remaining buckets for nested grouped cross-fitting. Each model's masked report records outer and inner counts for each dataset.
- Weight datasets equally, then contributing questions and eligible steps equally within their respective units. Select text family, hidden layer and base regularization by grouped reference-step AUROC, then tune the pointwise reference monitor on reference steps. Tune the pairwise stage by within-state support value. Fit logistic regression without intercept on unequal-label differences with both orientations at half weight and the total valid-pair denominator. Use fitting-only transforms. Select the first maximum in grid order and split tied choices equally. The [exact settings](../results/or2_r4_checks/masked_A1_07_2026-12-17/pilot_settings.json) give all layer and regularization grids, normalization, revisions, tokenizer hashes and collection keys.
- The sole primary comparison adds the hidden score to text and argument log-probability features. Use 2,000 paired percentile draws, seed 0, sharing indices across models, resampling questions for HotpotQA and 2Wiki and components for MuSiQue. Retain nested rows and recompute denominators. A consistent positive effect requires the lower endpoint of each model's two-sided 95% interval to exceed zero. Suppress a statistic's interval if more than 1% of draws are invalid. Preserve all secondary analyses and claims in Sections 7 and the appendices.

## 4. C1 and B1

Allow for **23,650 nonzero continuation terms** across the three models. After blind test scoring and before rollouts, report Δ, its paired 95% interval, 1.96 × σΔ and the actual nonzero count for each model. Run C1 when the upper endpoint reaches 0.01. Otherwise report the bound. Each required coefficient uses a fresh execution of the selected action and greedy continuation from the original state, retaining the remaining eight-step budget. Use the pinned A800 BF16 stack, one unpadded branch per call, at most 128 new tokens per step and the OR1 observation stops. Never substitute recorded suffixes.

Cache only within a prefix on identical token history, question, transcript, action, observation, updated read set, step, remaining budget and runtime settings including model, tokenizer and pool revisions. Before evaluation rollouts, repeat each eligible suffix twice for the first five replayable development questions per dataset. Stop on divergence and document the cause of any stable discrepancy with the original. Report U1 and paired exact-match differences, with maximum normalized scores over aliases and zero for missing or invalid answers. Record completion, steps, tokens, lookups and mean and P95 branch time where available. Sparse continuations cannot establish full request latency, absolute final scores or rescue and harm counts. Record actual coverage, replay checks and measured costs in a subsequent execution record.

B1 uses all five title features. The fresh returned reference subset has 2,517, 2,679 and 2,457 steps in table order. Re-query and empty-title counts are zero for every model. Retain re-query, empty normalized title, exact match, title Jaccard and question overlap. The full index adds raw BM25 top score, top-two gap, returned score and rank and two missingness indicators. Raw rank precedes filtering and title overrides, with ties in pool order. Use zero placeholders for missing values and standardize the extra six columns on fitting rows only. See the [B1 counts and secondary precision](../results/or2_r4_checks/masked_A1_07_2026-12-17/b1_summary.json).

## 5. Reproduction and scope

The pre-pilot commit is `59d84d2b8c30300298e06384309efd9c40e85bff`. The [reproducibility manifest](../results/or2_r4_checks/registration_2026-12-18/reproducibility.json) covers the working source including files outside that commit, prompts, data and metadata hashes, model inputs, tests and environment. The 41-file analysis digest is `0b5207316180c89c08532e93291fae9c41c6263f348f08c5f48db7e42d417ad7`. All three [real-weight preflights](../results/or2_r4_checks/a800-2026-12-14/README.md) used synthetic sequences. The Windows suite passed 58 tests with one Linux-only lock test skipped. The [return receipt](../results/or2_r4_checks/a800-2026-12-14/verified_return_2026-12-16.json) and frozen manifest bind 3,600 training checkpoints.

The dated archive is `report/or2-rc4-registration-2026-12-18.zip` in the project workspace, with an adjacent SHA-256 file. It includes the source snapshot, checksummed inputs, original review, evidence and verification instructions. Restore external dataset files, pinned weights and the existing `runs/or2_r4/train` checkpoints separately. Development fits produced masked diagnostics. The full-development refit, private prediction artefacts and hashes are generated at the later prediction stage. No evaluation trajectory, C1 outcome or test score was available at registration.
