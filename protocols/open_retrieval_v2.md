# OR2 · Can hidden states help a retrieval agent choose between queries?

**Experimental protocol · Version 1.0 RC4 · 12 December 2026 · Amendment 1, 14 December 2026**

**Status — design frozen at RC4 on 12 December 2026.** Amendment 1 changes only the order of work. This version supersedes RC1–RC3. Final registration is pending. Complete the blind repeat, the masked training pilot and the freeze record in [Section 8](#8-freeze-record) before collecting any new test trajectories.

**Changes since RC3.** Section 4.5 adds the selection shift Δ, computed from the two selectors' choice weights alone. It bounds both Q1 and U1 and the bootstrap error of each, without retrieval labels, rollouts or extra generation. The C1 coverage rule now uses it: C1 runs in a model unless the upper 95% endpoint of Δ on the test candidates falls below the smallest useful U1 effect. This replaces the projected count of 40 groups with a selector disagreement. The pilot uses Δ only to budget rollouts. Sections 5–8 are updated to match. RC3 records the changes from RC2. Nothing else changes.

**Amendment 1 · 14 December 2026.** Training collection may start before the OR1 blind repeat. It covers reference trajectories, candidate draws, replay, H and L extraction and the offline lookups that construct labels on the OR1 training questions. Fitting, the masked review and every statistic that uses labels still wait for the repeat. Until the repeat is complete, nobody views a training item. The margins, precision target and seed are dated before the first collection. The pilot program enforces this split. A collection binds to the dated declaration and stops if it changes. Fitting, review and registration require the repeat and registration dates. The design, estimands, decision rules and claims are unchanged. Sections 2, 5 and 8 are updated to match.

The two completed studies and their analysis plans remain unchanged. The [OR1 protocol](open_retrieval_v1.md), [results and audit commitments](open_retrieval_v1_results.md), [Study 1 confirmation](main_confirmation_v1.md) and [source comparison](source_swap_v1.md) remain the records of those studies.

## 1. Research question

OR1 found that adding action hidden states to a strong text baseline improved step-level AUROC by 0.032, 0.032 and 0.043 across three models. On Search steps alone the increases were 0.023, 0.021 and 0.031. These comparisons scored the action the agent actually took.

**Why step-level AUROC cannot answer the choice question.** For any score, the pooled AUROC within a dataset is an exact weighted average,

$$
\mathrm{AUROC}=\pi_w\,\mathrm{AUROC}_{\rm within}+(1-\pi_w)\,\mathrm{AUROC}_{\rm across},
$$

where $\pi_w$ is the share of positive–negative step pairs that come from the same question. A change in within-question ranking alone can therefore move the pooled AUROC by at most $\pi_w$. On the OR1 training reference steps, $\pi_w$ is 0.13%–0.18% in the nine model–dataset cells, and 0.14%–0.19% for Search steps alone ([count](../results/or2_auroc_pair_share_2026-12-12.json)). No pair shares a state, because each state has one executed action. P1 thus measures ranking across questions. It cannot show whether hidden states distinguish the actions the agent could have taken at the same state.

A simple case shows how far the two can diverge. Suppose half the questions are easy and half are hard, and each search succeeds independently with probability 0.9 on easy questions and 0.1 on hard ones. A score that is constant within each question type achieves an AUROC of 0.90. It ties every pair of alternatives for the same question, so under random tie-breaking it picks the successful query only half the time when one succeeds and the other fails.

The study therefore asks: **given two candidate searches from the same state, before either is run, does adding hidden states help choose the one that retrieves supporting evidence?** It then follows the chosen searches to the final answer.

| Study component | Question | Outcome | Role |
|---|---|---|---|
| A · Query choice | Given two candidate queries from the same state, does adding hidden states help select the one that retrieves supporting evidence? | Difference in support hit rate, Q1 | Primary test |
| C1 · Final answers | Does the same choice improve the final answer after the agent continues? | Difference in final token F1, U1 | Secondary application study, run where the selection shift allows a useful effect |
| B1 · Index access ([Appendix A](#appendix-a--b1-index-access)) | Does the incremental value of hidden states shrink after the monitor sees the first result's title metadata? | Difference in AUROC gains, D1 | Secondary replication, or sole primary test if A is infeasible |

The study has **one primary contrast**: the pairwise selector with **T + L + H versus T + L**. D1 can replace Q1 only through the development rule in Section 5. Neither the outcome of the human audit nor any secondary result determines whether A runs.

### Terms used throughout

- **State** means the question, previous thoughts, actions and observations, the set of paragraph IDs already seen, and the current step number. A1 also holds the current thought and the beginning of the Search action fixed.
- **Prefix** means the exact input tokens shared by the candidates at a state. A **candidate** is one generated continuation. A **pair** consists of two distinct draws, which can produce the same string.
- **Y** is one if the returned paragraph ID is in the dataset's support set and zero otherwise. A valid search with no match scores zero.
- **J** is a reader's judgement of usefulness given the audit interface. The OR1 audit describes agreement and disagreement on its stratified training sample. It does not calibrate Y for all OR2 candidates or change their labels.
- **U** is the final answer score after the agent runs to completion. Record cost separately. An increase in Y does not imply an increase in U.
- **T** uses text available before retrieval, **L** uses candidate token log probabilities, **H** uses the frozen model's action hidden states, and **I** uses retrieval metadata. The subscript on I identifies which retrieval has already run.

A fixed model and a complete token sequence determine H under deterministic replay. The study measures what a specified readout can extract under a limited training budget. This follows the motivation of [conditional probing](https://aclanthology.org/2021.emnlp-main.122/). An AUROC difference does not measure mutual information or establish a causal mechanism inside the model.

### What each decision may use

| Decision time | Inputs | Used by |
|---|---|---|
| Before any new lookup | The shared prefix, candidates and permitted T, L and H features | A and C1: pick one candidate for a single lookup |
| After the first lookup, before revealing the passage | The original action and its metadata I₀ | B1: estimate the hit probability of the action already run |

Retrieval may run offline on every candidate to construct labels. The pre-retrieval scoring code receives none of those results. It also cannot use support IDs, future observations, answer keys, fitted scores from the test set, or candidate order as features. Compare methods within each access condition.

## 2. Data and fixed environment

Use HotpotQA, MuSiQue-Ans and 2WikiMultihopQA with the original document pools. Reuse the OR1 prompts and pinned revisions of Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Qwen3-8B with thinking disabled. Use bf16 for the study models. Record the device, library versions and decoding settings. The reference environment is the OR1 A800 setup.

The reference agent runs greedily for at most eight steps. Search first checks for an exact normalised title match and uses the [OR1 BM25 implementation](../agentconf/openpool.py). It skips previously seen paragraph IDs and shows at most 300 words. Preserve ID ordering for ties. The resulting trajectory supplies the states for local comparisons. An alternative query at step t does not change the reference state at step t+1.

**Development.** Use only the OR1 training questions, 400 per dataset, shared across models. Fit selectors, choose layers, estimate precision and set rules on these questions. Do not use OR1 test runs to select settings, train a model, choose an endpoint or set a threshold. Preserve the OR1 blind repeat and scoring procedure. [Section 8](#8-freeze-record) sets what may run before the repeat.

**New evaluation questions.** Reuse the [manifest](../manifests/open_retrieval/questions_v1.json) and [selection code](../agentconf/opendata.py). Exclude prior development and held-out questions, TriviaQA references, previous 2Wiki source questions, all OR1 train, test and pilot questions, and all matched-source questions including reserves. Reject identical normalised text and word unigram/bigram TF–IDF cosine similarity of at least 0.8 against reference and already selected pools. Build MuSiQue connected components on the full official development split before filtering. Exclude whole components touching OR1 test and preserve component IDs for analysis.

The initial inventory gave about 4,605, 445 and 1,014 questions respectively. Recheck counts, record the overlap with earlier gold-title feasibility checks in each dataset and document any checks whose IDs cannot be recovered. Record any exclusions and the final question list before collection. The questions are new to the evaluation. The document collections have been used before.

## 3. Candidate generation and replay

### 3.1 Two designs with different interpretations

**A1 · Hold the thought fixed.** For each reference Search, retain the original token prefix through the opening bracket of the action, for example `Action 1: Search[`. Sample only the argument. The same question, prior transcript, read set, current thought and tool name are shared by all draws. Preserve the exact original spelling and whitespace of the action prefix. If a token straddles the intended boundary, encode the shared text through the bracket once before sampling and record that conversion. Never include part of the greedy argument in the shared prefix.

**A2 · Hold the earlier history fixed.** Start immediately after the marker `Thought t:` and resample the entire thought and action. Only valid Search actions enter the pair comparison. This design studies alternative steps from a common history. The current reasoning can differ across candidates.

Generate **six draws per prefix** regardless of validity or observed outcomes. Use top-p 1, top-k disabled, repetition penalty 1 and a maximum of 128 new tokens. The development grid contains temperatures 0.7 and 1.0. Assign reproducible random streams by model, dataset, question, step, design and draw. Do not resample to obtain different labels.

For A1 stop at the first closing bracket, line break, EOS or token limit. Require a closing bracket before a line break or truncation and a nonempty argument after trimming. For A2 use the [reference parser](../agentconf/env.py) on the first action. A Finish, malformed action or empty argument is ineligible. Report each reason. Keep repeated strings and same-document hits with their original multiplicity. A valid no-match search remains eligible.

### 3.2 Tests that must pass before collecting new data

1. **Prefix identity.** Store prompt token IDs and the continuation IDs for every draw. Extract H and L from the same token sequence that generated the candidate. Decoding and re-tokenising the joined string can change tokens at `Search[`. Check exact prefix equality for every draw. Define the rule for a token containing both the closing bracket and trailing characters and apply it uniformly.
2. **Candidate isolation.** Build each candidate's features from an immutable copy of the reference history strictly before t. Give each lookup a fresh copy of the same read set. Never append candidate A's text, returned title or observation to candidate B's history. In a synthetic test, change A's result, reverse order and batch candidates differently. B's pre-retrieval features must remain unchanged up to recorded numerical tolerance.
3. **Independent replay.** Extract the mean and last hidden state across the action span for each stored layer. Use the candidate's own token log probabilities under the frozen model before temperature scaling. L includes the mean and minimum over the argument span, with length available to both arms. Also report the full-action L sensitivity. Test the token offsets and preceding-token shift with a short hand-checked sequence. Do not substitute greedy H for an alternative candidate.
4. **Isolation of labels.** Build features and predictions without label columns. Perturbing the current or future outcomes must leave the pre-retrieval features unchanged. For a known reference action verify that replay recovers the same paragraph ID, read-set update and support label.

## 4. Selectors and estimands

### 4.1 Folds and pooling

**Pool the three datasets within each model.** For each design and scope, fit each learned component on the combined development questions from HotpotQA, MuSiQue and 2Wiki. Share the coefficients across datasets. Give the datasets equal weight before filtering pairs. Evaluate each dataset separately and average the three estimates as in Section 4.4. The same fits are used in C1.

**Keep related examples together.** Create five outer folds within each dataset, then combine the corresponding folds across datasets. Group HotpotQA and 2Wiki by question and MuSiQue by shared-subquestion component. Include the dataset name in the group key. Use the same assignments for every arm, selector and model. All steps and candidate draws from a group stay together. Reserve the outer held-out predictions for the precision calculation.

### 4.2 Shared inputs

| Arm | Inputs |
|---|---|
| Random and greedy | Uniform choice within a pair, and the reference agent's single greedy query. Report their different generation costs |
| T + L | Candidate text features, the cross-fitted text score $s_T$ and the candidate's L values. Main reference |
| T + L + H | The same inputs plus one cross-fitted hidden-state score $s_H$. Main experimental arm |

Secondary arms are listed in Appendix B.

**Base predictors.** Fit the text predictor and the hidden-state probe on the same **greedy reference Search steps** from the fitting groups, using the immediate support label Y. Include misses and re-queries. Even for a first-step scope, fit them on all reference Search steps in the fitting groups. Give each dataset equal mass, then each question with a reference Search equal mass within its dataset, then each Search step equal mass within its question. Each predictor receives only its own pre-retrieval inputs.

The text predictor uses the OR1 text families, including TF–IDF, sentence embeddings and boosted trees. Its predicted logit is $s_T$. The hidden-state probe is an L2-regularised logistic regression on the concatenated mean and last-token action vectors at one layer. Its logit, applied to each candidate's own vectors, is $s_H$. The selector input vector $\phi$ contains the candidate text features (length and form, overlap with the question, thought and history), $s_T$, and L (mean, minimum and argument length). The H arm adds $s_H$ and nothing else.

**Tune base predictors on reference steps only.** Choose the text family, the probe layer and both base regularisation strengths by grouped out-of-fold AUROC on reference Search steps, the OR1 rule. Candidate labels play no part in these choices.

**Cross-fit every learned score.** Within an outer training partition, use inner grouped folds to generate the scores used to fit any second stage. Each score must come from a base learner that excluded the entire group of the row it scores. Learn vocabularies, feature transforms, scaling, layer selection, regularisation and calibration using only the fitting groups at each split. Never reuse scores from a global fit. To score an outer holdout, refit the base learners on the outer training partition and apply the second stage trained on its cross-fitted scores. Repeat this procedure on all development groups for the final test fit.

### 4.3 Two ways to learn the selector

Both selectors use the same base predictors, inputs $\phi$, folds and held-out candidates. They differ only in what the second stage learns from.

**Reference monitor (pointwise).** Fit a logistic regression with an intercept on $\phi$ for the greedy reference Search steps, with target Y and the step weights of the base predictors. Use cross-fitted $s_T$ and $s_H$ for these rows. Tune its regularisation by grouped out-of-fold AUROC on reference steps. Apply the fitted monitor unchanged to every valid candidate, and choose the candidate with the higher predicted probability within a pair. This is an OR1-style monitor fitted for OR2. It never sees a candidate label. It is trained on greedy actions and applied to sampled ones, and that shift is part of what this row measures. It makes no claim about the original OR1 checkpoints.

**Pairwise selector (primary).** For valid candidates A and B at the same prefix with different Y, fit an L2-regularised logistic regression without an intercept on $\phi(A)-\phi(B)$, with target 1 if A wins. Use both orientations with half weight each or an equivalent antisymmetric implementation. The H feature is $s_H(A)-s_H(B)$. Features shared by both candidates, including a dataset indicator, cancel in the difference and are omitted.

Let $N_d$ count training questions in dataset $d$ with at least one reference Search in scope. Let $h_q$ count those prefixes for question $q$, including fallbacks, and let $v_i$ count valid draws at prefix $i$. For $v_i\ge2$, assign each unordered pair the weight

$$
w_{qi}=\frac{1}{3N_d h_q\binom{v_i}{2}}.
$$

Compute these weights within each fitting partition **before** removing pairs with tied labels. Keep the relative weights of the remaining pairs. A common rescaling for optimisation must be documented with the regularisation convention. A prefix with fewer than two valid draws supplies no training pair. Labels and discordance flags are unavailable to the selector at prediction time.

**Tuning the pairwise stage.** Choose its L2 strength by within-state selection value on inner grouped folds, with the same grid and a deterministic tie rule for both arms. Record the grid, fitting order and tie rule before comparing designs. Log the numbers of informative prefixes and distinct groups in each training and validation fold by dataset and model. If a required pooled fit has no informative pairs, mark the design infeasible for that model. Never move related examples across folds to supply a label.

### 4.4 What one observation contributes

Use all eligible reference Search states by default. The first-step design uses only reference steps with t = 1 and action Search. Specify the scope once for all three models. The principal population consists of questions with at least one eligible state under that scope. Report the number excluded and a sensitivity including no-Search questions with zero policy difference.

Let $D_i$ be the indices of the valid draws among the six attempts and $v_i=|D_i|$. For $v_i\ge2$, define

$$
P_i=\{(j,k): j,k\in D_i,\ j<k\},\qquad |P_i|=\binom{v_i}{2}.
$$

For selector $m$, let $V_{mi}$ be the mean Y of the chosen candidate over $P_i$. Split a score tie equally. Repeated strings occupy separate draw indices. Four valid draws yield six pairs, even if two strings coincide. If $v_i<2$, every selector keeps the original greedy action. Include that prefix with the greedy outcome, zero paired difference and zero opportunity.

Q1 measures selection from a uniformly sampled pair of valid draws among six attempts, with the stated fallback. An agent allowed only two attempts can encounter a different fallback rate. Choosing the best of six would also define a different policy. Charge all six attempts in the generation budget.

Average prefix values within question, questions within dataset, and the three datasets equally within model. Keep the three model estimates separate. Denote this averaging operation by $\mathcal A$. The sole primary contrast is

$$
Q1_{\rm logprob}=\mathcal A(V_{T+L+H,i}-V_{T+L,i})
$$

for the pairwise selector. The same contrast for the reference monitor, $Q1_{\rm ref}$, is a control. Also report conditional results for $v_i\ge2$, candidate validity and duplication, same-document rates, selector disagreement, outcome-changing disagreements and the independent groups contributing to each quantity.

### 4.5 Opportunity, discrimination and ranking across questions

A **label disagreement** occurs when the two candidates differ in Y. A **selector disagreement** occurs when the two methods choose different candidates. Only the overlap of both can change Q1, apart from fractional ties.

Let $q_i$ be the proportion of label-discordant pairs at prefix i, or zero on fallback, and $q_A=\mathcal A(q_i)$. Let $a_m$ equal the weighted number of correct choices on discordant pairs divided by their weighted mass, using the same question and pair weights as Q1. For a fair random choice and any two selectors m and n,

$$
V_m-V_{\rm random}=q_A(a_m-1/2),\qquad V_m-V_n=q_A(a_m-a_n).
$$

Since $0\le a_m\le1$, no selector can exceed random choice by more than $q_A/2$, and $V_m-V_n\le q_A(1-a_n)$. Report $q_A/2$ beside every Q1 as the **opportunity ceiling**. When $q_A=0$, report the conditional accuracies as undefined. The unconditional difference is still defined. Do not multiply an unweighted mean of cell accuracies by a pooled disagreement rate.

**Selection shift: a ceiling that needs no outcomes.** For $v_i\ge2$, let $w_{ij}^{m}$ be the fraction of pairs in $P_i$ for which selector $m$ chooses draw $j$, splitting tied decisions equally, and let $c_{ij}=w_{ij}^{T+L+H}-w_{ij}^{T+L}$. Both weight vectors sum to one, so $\sum_j c_{ij}=0$. Define the selection shift

$$
\delta_i=\tfrac12\sum_{j\in D_i}|c_{ij}|,\qquad \Delta=\mathcal A(\delta_i),
$$

with $\delta_i=0$ on fallback. The positive coefficients at a prefix sum to $\delta_i$ and the negative ones to $-\delta_i$. For any outcome $X_{ij}\in[0,1]$, therefore, $|\sum_j c_{ij}X_{ij}|\le\delta_i$. The bound is attained when every draw with $c_{ij}>0$ succeeds and every other draw fails. Since the Q1 contrast at a prefix is $\sum_j c_{ij}Y_{ij}$ and the U1 contrast is $\sum_j c_{ij}U_{ij}$ (Section 6),

$$
|Q1|\le\Delta,\qquad |U1|\le\Delta.
$$

The same holds for exact match. $\delta_i$ is also at most the share of pairs at prefix $i$ on which the two selectors choose differently, with a tie against a decisive choice counting one half. Δ depends only on the selectors' choices. It needs no retrieval label, no rollout and no generation beyond the candidates already scored for A.

The same argument bounds the sampling error. Let $\delta_q$ be the mean of $\delta_i$ over the prefixes of question $q$, and let $S_g=\sum_{q\in g}\delta_q$ for a resampling group $g$ of Section 7.1. A group's contribution to the within-dataset sum lies within $\pm S_g$. The bootstrap standard error of Q1 or U1 for one model is therefore at most

$$
\sigma_\Delta=\Big(\sum_d\frac{1}{9n_d^2}\sum_{g\in d}S_g^2\Big)^{1/2},
$$

where $n_d$ counts the evaluation questions of dataset $d$ in the principal population. For MuSiQue this ignores the small variation in the denominator when components are resampled. Report $1.96\,\sigma_\Delta$ as a conservative half-width, and report Δ beside every Q1 and U1.

**Ranking across questions.** For the reference monitor only, report an across-question AUROC on the same held-out candidates. Within each dataset and step number, compare positive and negative valid candidates from different independent groups. Weight candidate $j$ at prefix $i$ of question $q$ by $\omega_j=1/(N_d h_q v_i)$ and each compared pair by $\omega_j\omega_k$, counting ties as one half. Pool the step numbers within a dataset by their pair mass, then average the datasets equally. Report coverage. The pairwise selector has no intercept and its scores are not comparable across questions, so this column is not reported for it.

**Title-route breakdown.** A lookup takes the title route when it returns a paragraph through the exact normalised title match. Split the discordant pairs by whether at least one of the two lookups took the title route. Report the share of discordant mass, $a_{T+L+H}-a_{T+L}$ and the contribution to Q1 in each part, for both selectors. The split uses retrieval results, so it is descriptive and no selector can use it. A gain concentrated in title-route pairs would indicate that H helps recognise arguments matching a pool title, which is specific to this retriever.

**Main table.** Report each model separately. Each entry is the change from adding H to T + L.

| Selector | Across-question AUROC | Choice accuracy when labels differ | Support hit rate on all states |
|---|---|---|---|
| Reference monitor | Descriptive | Descriptive | Control, $Q1_{\rm ref}$ |
| Pairwise selector | Not reported | Explanatory | **Primary, Q1** |

The columns answer different questions. Do not subtract them or read their difference as an effect of question difficulty.

## 5. Development decisions before registration

The pilot uses OR1 training questions only. Collection may begin before the OR1 repeat under the conditions in Section 8. Fitting and every comparison wait for the repeat. Start with Qwen2.5-7B to test the implementation. Evaluate all three models before choosing a design. A result from one model cannot establish feasibility for the others.

**Mask the effects during design selection.** Before the first training collection, date and save the smallest useful effects, the unconditional Q1 precision target and the decision rules in Section 8. The scoring routine may calculate signed contrasts internally. Use the same mask for the reference monitor and Appendix B. Reports and logs may show coverage, group counts, unsigned disagreement and concentration summaries, invalid replicate counts, interval half-widths and feasibility decisions. Withhold point estimates, interval endpoints, arm-specific performance, win/loss counts, signed diagnostics and per-group predictions from the design review. Keep tuning scores internal. Save the selected configuration, primary contrast, C1 budget and reasons for exclusions before releasing any effect estimates. Apply the same masking to the B1 fallback assessment.

1. **Screen candidates cheaply.** Measure valid prefix coverage, duplicate strings, same-document hits, label disagreement, the title-route share of discordant pairs and distinct question groups with at least one discordant pair. Measure all of these under A1. The OR1 estimate of 5.79% came from whole-step samples at t = 1 with ten draws. It is not an estimate for A1.
2. **Assess precision.** Use the primary pairwise selectors for the decision. From outer held-out predictions, simulate the planned test sizes with the paired resampling units in Section 7. For Q1 and separately for $a_{T+L+H}-a_{T+L}$, report half the distance between the 2.5th and 97.5th percentiles. Report the unsigned mass of outcome-changing disagreements and its concentration across groups. A degenerate distribution from zero observed changes cannot establish adequate precision.
3. **Apply the same feasibility criteria in each model.** Require at least 85% of prefixes with two valid candidates, at least 40 projected independent groups with a label disagreement across the three datasets, and a conditional interval half-width of at most 0.08. Require the unconditional Q1 half-width to meet the preselected precision target. A 4% disagreement rate cannot replace an independent-group count. These targets are design choices, not guarantees of statistical power.
4. **Use a fixed order.** Prefer A1 to A2. Within each design try all Search steps before the first-step-only restriction, and within each scope try 0.7 before 1.0. For each configuration consider the available question counts in increasing cost order. Choose the first configuration that passes for all three models. Do not use the sign, magnitude or significance of the estimated H gain to rank configurations. Log every configuration considered.
5. **Set the primary test.** If A1 passes, test selection with the current thought fixed. If only A2 passes, test alternative steps given the same history. If neither passes, designate B1 as the sole primary test, retain A as exploratory, omit C1 and record why. Check B1 precision separately. If B1 also lacks precision, revise the design before collecting new test data.
6. **Budget C1.** For each model, project Δ, $1.96\,\sigma_\Delta$ and the number of branches with $c_{ij}\ne0$ at the planned test size from the outer held-out choices of the two primary pairwise selectors. These quantities use no labels, so they may appear in the masked report. Use them to plan rollout capacity. The coverage decision is made later on the test candidates (Section 6).

Start with 400 new questions per dataset where feasible. Possible larger designs are 600/400/600 and 800/400/800 in the order HotpotQA, MuSiQue, 2Wiki. Respect the actual component inventory. Record the final counts and precision assumptions. Larger datasets do not receive larger weights in the primary estimate.

## 6. C1 · Continue from the query each selector chose

C1 runs only when A is the primary test. Otherwise state that final-answer benefits remain untested.

**Decide coverage from the selection shift.** After both primary selectors have scored every test candidate and before any C1 rollout, compute Δ, its paired bootstrap 95% interval (Section 7.1) and $1.96\,\sigma_\Delta$ for each model. These use only the selectors' choices, so the decision reveals no outcome. Let $\varepsilon_U$ be the smallest useful U1 effect saved before the pilot.

- If the upper endpoint of Δ is at least $\varepsilon_U$, run C1 in that model.
- If it is below $\varepsilon_U$, skip the rollouts for that model. Since $|U1|\le\Delta$ holds for every state, the U1 interval lies inside $(-\varepsilon_U,\varepsilon_U)$ at the same confidence. Report this as the C1 result for that model.

In both cases report Δ, its interval, $1.96\,\sigma_\Delta$ and the number of branches with $c_{ij}\ne0$. That number is the exact count of rollouts the mean difference requires.

Use the same valid pairs, fallback rule, question weights and two primary pairwise selectors as A. From the reference state, execute the selected action exactly once, update that branch's read set, show its observation and continue greedily with the original remaining step budget. Preserve the candidate's actual thought and action text.

**Use one continuation procedure.** Run every required branch through the same code, including a selected candidate that matches the greedy action. Never substitute the stored reference suffix. Fix the model and tokenizer revisions, device, precision, decoding and stopping rules, batch size, padding and batch construction. Cache only identical branch inputs. The key must cover the complete token history, selected action, observation, updated read set, remaining budget and execution settings. Equal paragraph IDs alone are insufficient.

**Check replay before collecting C1 outcomes.** On development states, replay a known greedy branch twice under the planned settings and compare generated token IDs, subsequent actions, retrieved IDs, stopping step and final answer. Compare the result with the original reference separately. Record mismatches and their causes. If identical runs of the same branch diverge, resolve the instability and repeat the check before collecting C1 outcomes. If only the original reference differs, retain the common rerun for both arms and document the discrepancy.

For the **paired mean F1 difference**, a shared choice or a fallback contributes zero. When choices differ, include both branches regardless of whether the immediate labels agree. With six valid draws there are 15 unordered pairs and at most six distinct candidate continuations per prefix.

Use the choice weights $w_{ij}^{m}$ and coefficients $c_{ij}$ of Section 4.5. Let $U_{ij}$ be the final token F1 after the intervention with draw $j$. Define the local contrast and its average by

$$
\Delta U_i=\sum_{j\in D_i}c_{ij}U_{ij},\qquad
U1=\mathcal A(\Delta U_i),
$$

with $\Delta U_i=0$ on fallback. For the mean difference alone, branches with $c_{ij}=0$ can be skipped. To count rescues and harms retain the outcomes for every pair on which choices differ and use the same tie-breaking randomness for both methods. Absolute final scores, full latency and comparisons to greedy require the relevant shared branches as well. Record which quantities the collected branches support.

If several prefixes come from one question, intervene once per replay from the original history, then average those local contrasts within the question. This estimates a single intervention at a sampled reference state. Applying the policy repeatedly along its own evolving trajectory would require a different experiment.

## 7. Inference and reporting

### 7.1 Inference

- Use a paired percentile bootstrap with 2,000 replicates and fixed base seed 0. Draw within each dataset, by question for HotpotQA and 2Wiki and by connected component for MuSiQue. Retain every nested prefix, candidate, selector and branch together. Share the draw indices across models. Recompute all denominators and contrasts on each draw. Do not bootstrap candidate pairs as independent observations.
- For the sole primary test, calculate a two-sided 95% interval for each model's equal-dataset estimate. The claim of a consistent positive effect requires a lower endpoint above zero **in all three models**. This is a conjunction. A positive nine-cell average or two passing models do not establish it. Treat individual cell comparisons as descriptive.
- Keep the reference monitor's results, conditional accuracies, the across-question AUROC, the title-route breakdown, U1 and Appendix B secondary. D1 is secondary when Q1 is primary. Report paired estimates and intervals without selecting successful cells. Report invalid replicate counts by statistic. If more than 1% of replicates are undefined, withhold the interval for that statistic and flag the precision limit. Undefined conditional accuracy does not invalidate an otherwise defined Q1.
- Save the smallest useful effect for Q1 and U1 in their own units before the first pilot comparison. A narrow interval wholly within the two-sided margin supports practical equivalence. A wide interval crossing zero is inconclusive. A flat final score does not establish recovery without direct evidence.
- For final answers, use the maximum normalised token F1 and exact match across accepted aliases. Score missing or invalid final answers as zero. Use exact match to define rescued and harmed questions. Report mean differences, rescue and harm counts or weighted rates, completion rate, steps, generated tokens, lookups, and mean and 95th-percentile end-to-end latency. Report when a quantity is unavailable. Equal candidate counts and lookup budgets do not establish equal runtime.
- Report the extra cost of generating candidates, replaying tokens, extracting H and L and fitting selectors. Distinguish one-time collection and training costs from per-request inference. Report the hardware, batch sizes and caching policy. Intervals condition on the fitted models and candidate draws unless the experiment explicitly repeats training or sampling.

### 7.2 Claims fixed before results

| Result | What the paper may claim |
|---|---|
| Q1 lower endpoint above zero in all three models | Adding H to text and log probabilities helps choose between two searches from the same state: with the current thought fixed (A1) or from the same history (A2). Report $q_A$, the opportunity ceiling and $a_{T+L+H}-a_{T+L}$ |
| Q1 lower endpoint above zero in one or two models only | The gain is observed in the named models and not confirmed in the others. No consistent effect is claimed |
| Q1 interval inside the practical margin in all three models | Adding H to this selector does not change the choice by a useful amount. If $q_A/2$ is itself below the margin, say instead that the setting leaves little room for any selector. That is a statement about candidate diversity, not about H |
| Q1 interval crosses zero and the margin | Inconclusive. Report the independent groups and the ceiling. Do not describe a positive AUROC gain beside an uncertain choice accuracy as a dissociation |
| Only the reference monitor's Q1 is positive | Report it as secondary. It does not replace the primary test |
| Only the pairwise Q1 is positive | Credit the trained selector. The gain required learning from alternatives at the same state |
| Gain concentrated in title-route pairs | Describe the gain as tied to this retriever's title rule |
| Q1 positive, U1 inconclusive | Report the retrieval gain and the uncertainty about answer quality. A small number of opportunities limits U1 precision, even with a useful selector. Report $1.96\,\sigma_\Delta$ beside the interval |
| C1 skipped because the upper endpoint of Δ is below $\varepsilon_U$ | The two selectors choose too similarly for this intervention to change mean final F1 by a useful amount. No rollouts were needed. This says nothing about the size of Q1 beyond the same bound |

## 8. Freeze record

The registered version must include a completed record or a link to its immutable manifest. Each open entry requires a measured value, a specific choice or a documented omission. Do not fill empirical entries from the earlier exploratory study.

| Item | Prespecified rule or default | Still required for registration |
|---|---|---|
| OR1 audit | Preserve blinded recoding and prior commitments. No training item is viewed before the repeat | Record completion and the wording justified for Y |
| Primary outcome | Q1_logprob from the pairwise selector, otherwise D1 by Section 5 | Chosen design, rejected configurations and reasons |
| Precision and margins | Measure both absolute Q1 and conditional accuracy | Before the first training collection, record the Q1 target half-width, the practical margins for Q1 and U1, the reporting mask and the decision order. Archive the masked report and decision date. Record B1 precision if it replaces A |
| Candidates | Six draws, fixed attempt count, greedy fallback | Design, temperature, step scope, exact prompt boundary, stop rules and seeds |
| Selectors | Pool within model. Base predictors and reference monitor tuned on reference steps. Pairwise stage tuned on within-state value | Group assignments, counts by fold and dataset, step weights, transforms, layer and regularisation grids, tuning order, ties and checkpoints |
| C1 | Run in each model unless the upper endpoint of Δ on the test candidates is below $\varepsilon_U$. One continuation procedure | $\varepsilon_U$, the projected rollout budget, then models covered, Δ with its interval and $\sigma_\Delta$, rollout count, quality and cost endpoints, batching, cache keys and replay check results |
| B1 | Keep all five I_title features for D1 | Indicator counts on the development subset and the I_full schema |
| Test manifest | Target 400 questions per dataset initially | Counts, component sizes, overlap report, split identifiers and checksums |
| Reproducibility | Hash all inputs before new test collection | Code revision, run configuration, environment, manifests, prompts, fitted artefacts, unit-test results and dated archive location |

**Order of work.** Keep the OR1 blind repeat independent. The planned repeat date is 17 December 2026, after at least five full days. The work before the test has two stages.

*Before the repeat.* Use synthetic inputs to check candidate isolation, token alignment, scoring and branch caching (Section 3.2). Run the real-weight preflight on synthetic token sequences for each model. Date and save the practical margins, the Q1 precision target, the seed and the decision rules. Training collection may then run. Nobody views a training item until the repeat is complete, because the audited steps come from OR1 training questions. This covers trajectories, queries, retrieved passages, automatic labels and debug output, from the new collection and from earlier OR1 runs. Only label-free aggregates may be viewed: progress and completion counts, checksum and resume checks, run times, memory use and error counts. Reproduce any failure with synthetic inputs. A failure that needs a training item waits for the repeat. Do not fit selectors, run the review or compute any statistic that uses labels.

*After the repeat.* Record the completion date and register the dated record. Then fit the selectors, run the masked review and document the design decision and C1 budget using the masked report. Complete the record and archive the agreed protocol before collecting new test trajectories. Verify completeness and file integrity before revealing test scores. Report all planned results and any deviations.

**Deferred work.** Backend switching (B2) and rewrite allocation after a first lookup (C2) are outside this study. FreshStack, a new model family, a separate Finish intervention and additional attempts at OR1 P2 or P3 are also outside this study. If an external validation is later added, distinguish direct transfer from training on four target domains and testing on a fifth.

## Appendix A · B1 index access

B1 is a secondary replication of the OR1 training diagnostic. It becomes the sole primary test only through Section 5. It uses the greedy reference trajectories collected for A, so it adds no generation.

The replication subset contains Search steps that returned a paragraph and were not re-queries. A re-query would have returned a previously read paragraph had the retriever not skipped it. This filter uses the search result. Apply it retrospectively for evaluation only. Fit on all training Search steps, then keep the fitted models fixed across subsets.

Let A denote AUROC calculated within step number and dataset, weighted by the number of positive–negative pairs at each step, then averaged equally across datasets within each model. All four arms use identical evaluation rows. Use the same out-of-fold logistic stacking procedure, including refitting the single-score T arm.

$$
D1=[A(T+H)-A(T)]-[A(T+I+H)-A(T+I)],\qquad R=A(T+I+H)-A(T+I).
$$

**Replication specification.** Use I_title for D1. Follow the [original training diagnostic](../scripts/or1_train_diagnostic_2026-12-12.py) ([archived output](../results/or1_train_diagnostic_2026-12-12.json)) with handcrafted features plus TF–IDF, the sixth stored layer, fixed base regularisation C = 1 and stack C = 10. Apply the frozen recipe trained on OR1 train to the new questions. Report all four absolute scores, D1 and R. Report stronger development-selected text and layer choices and the I_full extension separately.

- **I_title** includes the re-query flag, an indicator that the normalised title is empty, exact normalised title match, title–query token Jaccard similarity and the proportion of title tokens in the question.
- **I_full** adds the original BM25 top score and top-two gap, the returned item's raw score and rank, whether the exact-title rule applied, and whether the retriever skipped a read hit. Compute raw ranks before title overrides and read filtering. Freeze missing-value indicators, ties and any training-only normalisation. Count additional scoring time when the original call would have returned early.

Keep all five I_title features when fitting on all training Search steps. The re-query flag is zero by construction on the replication subset. In the [OR1 training check](../results/or2_rc1_verification.json), none of the 7,652 eligible steps had an empty normalised title, so only the three matching features varied on those rows. Check and report the two indicator counts again on the new subset without changing the fitted models.

Report Brier loss, a calibration plot with a fixed binning rule, all Search steps, first-step Search and a within-question diagnostic. Report the contributing questions and pairs for every restricted estimate.

A positive D1 means that H added less AUROC under the specified metadata condition. It does not establish that H internally simulates retrieval. An upper confidence limit for R below 0.01 rules out a positive gain of at least 0.01 at that confidence level. A claim of practical equivalence requires the entire interval inside the prespecified two-sided margin.

## Appendix B · Secondary analyses for Module A

All are masked during the pilot like the primary contrast and remain secondary regardless of their results.

- **Text only.** $Q1_{\rm text}=\mathcal A(V_{T+H,i}-V_{T,i})$ with L removed from both arms, for both selectors.
- **Layer-zero control.** Replace $s_H$ with the same probe fitted on layer-zero embeddings, $s_{E_0}$.
- **Vector H.** In the pooled pairwise fit, replace $s_H$ with the mean and last-token vectors from the same layer, with L2 regularisation.
- **Per-dataset fits.** Fit the full pipeline separately for each dataset, including its base predictors. Each fit gives its single dataset unit weight. Flag any fit that lacks informative training pairs and report its coverage.
- **Pair weights.** Replace the pair count in the denominator of $w_{qi}$ by the number of discordant pairs at each informative prefix.

A null primary result limits the claim to the scalar readout and this training budget.

## Appendix C · Feasibility evidence

| Risk | Evidence or limitation | What it changes |
|---|---|---|
| Holding the thought fixed may leave almost no useful alternatives | In the earlier **whole-step** pilot, random pairs disagreed on support with probability 5.79% when averaged over first-step prefixes. Qwen3 averaged 2.47% across datasets and 1.36% on 2Wiki. A1 has not been measured | Determines whether A1, A2 or D1 can support the primary claim |
| A pointwise predictor may learn question difficulty more readily than action quality | An additive difficulty term shared by candidates cancels from their score difference. Pairwise training emphasises contrasts but discards tied labels and can suffer from small samples | Motivates the reference-monitor row. No requirement that pairwise training win |

The [training diagnostics](../results/or1_paired_feasibility_2026-12-12.json) and [reproduction script](../scripts/or1_paired_feasibility_2026-12-12.py) are exploratory. They use a shared prefix before the current thought. The previous data do not establish the performance of a six-draw fixed-thought selector.

**A concrete low-diversity case.** Under the earlier whole-step design, Qwen3 on 2Wiki had 400 first-step prefixes with ten valid Search draws each. Only 14 prefixes contained both a hit and a miss. The 245 discordant pairs out of 18,000 possible pairs yield 1.36%. Selecting six draws from those same ten could retain at most those 14 informative prefixes. This illustrates why a pilot must count independent groups in addition to pair frequency. It is not a forecast for fresh draws or for A1.

**Practical interpretation of the group count.** Suppose 40 independent, equally weighted discordant cases each contribute −1, 0 or +1 to the difference in conditional accuracy. If selectors differ in 20% of these cases and have zero mean difference, a normal approximation gives a 95% half-width of about $1.96\sqrt{0.2/40}=0.139$. The same approximation would need about 121 cases for a half-width of 0.08. These are illustrations, not sample-size requirements. Use the grouped pilot in Section 5 for the actual design.

**Implementation notes.** The [OR1 text feature builder](../agentconf/openmethods.py) and [context builder](../agentconf/textbase.py) assume chronological rows. Passing sibling candidates as sequential rows can expose one candidate's observation to another. Build each candidate from the common past. The [OR1 replay code](../agentconf/model.py) tokenises a complete string. For A1 retain the original sampled token sequence and verify the boundary at the opening bracket.

**Synthetic checks on 12 December 2026.** With two fictional candidates at the same step, the second candidate inherited the first observation when the rows were fed straight to the old feature builders. Reversing the order removed it. In a separate check on 13 deliberately varied strings, re-encoding the joined text changed the end of the shared prefix for five strings with each of the cached Qwen2.5 and Llama tokenizers. The Qwen3 tokenizer was unavailable locally. The example demonstrates a possible boundary error. Its frequency in real queries remains unknown. Repeat both checks on the OR2 implementation for all three models before collection.

**Reproducing the archived checks.** The [verification script](../scripts/or2_rc1_verification.py) and [archived results](../results/or2_rc1_verification.json) retain the exact strings, prefix, tokenizer revisions and hashes, and the B1 training counts under `b1_train`. The [pair-share script](../scripts/or2_auroc_pair_share_2026-12-12.py) and [its output](../results/or2_auroc_pair_share_2026-12-12.json) give the counts in Section 1 and read only OR1 training labels. Run from the repository root with the OR1 training shards and cached tokenizers available locally. The archived JSON files retain the hashes of the original scripts. Reproductions use the relocated scripts and can differ in file hashes.

```powershell
.\.venv\Scripts\python.exe -B .\scripts\or2_rc1_verification.py --tokens-only
```

```powershell
.\.venv\Scripts\python.exe -B .\scripts\or2_auroc_pair_share_2026-12-12.py
```

These checks do not supply the development measurements required by Section 8.
