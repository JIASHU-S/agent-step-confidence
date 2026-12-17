# OR2 registration record

This file fills in the entries of [Section 8 of RC4](open_retrieval_v2.md#8-freeze-record) as they are completed.
RC4 itself stays unchanged because the dated declarations bind to its hash.

**Registered 18 December 2026 (Brisbane).** The [final Section 8 record](open_retrieval_v2_registration_2026-12-18.md)
and [frozen manifest](../manifests/open_retrieval/or2_freeze.2026-12-18.json) fix the sole primary test as pairwise
Q1 under A1, all Search steps, temperature 0.7 and 400 new questions per dataset. Registration preceded evaluation.

## Pre-pilot record

[pilot_record.2026-12-17.json](../configs/or2/pilot_record.2026-12-17.json) adds the repeat and registration dates to
the [declaration of 14 December](../configs/or2/pilot_record.2026-12-14.json). All other fields are identical, so the
training collection made under that declaration remains bound to it.

| Field | Value |
|---|---|
| Smallest useful effect, Q1 | 0.01 |
| Smallest useful effect, U1 | 0.01 F1 |
| Target half-width, unconditional Q1 95% interval | 0.005 |
| Seed | 0 |
| Margins declared | 14 December 2026, before the first training collection |
| OR1 blind repeat completed | 17 December 2026 |
| Pre-pilot record registered | 17 December 2026 |

## OR1 audit

**Completion.** The author finished the 243 first-pass codes on 12 December and the 50 repeat codes on 17 December, at
least five full days later. The author confirmed having seen no training item and no other annotator's codes before the
repeat. The sheets were hashed and recorded before scoring. Sections 11–13 of the
[OR1 results record](open_retrieval_v1_results.md) give the hashes, all registered figures and the author's notes.

**Findings that bear on Y.**

- Among distractor steps, the author's first pass coded 4/29 (HotpotQA), 2/30 (MuSiQue) and 2/30 (2Wiki) as useful or
  partly useful. No dataset reached the registered 20% threshold. The upper ends of all three intervals exceed it.
- On Search steps, agreement on useful or partly useful versus unhelpful was low. Cohen's kappa was 0.387 between the
  author's two passes (25 steps) and 0.193 between the first pass and the second annotator (34 steps).
- The LLM annotator reached a kappa of 0.341 against the first pass on the same split. This is below the registered 0.6,
  so its large-sample rates are not used.

**Wording for Y.** Y keeps its RC4 definition: one if the returned paragraph is in the dataset's support set, zero
otherwise. The paper calls Y = 1 "retrieves a paragraph the dataset lists as supporting", or "support hit" for short. It
calls Y = 0 "not listed as supporting". It does not describe Y as useful, helpful or correct retrieval, and it does not
describe Y = 0 as a useless search. The audit is reported as agreement on a stratified OR1 training sample. It does not
validate or recalibrate Y on OR2 candidates. Failing to reach the 20% threshold is not presented as evidence that the
automatic label is reliable.

## Final decision and verification

On 17 December the [masked pilot](../results/or2_r4_checks/masked_A1_07_2026-12-17/README.md) passed at the first
configuration and size for all three models. The final sample contains 245 MuSiQue components. None touches OR1 test.
The recovered gold-title checks overlap 26 HotpotQA, 79 MuSiQue and 13 2Wiki questions. The
[dated declaration](../configs/or2/registration.2026-12-18.json) and
[overlap audit](../results/or2_r4_checks/registration_2026-12-18/selection_audit.json) supersede the original R4
selector's hard-coded missing-list fields. The question order and component map are unchanged.

The frozen manifest's LF SHA-256 is `944cc90851675f0521e0c3a211cdc9ad5d98089f76c49872d580f5bfc2fc2eb7`.
Use the [verification instructions](../results/or2_r4_checks/registration_2026-12-18/README.md) with the original
training checkpoints before evaluation. Record subsequent C1 decisions and measured outcomes separately.
