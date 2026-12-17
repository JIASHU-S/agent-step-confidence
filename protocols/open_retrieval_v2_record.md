# OR2 registration record

This file fills in the entries of [Section 8 of RC4](open_retrieval_v2.md#8-freeze-record) as they are completed.
RC4 itself stays unchanged because the dated declarations bind to its hash.

**Status, 17 December 2026 (Brisbane).** The OR1 blind repeat is complete. The pre-pilot record is dated, so selector
fitting and the masked review may start. Final registration is still pending, and no OR2 test trajectory may be
collected before it.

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

## Still open before final registration

Design and rejected configurations, precision at the planned sizes, candidate and selector settings, the C1 budget, B1
counts, the test manifest and the reproducibility hashes. These follow the masked review.
