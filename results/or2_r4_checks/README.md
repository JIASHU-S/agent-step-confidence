# R4 server bundle · 14 December 2026

**Local checks passed. Target GPU preflight is pending.** This release
implements Amendment 1 of [RC4](../../protocols/open_retrieval_v2.md). Training
collection may run before the OR1 blind repeat. Fitting, review and
registration still wait for it. The design, estimands and decision rules are
unchanged.

| Item | SHA-256 |
|---|---|
| or2-pilot-2026-12-14-r4.tar.gz | `f134d13e61817c060f072c93454d118bd23afe956cf71d02bd765adfb87d1f6a` |
| Protocol (LF) | `25f5d36b8183f1401d5ea8076b158511659e26fdc05df49667e4a4431c886c83` |
| Collection | `c3e3d6566d628034ce0c8bc84f7733f01b281f858a7d45bb68628b987c07166f` |
| Pilot | `c504e197710fa4170c3e6686bb9acd15f7f8c789664bbca191802bebe8495f70` |
| Full analysis | `0b5207316180c89c08532e93291fae9c41c6263f348f08c5f48db7e42d417ad7` |

The collection hash is unchanged from R3. A target-GPU preflight made with the
R3 bundle therefore remains valid for collection. The pilot and analysis
hashes change. No pilot report exists yet, so nothing needs refitting.

## What changed

- The record template gains `margins_declared_brisbane`. `collect` validates
  only the dated declaration: protocol digest, margins, Q1 half-width target,
  seed and decision rules. The repeat and registration dates may stay `null`.
  The declaration date must fall between 14 December 2026 and the run date.
- A collection binds to that declaration, not to the full record. Adding the
  repeat and registration dates later leaves its key unchanged. Changing a
  margin, the target or the seed stops collection, fitting, review,
  registration and test collection.
- `fit`, `review`, registration and every later step still require the full
  record: repeat on or after 17 December 2026, repeat ≤ registration ≤ run
  date, and margins declared no later than registration.
- Twelve files differ from R3: `agentconf/or2/plan.py`, `review.py`,
  `registration.py`, `scripts/39_or2_pilot.py`, `41_or2_confirm.py`,
  `43_or2_collect_test.py`, the record template, the protocol, both guides and
  `tests/test_or2_pilot.py` and `test_or2_confirm.py`. Every other packaged
  file is byte-identical to R3.

## Evidence

- Two builds produced identical bytes. The extracted archive matched all 60
  digests in SHA256SUMS. The launcher has mode 0755.
- All 199 repository tests passed. The independent extraction passed all 50
  packaged tests, 49 from R3 plus one new test. The new test checks that
  `collect` accepts a record without the repeat dates, that `fit` and `review`
  refuse it, and that the collection key survives the later dates but not a
  changed margin.

## Before the repeat on the server

Fill a dated copy of the template, leaving both repeat and registration dates
`null`. Run the preflight if it has not passed on the target GPU, then
`collect` A1 at 0.7 for the three models. View only label-free aggregates:
progress counts, completion and checksum checks, run times, memory and errors.
Do not open question files under `train/` or earlier OR1 training runs until
the repeat is complete.
