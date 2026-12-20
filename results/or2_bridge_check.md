# OR2 registration and checkpoint tests · 13 December 2026

These checks used invented question pools, synthetic feature matrices and
temporary run directories. No real evaluation sample was selected or
registered. No review labels or model-generated evaluation trajectories
were used. The [RC4 protocol](../protocols/open_retrieval_v2.md) is unchanged.

## What was verified

- A comment added to B1 in a temporary copy of the previous runner changed
  the collection key and made the original checkpoint fail validation.
  The [new regression](../tests/test_or2_bridge.py) edits analysis files
  individually and verifies that training keys stay fixed. A replay edit
  must still invalidate the collection. A registered analysis remains tied
  to its own code digest.
- An exact title, a repeated query and a miss exposed the two repeated
  indicator columns. The 11-column schema retains both indicators once
  and uses the new missing-return position for replication eligibility.
- [The integration test](../tests/test_or2_confirm.py) builds three temporary
  training collections, reads a synthetic masked decision and exercises
  scripts 42, 43 and 41. It includes a wrong registration digest, a forged
  component map, no-overwrite registration, interrupted collection,
  interrupted C1, an unchanged resume, modified predictions and joint scoring.
  The fake GPU and date are confined to the test. The three model keys use
  one fictional fixture. No real server throughput or effect is inferred.
- C1 uses the same nonzero coefficients and paired bootstrap draws for F1
  and EM. Assigning EM to the positive coefficients in a synthetic test
  attains the selection-shift bound. Branch wall times include cache hits.
  Uncached summaries are reported separately. Neither estimates whole-request
  latency. Rescue and harm counts require more than the sparse branch set.
- The local test run passed 97 tests, including 50 existing open-retrieval
  regression tests. Both MiniLM full-grid rehearsals used 36 invented
  questions, 66 Search prefixes and both step scopes.

## Vector-pair resource check

Each fresh process used a single CPU thread, 400 questions per dataset,
two Search prefixes per question and six valid draws per prefix. One fifth
of prefixes had exactly one positive draw. The benchmark used the stored
mean and last vector width plus 20 scalar columns. Each run included all five
grouped folds and C values 0.1, 1 and 10. The measured time starts after
creating the synthetic input array and includes scaling, pair construction,
fitting and prediction. The memory metric is the peak process working set.

| Vector width | Original time | Blocked time | Original peak | Blocked peak | Max iterations |
|---|---:|---:|---:|---:|---:|
| 7,168 | [15.94 s](or2_single/vector_7168.json) | [15.27 s](or2_single/vector_block_7168.json) | 3,392 MiB | 1,711 MiB | 38 |
| 8,192 | [17.32 s](or2_single/vector_8192.json) | [16.77 s](or2_single/vector_block_8192.json) | 3,857 MiB | 1,941 MiB | 36 |

All fits converged without warnings. The iteration counts matched in each
before/after comparison. The implementation retains the raw per-coordinate
definition of vector H, the training weights and the regularization grid.
It standardizes in blocks of 256 columns in the freshly constructed stage
matrices. The [benchmark](../scripts/44_or2_vector_benchmark.py) covers a
single selected layer. Full prediction also stores training and target
hidden states, text embeddings and cross-fitted scores. Real pair density
and feature correlations can change runtime and memory.

## Offline bundle

This section describes the original R3 build, now archived as
`or2-archive/or2-pilot-2026-12-13-r3-c77c4d64.tar.gz`. See the
[updated R3 checks](or2_r3_checks/README.md) for the current release.

[Commands and external inputs](../OR2_CONFIRM.md) · [Server setup](../OR2_SERVER.md)

The extracted archive matched all 60 file digests and the checkout analysis
hash. All 47 packaged tests and both MiniLM full-grid rehearsals passed in
the clean directory. Each of the three pinned tokenizers passed 26 alignment
cases. Both production entry points rejected the blank record before opening
the selection input files or writing output. Target-GPU weight checks and
real measurements remain pending.

- File `or2-pilot-2026-12-13-r3.tar.gz`
- Archive SHA-256 `c77c4d64b5b89396e6a1d6e25c9bca8644b02f62451fcb3b0fa88b9742ab52d8`
- Collection SHA-256 `c3e3d6566d628034ce0c8bc84f7733f01b281f858a7d45bb68628b987c07166f`
- Analysis SHA-256 `8c16cabe0a4cb39156de31422020ac387a71d7db76150296bcc37f82893e3fa7`
