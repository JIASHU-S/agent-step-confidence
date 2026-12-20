# OR2 revision checks · 13 December 2026

All interventions and evaluation examples below are synthetic. The protocol
remains at [RC4](../protocols/open_retrieval_v2.md). No human labels were
opened, no margins were chosen and no pilot or evaluation trajectories were
collected. The pending blind repeat and Section 8 registration still apply.

## Reproduction against the previous archive

The original bundle was verified by SHA-256 and extracted into a temporary
directory. Its modules were imported there, independently of the edited checkout.
Original SHA-256 `5582e6a2338881050a198d765450a58e8d68a980f4cfcf9cce28fcce24c33dae`.

| Check | Evidence in the previous archive | Current behavior |
|---|---|---|
| Empty reference | Injecting a first-step `Search[]` into the fixture raised `ValueError: a reference Search is required` in A1 and A2 | A miss with the usual no-match observation, six attempts and unchanged read set. Empty sampled draws remain invalid |
| Stage-two units | Raw φ entered both L2 fits. Multiplying the first feature by 100 changed 17/100 pair decisions and 18/100 monitor signs in a two-feature stress test | Fit a weighted column transform inside each fitting split and reuse it on held-out rows |
| Reference selection | The base and monitor grids used pooled AUROC. With 20, 2 and 2 rows, two scorers ranked 0.833 vs 0.653 pooled and 0.333 vs 0.833 by dataset mean | Equal mean of dataset AUROCs. Each question has equal mass within a dataset |
| Replay | Two Search states produced forward sizes 1, 5, 1, 5 in both designs | One pass per reference and per valid candidate. Padded replay is a separate diagnostic |

The scale experiment used NumPy default_rng(12), 16 standard normal training
rows, 100 evaluation rows and labels from the sign of the training row sum.
Both L2 fits used C = 0.1 with the original intercept and orientation conventions.
The AUROC example alternated labels. One scorer was perfect on the largest
dataset and reversed the other two. The second tied on the largest and was
perfect on the others. These examples test invariance. They do not estimate
effect sizes on real agents.

The zeros used for empty-argument L summaries, training-only weighted scaling
and the macro AUROC formula are explicit implementation conventions. RC4 fixes
access, fold isolation and weighting but does not specify every transform.
See [the runner guide](../OR2_SERVER.md) for the exact rules.

## Synthetic replay and inference

| Local BF16 model | Singleton repeat and reorder drift | Padded batch maximum relative H difference | Padded batch maximum absolute L difference |
|---|---:|---:|---:|
| [Qwen2.5-7B](or2_single/or2_synthetic_replay_qwen2.5-7b.json) | 0 | 0.034609 | 0.171357 |
| [Llama-3.1-8B](or2_single/or2_synthetic_replay_llama3.1-8b.json) | 0 | 0.016892 | 0.025063 |

Both local runs used CPU offload with a 7 GiB GPU limit. The direct-logit
checks passed at 1e-5. The batch differences do not establish a direction of
bias. The three target models still need independent full-GPU BF16 preflights
on the collection host. Qwen3 weights were not run locally.

The [updated simulation](or2_single/or2_synthetic_selector.json) uses the new
scaling and AUROC rules. With H shared within question, reference AUROC went
from 0.6064 to 0.7706 while pairwise Q1 was exactly zero. This is the
designed negative control. With planted candidate signal, Q1 was 0.0798,
falling to 0.0249 with duplicate draws.

Local regression testing passed all 92 selected tests in the OR2 and
open-retrieval collection, methods, query, retrieval and scoring suites.
Each A1 and A2 full-grid rehearsal used MiniLM, 36 invented questions,
66 Search states and both step scopes. The CLI integration test uses three
copies of one fictional dataset and a reduced grid. It checks the masked
B1 report, stale prediction rejection, joint scoring, calibration output and
duplicate-run protection. Separate synthetic tests exercise required C1
continuations, missing outcomes and divergence between repeats.

[Confirmation guide](../OR2_CONFIRM.md) · [Regression tests](../tests/test_or2_revisions.py) · [Scoring tests](../tests/test_or2_confirm.py)

## Offline archive

- File `or2-pilot-2026-12-13-r2.tar.gz`
- SHA-256 `a386e1e4a6dd241882d6c6589d7dc4a7dd0e419e01e3d8c921cf0d708c36a713`
- Execution source hash `01e32068111412a523edd2b2b344fef7148e9138dcecc5610cf3ef8a9c7a4eae`

After extraction into a clean temporary directory, all 48 file hashes and
the source hash matched. All 41 packaged tests, the quick synthetic run and
26 token-alignment cases per pinned tokenizer passed. The inventory-only
test and the existing OR1 suites run in the checkout.
