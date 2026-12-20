# OR2 pre-pilot checks · 12 December 2026

Historical measurements. See the [13 December revision checks](or2_revision_check.md)
for the updated scaling, reference AUROC and singleton replay path.

[RC4 protocol](../protocols/open_retrieval_v2.md) at da439ed, repository base 3bdc236.
These runs use synthetic inputs, with a separate metadata-only capacity calculation.
The blind repeat remains pending. No annotation comparisons, real OR2 pilot, new test
trajectories, design selection, margin setting or final registration took place.

**Test status.** All 20 OR2 tests and 50 existing open-retrieval regression tests
passed across two overlapping runs. The regression run included the first 18 OR2
tests. The complete OR2 run also checked arm-swap masking and inventory exclusions.

## What the controls show

When H was constant within question, the pointwise monitor's reference-step AUROC
increased from 0.607 to 0.770 and the pairwise selector made exactly the same choices.
A useful candidate-level signal produced a different pattern. Repetition reduced
the opportunities to exploit that signal.

| Mechanism imposed on H | Reference AUROC TL → TLH | Discordant pair mass | Selection shift Δ | Pairwise Q1 in percentage points | Bootstrap 95% interval in points |
|---|---|---:|---:|---:|---:|
| Independent noise | 0.607 → 0.605 | 40.24% | 0.81% | −0.04 | [−0.13, 0.05] |
| Shared question difficulty | 0.607 → 0.770 | 40.24% | 0.00% | 0.00 | [0, 0] |
| Candidate quality | 0.607 → 0.755 | 40.24% | 31.27% | +7.98 | [7.22, 8.76] |
| Candidate quality with five copies of one draw | 0.607 → 0.755 | 11.67% | 10.40% | +2.50 | [1.94, 3.10] |

[Simulation output](or2_synthetic_selector.json) and [generator](../scripts/36_or2_synthetic.py).
The simulations share the same seed and latent outcome mechanism. There are three
fictional datasets of 400 questions each, 1,809 prefixes in total, one reference
and six attempt slots per prefix. Invalid attempts consume slots. Each fit uses five
outer folds and three inner folds. The synthetic T and H learners each use a scalar
input and fixed C = 1. The second stage searches C in order 0.1, 1, 10, breaking
ties in that order. The optimizer receives weights rescaled to unit mean within fit.
The primary selector fits both orientations with half weight and no intercept.
The monitor fits reference steps with an intercept. AUROC here uses reference steps,
distinct from the protocol's secondary across-question candidate AUROC.

Intervals condition on these synthetic predictions. The all-zero row demonstrates
cancellation. It cannot establish precision in a real pilot. The signed output in
this script is for synthetic controls only. The unsigned summary in
[metrics.py](../agentconf/or2/metrics.py) is tested for invariance to swapping arms.

## Resampling and sparse effects

The [Monte Carlo run](or2_synthetic_bootstrap.json) covers 360 null cells and six
nonzero-effect cells, with 200 independent datasets and 2,000 paired bootstrap
replicates per cell and dataset. The grid varies questions per dataset (400, 600,
800), eligible-prefix fraction (70%, 85%, 95%, 100%), discordance among eligible
pairs (1%, 2%, 5%, 10%, 20%), selector reversal on mixed prefixes (10%, 30%, 60%),
and group size (singletons or a mix of singletons and fives in the middle dataset).
These are stress conditions. Several exceed the available MuSiQue inventory.
The [simulator](../scripts/37_or2_bootstrap.py) uses a simplified two-block ranking
model with perfect within-group dependence. It compresses the bootstrap into counts
and recomputes each resampled denominator.

- Mean null coverage was 95.04% and mean two-sided false positive rate was 4.96%.
  Coverage averaged 95.53% with singleton groups and 94.55% with uneven groups.
- With 400 questions per dataset, 70% eligibility, 1% discordance and 10% reversal,
  53 of 200 uneven-group runs had no outcome-changing disagreements. The corresponding
  singleton count was 42. Always flag these degenerate runs.
- In a nonzero-effect case with 400 questions per dataset, 85% eligibility,
  1% discordance, 30% reversal and uneven groups, coverage was 89% (178/200).
  A single cell has Monte Carlo standard error of about 1.5 points near 95% coverage.
  The fixed-denominator sigma approximation does not account for all random
  denominator variation. Keep the grouped percentile intervals and group counts.

## Token and model checks

With each of the pinned [Qwen2.5](or2_synthetic_tokens_qwen2.5-7b.json),
[Llama](or2_synthetic_tokens_llama3.1-8b.json) and [Qwen3](or2_synthetic_tokens_qwen3-8b.json)
tokenizers, joined-string encoding altered the shared prefix on the same 5 of 13
deliberately varied strings. These examples do not estimate a population frequency.
All 78 A1/A2 cases aligned successfully using stored IDs. If a greedy token crosses
the opening bracket, the shared text is encoded once and the conversion recorded.
The action span includes the entire token intersecting the closing bracket. Display
text stops at that bracket. The argument span excludes boundary whitespace and uses
whole overlapping tokens. The log probability of token j comes from position j − 1.

| Model | Max absolute difference in log-probability summaries vs full forward | Single vs six, relative L2 for H | Single vs six, absolute error for L | Peak allocated GPU memory | Input tokens/s |
|---|---:|---:|---:|---:|---:|
| [Qwen2.5-7B](or2_synthetic_replay_qwen2.5-7b.json) | 4.65 × 10⁻⁷ | 3.46% | 0.1714 | 6.85 GiB | 131 |
| [Llama-3.1-8B](or2_synthetic_replay_llama3.1-8b.json) | 3.73 × 10⁻⁹ | 1.59% | 0.0219 | 6.88 GiB | 82 |

Both models used BF16, the RTX 4070 Ti and CPU offload. Inputs were scripted token
sequences. A single warm batch contained six short examples totaling 100 unpadded
tokens. Times exclude loading and generation. Do not extrapolate to server throughput.
On both models, H matched the all-logits forward on the first draw with identical
masking. Single-draw repeats and reversing the batch were identical. Comparing that
draw alone to a padded batch changed H and L. The local engineering thresholds
(0.05 relative L2 and 0.25 absolute log probability) are provisional. Fix batch
construction and masking on the target machine and repeat the checks there.
Qwen3 weights were left for the server.

## Candidate independence and C1

The [candidate checks](../tests/test_or2_candidates.py) replay the visible history
separately per candidate and isolate read sets. [Replay tests](../tests/test_or2_replay.py)
verify offsets and sampling on a tiny random model. The [metric tests](../tests/test_or2_metrics.py)
enumerate all 64 validity masks and check the Δ bounds, ties, fallback, weighting,
group integrity and held-out label perturbations. [Branch checks](../tests/test_or2_branches.py)
use a scripted continuation. In a six-draw example, two nonzero coefficients recover
the same mean final-F1 change as all six branches (1/15), even with identical
immediate labels. The real greedy repeat and original-suffix comparison are pending.

## Inventory

[Counts and component sizes](or2_inventory.json) use the pinned OR1 datasets and
selection code. The audit reuses the mapping eligibility filter and split metadata,
including historical sources and reserves. It retains the OR1 TF–IDF universe.
No questions were run through a model and no OR2 question IDs were frozen.

| Dataset | Before text similarity screening | Near duplicates removed | Available |
|---|---:|---:|---:|
| HotpotQA | 4,605 | 0 | 4,605 |
| MuSiQue | 447 | 2 | 445 |
| 2Wiki | 1,226 | 212 | 1,014 |

The full MuSiQue development split had 2,417 questions. Removing 280 components
touching OR1 test and applying the other filters left **263 components** among
445 available questions, with up to eight questions per component.
[Inventory tests](../tests/test_or2_inventory.py) check transitive links through
filtered questions. Overlap with the three earlier 500-question gold-title samples
is unknown because their ID lists were not located.

## Reproduction

Run from the repository root. Local versions were Python 3.10.10, NumPy 1.26.4,
SciPy 1.15.3, scikit-learn 1.7.2, PyTorch 2.6.0+cu124, Transformers 4.57.6 and
tokenizers 0.22.2. Use the project Python environment and local pinned HF snapshots.
The scripts write their own development JSON files in results/.

```sh
python -m pytest -q tests/test_or2_candidates.py tests/test_or2_replay.py tests/test_or2_metrics.py tests/test_or2_branches.py tests/test_or2_inventory.py
python -m pytest -q tests/test_open_retrieval.py tests/test_open_methods.py tests/test_open_collect.py tests/test_open_score.py tests/test_open_query.py
python scripts/35_or2_replay.py
python scripts/35_or2_replay.py --weights --models qwen2.5-7b --offload-gib 7
python scripts/35_or2_replay.py --weights --models llama3.1-8b --offload-gib 7
python scripts/36_or2_synthetic.py
python scripts/37_or2_bootstrap.py
python scripts/38_or2_inventory.py
```

On a server with all pinned weights and enough GPU memory, run the synthetic check
without CPU offload. Point --hub to the local directory containing models--* folders
if it differs from .cache/huggingface/hub.

```sh
python scripts/35_or2_replay.py --weights --models qwen3-8b qwen2.5-7b llama3.1-8b
```

Before any pilot, complete the independent blind repeat and date the margins,
precision targets and decision rules. Integrate the full OR1 text-family and layer
search, verify the actual planned batching and masks, and complete the remaining
RC4 checks. Before test collection, archive the final design, manifest and hashes.
