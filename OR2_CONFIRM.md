# OR2 confirmation on existing checkpoints

[RC4](protocols/open_retrieval_v2.md) governs registration. [Pilot setup](OR2_SERVER.md)
describes the training checkpoint format and pinned cache. The three stages
below use separate commands. Before repeat coding and registration, use only
the synthetic checks and the training collection in the pilot guide. No command
infers completion of the human audit.

## Development only

After independent repeat coding and the dated pre-pilot record, run B1 on each
model's complete training collection when its masked precision is needed.
Use the same RECORD, root and hub as the pilot. The default root is
`runs/or2`. The default hub is `.cache/huggingface/hub`. Both paths can be
set explicitly with `--root` and `--hub`.

```bash
python scripts/41_or2_confirm.py b1-pilot --record "$RECORD" --model qwen2.5-7b --design A1 --temperature 0.7
```

`b1-masked.json` contains counts and the D1 interval half-width under
the observed development group sizes, using five outer and three inner
grouped folds. It omits directional results. Document the precision decision
for the proposed evaluation sizes separately. A D1 primary requires failure of
A under Section 5 and an accepted B1 precision assessment.

## Registration and the test manifest

Finish the masked pilot and run the pilot review. The freezer reads
`train/decision.json`, reconstructs it from the saved masked reports,
verifies the training collection keys and checks every training question.
For Q1 it takes the first passing configuration and sample sizes from the
pilot. An incomplete earlier configuration stops registration. If A fails
throughout, B1 requires a separate decision and all three matching masked
precision reports.

Provide the original pinned data directory and the metadata used by the
[OR1 loader](scripts/26_open_questions.py). In a standalone bundle, mount or
copy these from the same checkout, preserving their relative paths. They are
excluded from the code archive except for the pinned OR1 question manifest.

- `manifests/submission_v2/p0/dataset_verification.json`
- `manifests/heldout_v1/heldout_manifest.json`
- `manifests/source_swap/data.json`
- `results/qwen7b/meta.json` and `results/llama8b/meta.json`
- Local files named in these manifests and in `manifests/open_retrieval/questions_v1.json`

Prepare a dated copy of [the registration declaration](configs/or2/registration.example.json).
Set `registered` to true only for the agreed Section 8 decision, set
`date_brisbane` to its actual date, and identify the full Section 8 record
in `archive`. Leave `b1` null for Q1. For a D1 primary, provide
`b1.precision_accepted`, the chosen `b1.config` array in design, scope,
temperature order and `b1.questions` in HotpotQA, MuSiQue, 2Wiki order.
The declaration represents the human decision. Its contents cannot establish
that the independent annotation, archival or repository push actually took place.

With RECORD pointing to the pre-pilot record, REGISTRATION to this declaration
and FREEZE to a new output path, run the freezer from the repository root.

```bash
python scripts/42_or2_freeze.py --record "$RECORD" --registration "$REGISTRATION" --out "$FREEZE"
python scripts/42_or2_freeze.py --record "$RECORD" --out "$FREEZE" --verify
```

The frozen sample uses the same selector as the inventory. It rebuilds the
historical 900 and 800 HotpotQA exclusions, TriviaQA references, old 2Wiki
sources and all OR1 splits including source reserves. It builds MuSiQue
components over the entire official development split before dropping any
record. A component touching OR1 test is excluded. In dataset priority order,
only selected questions block later datasets. Exact normalized duplicates
and cosine similarity at least 0.8 are rejected, followed by a second check
of the selected rows. A shortfall stops the run. Historical title-check
overlap is recorded as unknown when the original IDs are unavailable.

The output is published atomically without replacement. Archive the file and
its printed LF-normalized SHA-256 with the agreed protocol before any test
generation. Use the independently archived value as FREEZE_SHA256.
Verification reconstructs the actual question IDs, order and component map.
For a new working directory, restore the complete training checkpoints and
masked decision history in their original locations.

### What each digest protects

- `collection.json.source` in both splits is the collection hash. It covers
  generation, retrieval, prompts, token replay, feature generation and storage.
  A change to the training or scoring code alone preserves every question key.
- The masked reports separately record a pilot code hash and the hashes of
  their training inputs. Changed training logic requires refitting the affected
  reports. The underlying compatible trajectories remain reusable.
- FREEZE stores `collection_source`, the full analysis hash in `source`,
  the record and decision digests, training keys, individual model input
  digests, question IDs and component map. The full lock covers training,
  B1, C1, scoring, selection, registration and collection entry points.
  Changes after registration require the archived checkout or a documented
  new registration. No command rewrites an old trajectory key.

## Registered evaluation collection

Use the same target GPU, BF16 stack, repository-relative data and pinned
model cache as training. Use the current preflight from that machine. The
collector checks the registered digest, reproduces selection and verifies
the chosen model's training bundle before loading its weights.

```bash
python scripts/43_or2_collect_test.py --record "$RECORD" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" --model "$MODEL"
```

Run once per model. The output is `evaluation/MODEL/collection.json`
with split `test` and the LF-normalized FREEZE digest as `questions`.
Each question, including one without a Search, gets a checkpoint and a
SHA-256 sidecar. Repeat an interrupted command with identical inputs.
A completed but damaged question stops the run. Collection stops once
predictions for that model have been sealed.

## Prediction, continuation and scoring

Run the first two commands separately for each of qwen2.5-7b, llama3.1-8b and
qwen3-8b. Keep one writer per model and keep all raw files private.
Use the original hardware and pinned revisions for C1. Run the third command
once after all required branches exist.

```bash
python scripts/41_or2_confirm.py predict --record "$RECORD" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" --model "$MODEL"
python scripts/41_or2_confirm.py c1 --record "$RECORD" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" --model "$MODEL"
python scripts/41_or2_confirm.py score --record "$RECORD" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256"
```

- **predict** refits on development, zeros evaluation labels and withholds
  current title-route outcomes. Only B1 uses returned reference metadata.
  It saves the predictions privately and writes the label-free Δ decision
  in `confirmation/MODEL/coverage.json`. The text-only, full-action L, layer
  zero, vector H, discordant-weight and separate dataset fits are secondary.
  An infeasible separate fit is recorded in `missing_fits`.
- **c1** rechecks Δ before any continuation. D1 or a Q1 model with upper
  endpoint below εU skips C1. Otherwise, in each development dataset, every
  reference Search with a recorded greedy suffix in the first five questions
  that have one runs twice before any evaluation rollout. This covers later
  steps and longer histories as well as step one. Divergence stops execution.
  A stable discrepancy with the original requires a documented cause via
  `--discrepancy`. `branches.json` lists each check with its question and step. All nonzero choice coefficients use the common greedy
  continuation with the remaining step budget, even for immediate label ties.
  A prefix-local cache reuses only identical branch inputs. This sparse
  schedule estimates paired mean F1 and EM differences on the same draws.
  Complete questions are atomically stored in `confirmation/MODEL/c1/`.
  Rerun the identical command after interruption. The development replay
  checks are repeated before resuming any missing evaluation work. The
  prediction key and outcome checksum must match for each completed
  question. The final `branches.json` indexes the verified question files.
- **score** checks sealed input and prediction hashes, coverage, repeat checks
  and required branch outcomes. It writes `confirmation/results.json` and
  B1 calibration SVGs. One set of 2,000 seed-0 question/component draws is
  reconstructed identically for all models. More than 1% invalid draws
  suppresses an interval. Consistent positivity requires all three primary
  lower endpoints above zero. Results are conditional on the fitted models
  and candidate draws. C1 reports U1, U1_em and their paired intervals.
  The branch timer covers reconstruction, lookup and continuation. Mean and
  P95 are reported both across all draws including cache hits and for
  uncached executions. Sparse continuations cannot establish full request
  latency, absolute final scores or rescue and harm counts.

## B1 fields

The primary controls use all five I_title features in the archived order.
The additional I_full columns are the raw BM25 top score, top-two gap,
returned raw score, returned raw rank, missing-return indicator and
missing-runner-up indicator. The exact-title and skipped-read flags are
already present in I_title. The complete index block has 11 columns.
Ranks start at one with paragraph ID breaking ties. Missing scores, gaps and
ranks use zero with an explicit indicator. Only the additional columns are
standardized inside the stack's training set. All Search steps enter fitting. The replication subset retains
returned, non-re-query steps after fitting.

T, TH, TI and TIH are the four title-control arms. TF and TFH replace the title
control with I_full. D1 is (TH − T) − (TIH − TI), and R is TIH − TI. The fixed
version uses the sixth stored layer, base C = 1 and stack C = 10, with a refit
for T as well. A second report uses development-selected logits. Calibration
uses ten equal-width bins of probability, with 1 included in the last bin.
Empty bins have count zero and no plotted point.
