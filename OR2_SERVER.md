# OR2 pilot on one Linux GPU

[Protocol RC4](protocols/open_retrieval_v2.md) governs the run. Before independent repeat
coding, Amendment 1 allows the synthetic checks, the real-weight preflight and training
collection. Fitting and review wait for the repeat. No command here collects OR2 test data.
The preparation scripts do not connect to a server or download any models.

## Before the repeat

Extract the bundle into a fresh directory. From inside `or2-pilot/`, verify
the files, use a Python 3.10 environment with CUDA PyTorch 2.6.0 and install
the remaining packages if needed. Keep the bundle separate from OR1 results.

```bash
sha256sum -c SHA256SUMS
python -m pip install -r configs/or2/requirements-server.txt
OMP_NUM_THREADS=1 python -m pytest -q tests
bash scripts/run_or2_pilot.sh dry-run
```

The launcher defaults to the synthetic dry run. It honors `PYTHON`,
`HF_HUB_CACHE` and `OR2_ROOT`. The default snapshot directory is
`.cache/huggingface/hub`. Use the existing server cache, with pinned
`models--ORG--NAME/snapshots/REVISION/` directories. The launcher forces offline
mode. A missing model fails locally. All commands write below `runs/or2/` by
default. A single writer should own each model, design and temperature folder.

| Snapshot | Required revision |
|---|---|
| Qwen/Qwen2.5-7B-Instruct | a09a35458c702b33eeacc393d103063234e8bc28 |
| meta-llama/Llama-3.1-8B-Instruct | 0e9e39f249a16976918f6564b8830bc894c89659 |
| Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |
| sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |

With these snapshots present, run the following on the target GPU. Each model
uses a fresh process. The first two commands use invented examples and the pinned
sentence encoder. They run the full regularization grids on a tiny random
two-layer model, with scripted greedy and alternative continuations.

```bash
bash scripts/run_or2_pilot.sh dry-run --design A1 --minilm --full-grid
bash scripts/run_or2_pilot.sh dry-run --design A2 --minilm --full-grid
bash scripts/run_or2_pilot.sh preflight --weights --models qwen3-8b qwen2.5-7b llama3.1-8b
```

The real-weight preflight uses only synthetic token sequences. Inspect
`preflight/or2_synthetic_replay_*.json` under the run root. Fix the software,
hardware, masks and batch construction before real collection. Reference and
valid alternative draws each use a separate forward pass with batch size one
and an explicit attention mask. The gate checks direct logits, repeated
inference and reversed order at 1e-5. A padded batch of six is measured
separately as a stress test. The collection path never uses it. No quantization
or CPU offload is allowed for this run. Old batch-mode preflights cannot be reused.

## Training collection before the repeat

Before the first collection, fill `margins_declared_brisbane`, the practical Q1
and U1 margins and the Q1 half-width target in a dated copy of
[the template](configs/or2/pilot_record.example.json). Leave both repeat and
registration dates `null`. Dates use YYYY-MM-DD and margins use fractions. Keep
the copy with the archive. Each collection binds to these fields and the seed.
Changing any of them later stops collection, fitting and review. The program
never reads annotation files.

Make the pinned OR1 dataset files available at the relative paths in
[questions_v1.json](manifests/open_retrieval/questions_v1.json). For a separate
bundle, the existing OR1 data directory can be mounted at `data/`.
The collector checks the manifest, dataset files and paragraph pool hashes.
It creates fresh greedy trajectories for the 400 OR1 training IDs per dataset
because old decoded transcripts cannot recover the original generated IDs.

Start with Qwen2.5-7B, A1, temperature 0.7. Set `RECORD` to the dated copy.
Then collect A1 at 0.7 for the other two models. A later configuration is
needed only if the review asks for it. Collecting one early is allowed and does
not change the review order.

```bash
bash scripts/run_or2_pilot.sh collect --record "$RECORD" --model qwen2.5-7b --design A1 --temperature 0.7
```

Until the repeat is complete, view only label-free aggregates: the console
progress counts, completion and checksum checks, run times, memory use and
errors. Do not open the question files under `train/`, print queries, passages
or labels, or open earlier OR1 training runs. The audited steps come from these
questions. Reproduce a failure with the synthetic dry run. A failure that needs
a training item waits for the repeat.

## Only after the blind repeat and prior registration

The earliest planned date is 17 December 2026 in Brisbane, at least five full
days after the first coding. Complete the blind repeat independently. Then add
the actual completion and registration dates to the same record before fitting.
The program validates the declaration. It cannot verify a human annotation
event. The following are **post-repeat commands**.

```bash
bash scripts/run_or2_pilot.sh fit --record "$RECORD" --model qwen2.5-7b --design A1 --temperature 0.7
bash scripts/run_or2_pilot.sh review --record "$RECORD"
```

Repeat the same collect and fit commands for the remaining model keys requested
by `train/decision.json`. Run review after each set. One collection supports both
all-step and first-step analyses. Review checks A1 then A2, all steps then first
within each design, 0.7 then 1.0 within scope, then question counts in increasing
cost order. An incomplete earlier configuration blocks a later choice. If A
fails throughout, the output calls for a separate B1 precision assessment.
This tool does not choose B1 automatically, run C1, or authorize test collection.

Resume an interrupted collection with the identical command. Completed questions
have a SHA-256 sidecar and a run key. Missing sidecars trigger regeneration of
that question. A different configuration, changed code or corrupted completed
file stops the run. Use a separate output root for changed settings. Keep raw
checkpoints private. They contain token sequences and training outcomes. Use
only `masked.json` and `decision.json` for design review.

## What the fit does

- Derive five outer folds per dataset on the complete training frame. Reuse
  the remaining fold buckets for inner validation, grouped score cross-fitting
  and within-fit base selection. Each learned score excludes its entire target
  group. Use all reference Search steps to fit bases even for first-step scope.
- Fit OR1 handcrafted, TF–IDF, MiniLM and boosted-tree text families, and a
  logistic probe for each nonzero stored layer. Each hidden vector concatenates
  unit-normalized mean and last representations, then uses training centering
  and row normalization. Select on reference out-of-fold AUROC only. Use the
  OR1 C grids in openmethods.py and second-stage C in [0.1, 1, 10]. Ties use
  the first listed family, layer or C. Weights have unit mean within each fit.
- Train the reference monitor on greedy actions and the pairwise selector on
  discordant pairs. Keep tied-label pairs in the original weight denominator.
  Tune the monitor by reference AUROC and the pairwise selector by within-state
  choice value. The two arms share folds, inputs and tuning order except for H.
- At each split, standardize each second-stage column on the fitting partition.
  For the monitor use weighted greedy references. For pairs divide each
  prefix's mass equally among valid slots at prefixes with at least two valid
  draws before label filtering. Use the same transform for both orientations
  and held-out inputs. Constant columns have divisor one. All base and monitor
  tuning compares mean within-dataset AUROC, with each question contributing
  one unit divided evenly among its Search steps in that dataset.
- An empty greedy Search executes the original no-match observation and
  remains a reference miss. Keep its full-action H and L, set argument mean,
  minimum and length to zero and record the empty flag. It still gets six
  attempts. An empty sampled argument is ineligible and consumes one attempt.
- Compute unsigned disagreement and concentration diagnostics. Project 2,000
  paired bootstrap draws per target size by scaling the number of training
  groups to target question counts under the empirical training size distribution.
  Include no-Search questions in the resampling frame with zero eligible mass.
  Recompute denominators in each draw. The projected group and branch counts
  are expectations. Check the component-size assumption against final inventory.
  A zero-change case cannot pass. No Q1 estimate, signed contrast, interval
  endpoints, prediction rows or tuning scores go into the review files.
- The screen in `masked.json` counts prefixes per dataset and the A1 prefixes
  re-encoded because a greedy token crossed the opening bracket (`converted`).
  Read the rate as `converted / prefixes`. It uses no labels.

## High-dimensional secondary fit

The optional benchmark runs only the pairwise second stage on simulated data.
Run each width in a fresh process to make the peak working-set measurements
comparable. The reported peak excludes loading the original model and other
layers. Windows additionally needs psutil for the peak measurement.

```bash
python scripts/44_or2_vector_benchmark.py --width 7168 --out runs/or2/synthetic/vector_7168.json
python scripts/44_or2_vector_benchmark.py --width 8192 --out runs/or2/synthetic/vector_8192.json
```

The vector arm standardizes the raw mean and last coordinates in blocks of
256 columns, preserving the same fold weights and L2 objective. Only newly
constructed second-stage matrices are modified in place.

## After the pilot

The [registration, B1, test collection, C1 and scoring guide](OR2_CONFIRM.md)
lists the required historical metadata, controls and commands. Keep the
complete pilot decision history with the selected training checkpoints.
Use a fresh preflight for this collection schema. The earlier 13-column
index checkpoints and preflights cannot be relabeled as the 11-column schema.
