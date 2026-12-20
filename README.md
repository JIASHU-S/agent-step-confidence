# Hidden-state monitors for multi-step retrieval agents

This repository holds two studies of one question: can a monitor that reads an LLM agent's hidden states tell
when a step goes wrong, beyond what the visible text already shows? Both studies use the agent, feature and probe
code in `agentconf/`. Each confirmatory analysis was committed and pushed before the data it scores were collected
or scored. The [registration record](#registration-record) lists those commits.

| | Study 1: step-level confidence | Study 2: open retrieval (OR1, OR2) |
| --- | --- | --- |
| Question | Which confidence signal best detects a wrong agent step, and are step errors coupled? | OR1: do hidden states improve step-error detection over a strong text baseline when the agent writes its own queries? OR2: can they help the agent choose between two candidate queries? |
| Setting | ReAct agent on HotpotQA; each question's 10 offline paragraphs, titles visible | Open retrieval without visible candidates; HotpotQA, MuSiQue and 2WikiMultihopQA |
| Models | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct | the same two and Qwen3-8B |
| Protocols | [source swap](protocols/source_swap_v1.md), [MC1](protocols/main_confirmation_v1.md), [label audit](protocols/label_audit_v1.md), [P0 reproduction](protocols/p0_reproduction.md) | [OR1](protocols/open_retrieval_v1.md), [OR1 results](protocols/open_retrieval_v1_results.md), [OR2 RC4](protocols/open_retrieval_v2.md), [OR2 record](protocols/open_retrieval_v2_record.md), [OR2 registration](protocols/open_retrieval_v2_registration_2026-12-18.md) |
| Scripts | `scripts/01`–`25`, `30`, `run_experiment.py` | `scripts/26`–`29`, `31`–`46`, `scripts/or1_*`, `scripts/or2_*`, `run_open_pilot.sh`, `run_or2_pilot.sh` |
| Results | `results/qwen7b*`, `results/llama8b*`, `results/main_confirmation.json`, `results/source_swap_confirmation.json`, `results/posthoc_*.json`, `results/submission_v2/` | `results/open_retrieval_confirmation.json`, `audit/or1_v1/`, `results/or1_*`, `results/or2_*` |
| Guide | [Study 1](#study-1-step-level-confidence) below | [Study 2](#study-2-open-retrieval-or1-or2) below |

Paper drafts are not kept in this repository. `paper/` holds the Study 1 report.

## Registration record

| Commit | Date | Record |
| --- | --- | --- |
| [`1529f72`](https://github.com/JIASHU-S/agent-step-confidence/commit/1529f72) | 2026-11-24 | Study 1 source-swap protocol and held-out confirmation pipeline |
| [`0bd4232`](https://github.com/JIASHU-S/agent-step-confidence/commit/0bd4232) | 2026-11-24 | Study 1 source-swap results on the 600 held-out questions |
| [`201a471`](https://github.com/JIASHU-S/agent-step-confidence/commit/201a471) | 2026-12-07 | Study 1 MC1 v1.1 frozen inputs |
| [`4d1a866`](https://github.com/JIASHU-S/agent-step-confidence/commit/4d1a866) | 2026-12-07 | Study 1 MC1 v1.1 results |
| [`1562434`](https://github.com/JIASHU-S/agent-step-confidence/commit/1562434) | 2026-12-09 | OR1 protocol v1 frozen with its analysis code, before any test trajectory |
| [`17ae10f`](https://github.com/JIASHU-S/agent-step-confidence/commit/17ae10f) | 2026-12-11 | OR1 test results |
| [`74e0a48`](https://github.com/JIASHU-S/agent-step-confidence/commit/74e0a48), [`9b2de7b`](https://github.com/JIASHU-S/agent-step-confidence/commit/9b2de7b) | 2026-12-11 | Second and LLM annotators registered for the OR1 label audit |
| [`da439ed`](https://github.com/JIASHU-S/agent-step-confidence/commit/da439ed) | 2026-12-12 | OR2 RC4 design frozen, before the training pilot and test collection |
| [`d86f9f1`](https://github.com/JIASHU-S/agent-step-confidence/commit/d86f9f1) | 2026-12-14 | OR2 Amendment 1 and pilot margins dated, before training collection |
| [`59d84d2`](https://github.com/JIASHU-S/agent-step-confidence/commit/59d84d2) | 2026-12-17 | OR1 blind repeat and audit results; OR2 pre-pilot record |
| [`9d334cc`](https://github.com/JIASHU-S/agent-step-confidence/commit/9d334cc) | 2026-12-18 | OR2 registered before evaluation collection: frozen sample, masked development decision, analysis code |

Dates are commit dates. The protocols give the exact order of freezing, collection and scoring.

## Study 2: open retrieval (OR1, OR2)

Study 2 moves from the visible-candidate setting of Study 1 to open retrieval, where the agent writes its own search
queries. It does not change or replace the Study 1 records; the two stages differ in questions, prompts, document
pools, retrieval rules and probes, so their numbers are not compared directly.

- **OR1** asks whether hidden-state probes improve step-error detection over a strong text baseline (RQ-A), how they
  compare with multi-sample consistency (RQ-B), and whether a query-writing source task transfers better than an
  answer source (RQ-C). It covers three models and three datasets with 600 test questions each. The [protocol](protocols/open_retrieval_v1.md) was frozen before
  collection; the [results record](protocols/open_retrieval_v1_results.md) documents the single scoring run, and
  `audit/or1_v1/` holds the label audit with its second, repeat and LLM annotations.
- **OR2** asks whether a hidden-state score helps the agent choose between two candidate queries for the same step.
  [RC4](protocols/open_retrieval_v2.md) fixes the design, estimands and decision rules; the
  [registration](protocols/open_retrieval_v2_registration_2026-12-18.md) fixes the sole primary test (pairwise Q1
  under A1, all Search steps, temperature 0.7) and 400 new questions per dataset. The evaluation scores are not yet
  in this repository.

| Where | What |
| --- | --- |
| `agentconf/open*.py`, `agentconf/sources.py`, `agentconf/textbase.py` | open-retrieval agent, corpus and query handling, text baselines |
| `agentconf/or2/` | OR2 candidates, replay, selectors, branch rollouts (C1), registration and scoring |
| `manifests/open_retrieval/` | question manifests and frozen inputs for OR1 and OR2 |
| `configs/or2/` | dated pilot and registration declarations |
| [`OR2_SERVER.md`](OR2_SERVER.md), [`OR2_BEFORE_REPEAT.md`](OR2_BEFORE_REPEAT.md), [`OR2_CONFIRM.md`](OR2_CONFIRM.md) | how the OR2 pilot, training collection and confirmation were run |
| `ops/or2_eval/`, `ops/or2_predict/`, `ops/or2_c1/` | operating supplements for the registered `9d334cc` release; they leave registered files unchanged |
| `results/or2_*` | pre-registration checks, synthetic checks, preflight and inventory |

## Study 1: step-level confidence

*Where does an agent go wrong? Step-level confidence from internal states*

A small study of confidence in multi-step LLM agents. A ReAct agent answers HotpotQA questions by searching the 10
offline paragraphs each question comes with. Every step gets an automatic correctness label and four confidence
signals, and three questions are asked:

- **RQ1** Which signal best detects a wrong step: a linear probe on hidden states, token log-probability, sampling
  consistency, or the model's verbalized confidence?
- **RQ2** Does a probe trained on single-step QA (TriviaQA) transfer to agent steps, and how much does a little
  recalibration recover?
- **RQ3** Are step errors coupled? A Bayesian model with a previous-error term (M1) is compared with an
  independent-steps model (M0) by PSIS-LOO (ΔELPD / SE). Trajectory confidence then marginalises the unknown
  previous error with a forward recursion, and drives a "hand off to a person" policy.

### Step labels (no judge model)

| action | correct when |
| --- | --- |
| `Search[q]` | it returns a supporting paragraph the agent has not retrieved before |
| `Finish[a]` | token F1 with the gold answer ≥ 0.5 |
| unparsable | never |

Sampling consistency treats two searches as the same action when they return the same paragraph.
TriviaQA `rc.nocontext` contains repeated rows for the same question. Source-domain sampling keeps the first
row for each `question_id`, then shuffles the unique questions with the configured seed and selects 2000.

### Setup

```bash
pip install -r requirements.txt
python -m pytest -q tests/   # tiny random models, no downloads
```

#### Windows / PowerShell

Use an isolated environment with a CUDA wheel for the RTX 4070 Ti:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "transformers==4.57.6" "numpy==1.26.4" "pymc==5.25.1" hf_xet
.\scripts\python_local.ps1 -m pytest -q tests/
.\scripts\python_local.ps1 scripts/01_run_agent.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/smoke --n-train 5 --n-test 5 --no-4bit
```

`scripts/python_local.ps1` uses `.venv` and keeps Hugging Face, Matplotlib, ArviZ and PyTensor caches in `.cache/`.
Use it in place of `python` in the commands below. Without a C++ compiler, PyMC falls back to its slower Python
backend. The launcher checks `F:\Anaconda\envs\pytensor-compiler\Library\bin` for a conda-forge `gxx`
compiler and adds it to `PATH` for that run. Set `PYTENSOR_COMPILER_BIN` to the compiler's `Library\bin`
directory if it is installed elsewhere. This does not change the system-wide `PATH`.

The recorded experiment environment is included in [`reproducibility/environment.json`](reproducibility/environment.json).
For the pinned Windows / Python 3.10 / CUDA 12.4 environment, install the archived dependency versions instead of
the unpinned requirements above:

```powershell
.\.venv\Scripts\python.exe -m pip install -r reproducibility/requirements-lock.txt
```

This lock file records the original Windows GPU environment; other platforms may need different PyTorch wheels.
It pins packages, but model and dataset revisions are not pinned. Exact regenerated values may therefore vary.

#### Complete workflow

To run all eight stages in order with the formal settings:

```powershell
.\scripts\python_local.ps1 -u scripts/run_experiment.py --run runs/qwen7b

# Llama-3.1-8B-Instruct, with the same formal settings
.\scripts\python_local.ps1 -u scripts/run_experiment.py --run runs/llama8b --model meta-llama/Llama-3.1-8B-Instruct
```

For Llama, use a Hugging Face account with access to the model and authenticate with `hf auth login` first.

The runner collects 600 train + 300 test Agent episodes, collects 2000 TriviaQA answers, then runs signals,
trajectory analysis, figures, robustness checks (06), pre-action replay (07) and pre-action analysis (08).
Stage logs are in `runs/qwen7b/logs/`; `pipeline_state.json` records the active
stage and process IDs. Each launch archives source files and runtime versions under `attempts/`.
For a newest-first view, open `runs/qwen7b/logs/latest.log`; it refreshes every two seconds as new lines arrive
and follows the active stage. The original stage logs retain chronological order.
Any failed stage stops the pipeline. Relaunching the same command resumes collection and replay, and reruns
analysis stages. Replay checkpoints are saved atomically per episode; missing or damaged files are recomputed.

For a background run, create an empty `runs/qwen7b/pause.request` file to pause it. The worker is stopped and its
current uncommitted question is recomputed on resume. The runner removes this request on explicit relaunch.
Keep the computer awake while the experiment runs; the runner does not change system power settings.

### Run (RTX 4070 Ti 12 GB, Qwen2.5-7B-Instruct in 4-bit)

```bash
# 0. smoke test with a small model (~5 min)
python scripts/01_run_agent.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/smoke --n-train 5 --n-test 5 --no-4bit

# 1. agent episodes: 600 train + 300 test questions. Resumable; roughly 6-10 h.
python scripts/01_run_agent.py --model Qwen/Qwen2.5-7B-Instruct --out runs/qwen7b

# 2. TriviaQA source domain for RQ2 (~1 h)
python scripts/02_trivia_features.py --model Qwen/Qwen2.5-7B-Instruct --out runs/qwen7b --n 2000

# 3. RQ1 + RQ2 (CPU, minutes)
python scripts/03_step_signals.py --run runs/qwen7b

# 4. RQ3 (CPU, a few minutes of NUTS sampling)
python scripts/04_trajectory.py --run runs/qwen7b --signal probe

# 5. figures
python scripts/05_figures.py --run runs/qwen7b

# 6. step-position control, after 06-08 (CPU, minutes; not part of run_experiment.py)
python scripts/09_position_control.py --run runs/qwen7b

# 7. exploratory: TriviaQA transfer by error type, probe directions, INLP removal (CPU, ~minutes; after 03 and 16)
python scripts/18_transfer_decomposition.py --run runs/qwen7b

# 8. source-swap sources (GPU; protocols/source_swap_v1.md). Weight check first, then 50-item pilots per source
python scripts/19_source_features.py --run runs/qwen7b --verify-agent 10
python scripts/19_source_features.py --run runs/qwen7b --source trivia_react --role pilot --n 50
python scripts/19_source_features.py --run runs/qwen7b --source wiki_search --role pilot --n 50 --wiki <2wiki dev.parquet>
# main data (protocol v1.1 section 8; pin --revision as in manifests/source_swap/data.json)
python scripts/19_source_features.py --run runs/qwen7b --source trivia_react --role main --n 2000 --revision <rev>
python scripts/19_source_features.py --run runs/qwen7b --source wiki_search_qa --role main --n 4000 --wiki <2wiki dev.parquet> --revision <rev>

# 9. source-swap analysis: H1', H2', format effect (CPU, under a minute)
python scripts/20_source_swap.py --run runs/qwen7b
# Development result on the legacy test split. Use step 10 for the held-out confirmation.
python scripts/20_source_swap.py --run runs/qwen7b --readout upper
```

#### 10. HotpotQA confirmation

Both models run on the same 600 final questions, one trajectory per model and question. The existing sources supply
the probes. Both read-out rules, all intervals and the joint decision use those same trajectories. Report the
outcome at 600 questions, including inconclusive estimates. MuSiQue belongs to a separate cross-dataset study.

Run from the repository root in PowerShell. Continue to the next command after the preceding one succeeds.

```powershell
.\scripts\python_local.ps1 scripts/21_select_heldout.py --verify
.\scripts\python_local.ps1 scripts/22_confirm_source_swap.py --freeze
$env:AGENTCONF_SAMPLE_BATCH_SIZE = "1"
.\scripts\python_local.ps1 scripts/01_run_agent.py --model Qwen/Qwen2.5-7B-Instruct --out runs/qwen7b-final --ids-file manifests/heldout_v1/heldout_manifest.json --splits final --revision a09a35458c702b33eeacc393d103063234e8bc28
.\scripts\python_local.ps1 scripts/01_run_agent.py --model meta-llama/Llama-3.1-8B-Instruct --out runs/llama8b-final --ids-file manifests/heldout_v1/heldout_manifest.json --splits final --revision 0e9e39f249a16976918f6564b8830bc894c89659
.\scripts\python_local.ps1 scripts/22_confirm_source_swap.py
```

#### 11. Main-results confirmation (RQ1–RQ3 on the held-out final split)

Protocol: [`protocols/main_confirmation_v1.md`](protocols/main_confirmation_v1.md). Probes and baselines are fitted once
on the legacy training split, with the read-outs reported in the paper, and scored once on the same 600 final
questions. The script checks that re-selecting the read-outs on the training split reproduces the frozen ones.

```powershell
# label-free pre-action replay of the final trajectories (GPU)
.\scripts\python_local.ps1 scripts/07_preaction_features.py --run runs/qwen7b-final
.\scripts\python_local.ps1 scripts/07_preaction_features.py --run runs/llama8b-final
# check the text baselines on the development test split (no held-out data), then freeze and score once (CPU)
.\scripts\python_local.ps1 scripts/23_confirm_main.py --dev-check
.\scripts\python_local.ps1 scripts/23_confirm_main.py --freeze
.\scripts\python_local.ps1 scripts/23_confirm_main.py
```

Output: `results/main_confirmation.json` (pre-registered flags and the paper framing) and
`runs/<m>-final/results/main_confirmation_model.json` (every estimate, per model).

#### 12. Manual audit of the step labels

Protocol: [`protocols/label_audit_v1.md`](protocols/label_audit_v1.md); annotator instructions:
[`protocols/label_audit_guidelines.md`](protocols/label_audit_guidelines.md). The sample is drawn once from the
development runs: about 330 steps (stratified by label, F1 band and repeats) and 40 complete episodes, blinded to
model and automatic label.

```powershell
.\scripts\python_local.ps1 scripts/24_label_audit.py sample --runs runs/qwen7b runs/llama8b --out audit/label_audit_v1
.\scripts\python_local.ps1 scripts/24_label_audit.py score --out audit/label_audit_v1 --annotator A=audit/label_audit_v1/A --annotator B=audit/label_audit_v1/B
```

#### 13. Exploratory: a stronger text baseline (development data only)

Written after the MC1 text baselines were fixed and not part of that protocol. It adds features from the document
titles listed in the prompt and from paragraphs already read, and tries boosted trees. It fits on the development
training split and scores the development test split; the held-out questions are not used.

```powershell
.\scripts\python_local.ps1 scripts/25_strong_text_baseline.py --run runs/qwen7b
.\scripts\python_local.ps1 scripts/25_strong_text_baseline.py --run runs/llama8b
```

Needs the HotpotQA parquet file (`scripts/14_p0_datasets.py --download`). Step-correctness AUROC on the development
test split, with 95% question-bootstrap intervals for the differences:

| | Qwen | Llama |
|---|---|---|
| Text baseline selected in MC1 (TF-IDF) | 0.752 | 0.752 |
| Stronger text baseline (boosted trees) | 0.827 | 0.857 |
| Action probe | 0.835 | 0.878 |
| Probe − stronger text | +0.007 [−0.020, 0.032] | +0.022 [−0.004, 0.046] |
| Text + probe − text | +0.027 [0.012, 0.041] | +0.035 [0.019, 0.051] |
| Text + probe − text + consistency | +0.009 [−0.007, 0.026] | +0.016 [−0.000, 0.032] |

The probe's lead over text in MC1 (P2) therefore holds for the registered baselines, but depends on their strength.
The probe still adds to the stronger text baseline. Its gain over adding sampling consistency instead is small, and
both intervals include zero. The features were designed on development data, so these numbers are not a confirmation.
Full output: `results/<model>/strong_text_baseline.json`. Section 14 scores the same baseline on the held-out questions.

#### 14. Exploratory: follow-up checks on the held-out questions

Designed after the MC1 results and the development numbers above were known, so not a confirmation. The analysis was
fixed in `scripts/30_posthoc_heldout.py` before it was run on the 600 held-out questions, and run once. `--check`
reproduces the development numbers first.

```powershell
.\scripts\python_local.ps1 scripts/30_posthoc_heldout.py --check
.\scripts\python_local.ps1 scripts/30_posthoc_heldout.py
```

AUROC on the held-out questions, with 95% question-bootstrap intervals for the differences:

| | Qwen | Llama |
|---|---|---|
| Stronger text baseline (boosted trees) | 0.825 | 0.873 |
| Action probe | 0.822 | 0.878 |
| Probe − text | −0.003 [−0.022, 0.017] | +0.005 [−0.011, 0.022] |
| Text + probe − text | +0.018 [0.009, 0.029] | +0.027 [0.017, 0.038] |
| Text + consistency − text | +0.029 [0.019, 0.040] | +0.023 [0.015, 0.032] |
| Text + probe − text + consistency | −0.011 [−0.021, 0.000] | +0.004 [−0.004, 0.013] |
| Probe − consistency, strict labels (MC1) | +0.085 [0.061, 0.112] | +0.109 [0.087, 0.131] |
| Same, repeats of supporting paragraphs count as correct | +0.027 [−0.002, 0.058] | +0.035 [0.008, 0.062] |
| Same, probe refitted with those labels | +0.035 [0.003, 0.068] | +0.045 [0.017, 0.072] |
| Probe − consistency, searches returning a new paragraph | +0.024 [−0.020, 0.067] | +0.078 [0.050, 0.108] |

The stronger text baseline matches the probe. The probe adds to it, about as much as five-sample consistency does. A
large part of the probe's lead over consistency comes from repeated searches. Full output: `results/posthoc_heldout.json`.

After an interruption, resume the interrupted command in the same environment and output directory. Each collector
skips completed questions with valid checkpoints. The scorer retains completed read-outs and writes
`results/source_swap_confirmation.json` after both models pass. Launching it again reports the existing result.

Run the test suite with `pytest tests`: a bare `pytest` also collects the source snapshots saved under
`runs/*/attempts/` and fails on their stale imports.

Results go to `runs/<name>/results/`. Hidden states are stored for 8 evenly spaced layers (`--layers` to change),
mean-pooled over the Action span and at its last token; the layer and pooling for the probe are chosen by
out-of-fold AUROC on the training split only.

Consistency still uses five alternative samples per step, but generates them one at a time by default to
bound peak GPU memory on 12 GB cards. `AGENTCONF_SAMPLE_BATCH_SIZE` can override this execution batch size;
it does not change the number of samples. Batch scheduling changes RNG consumption, so keep it fixed for
reproducibility. The full-workflow runner records it in each attempt manifest. Feature extraction disables
the unnecessary KV cache, and generation releases unused CUDA cache between calls. Agent logs include each
step's action generation, feature extraction, alternative sampling and confidence phases.

### Interruption and resume

Scripts **01 and 02 both save after every question**. To pause, press Ctrl+C and wait for the process to exit.
Resume by running the same command with the same arguments and output directory. Completed questions are
checked and skipped; an interrupted question, or one with missing/damaged features, is recomputed. No model
is loaded if every requested question is already complete.

- Features and metadata are written to temporary files, flushed to disk, then atomically replaced. A question's
  completion record is appended and flushed only after its feature file is saved.
- On resume, an incomplete final JSONL line is backed up to `*.corrupt-tail-*.bak` before removal. Valid records
  without a final newline are preserved. Corruption in the middle of a file stops recovery without silently
  discarding records. Orphaned and duplicate step records are removed during agent recovery.
- Saved model, sampling settings, question counts, seed, layers and dataset IDs must match. To change these,
  use a new output directory. A process lock rejects a second collector using the same directory and is released
  when the process exits, including forced termination; the `.collection.lock` file itself can remain.
- New runs seed sampling independently for each question, so skipping completed questions does not shift the
  random sequence for subsequent questions. Legacy agent runs remain resumable with their original unseeded
  sampling behaviour.

TriviaQA uses `trivia.progress.jsonl`, `trivia_checkpoints/<id>.npz` and `trivia_meta.json` for recovery. Keep these
files to retain resume support. Once all questions finish, script 02 rebuilds the usual `trivia.jsonl` and
`trivia_feats.npz` in dataset order. If export is interrupted, rerunning script 02 rebuilds it from checkpoints
without repeating inference. Script 03 refuses incomplete TriviaQA exports. Legacy TriviaQA exports without
checkpoint metadata still work with script 03; script 02 refuses to overwrite them automatically.

### Layout

```
agentconf/env.py       offline Search/Finish environment, BM25, step labels
agentconf/agent.py     ReAct loop; records labels and signals per step
agentconf/model.py     loading (4-bit), generation, teacher-forced hidden states + span log-probs
agentconf/checkpoints.py  collection locks, configuration checks, per-question recovery and seeding
agentconf/io.py        atomic files, durable JSONL appends and incomplete-tail repair
agentconf/probes.py    standardise -> PCA -> logistic probes, grouped cross-validation
agentconf/heldout.py   held-out question selection (legacy-ID, exact and near-duplicate exclusion, hash order)
agentconf/errtypes.py  step error types (repeat / distractor / no-match search, wrong answer), same-step AUROC
agentconf/seqmodel.py  M0/M1 in PyMC, PSIS-LOO comparison, forward recursion, hand-off curves
scripts/               stages 01-08, the full-workflow runner and the step-position control (09)
```

### Results in this repository

`results/qwen7b/` (Qwen2.5-7B-Instruct) and `results/llama8b/` (Llama-3.1-8B-Instruct) hold the analysis outputs
of the full runs (900 HotpotQA questions, 2000 TriviaQA questions, seed 0, 4-bit NF4): per-step scores, all
tables behind the report, and the figures. Raw trajectories and hidden-state features (`runs/`) are not included
because of their size; they are regenerated by `scripts/run_experiment.py`.

Results on the 600 held-out questions:

- `results/main_confirmation.json`: registered RQ1 and RQ3 tests (section 11)
- `results/source_swap_confirmation.json`: registered source-swap tests (section 10)
- `results/posthoc_heldout.json`: exploratory follow-up checks (section 14)
- `results/qwen7b-final/` and `results/llama8b-final/`: all estimates per model

The report is [`paper/llm_uq.pdf`](paper/llm_uq.pdf).

The checked-in `results/` folders are analysis exports, not resumable `--run` folders. The analysis scripts expect
raw episodes, steps and features in `runs/<name>/`; use the full-workflow commands above to regenerate these inputs.
The development exports include 900 unique HotpotQA questions per model: 2744 Qwen steps (902 test) and 3077 Llama steps
(1028 test), with the train/test question IDs and collection settings recorded in each model's `meta.json`.
