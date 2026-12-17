# OR2 collection before the independent repeat

The [14 December declaration](configs/or2/pilot_record.2026-12-14.json) and
[RC4 Amendment 1](protocols/open_retrieval_v2.md) were pushed together in
[commit d86f9f1](https://github.com/JIASHU-S/agent-step-confidence/commit/d86f9f12fb15b8099f4f29d0a3e93b7421e0f729)
before the first collection. The minimum useful gains are one percentage point
for Q1 and 0.01 F1 for U1. The target half-width of the unconditional Q1
95% interval is 0.005. The seed is 0.
Leave the declaration unchanged. Keep the repeat and registration dates blank
until each event takes place. Then make a separate record for the later stages.

## Existing A800 job

Use the existing project SSH connection. The instance has a private working
directory and a copy of the helper. The first command verifies opaque
checkpoints and shows only counts, disk, GPU and process information.
The second checks the original inputs and software without starting a writer.

```bash
cd /root/autodl-tmp/or2-d86f9f1
bash or2_before_repeat_a800.sh status
bash or2_before_repeat_a800.sh check
```

Only if the writer has stopped early, use
`bash or2_before_repeat_a800.sh resume` from that directory.
The helper refuses a live PID. The Linux launcher takes an exclusive lock and
checks the dated record, model, code, split, seed and completed file hashes
before resuming. It skips complete models and uses R4's existing per-question
resume checks. A corrupt checkpoint or changed key stops the job.
Use the synthetic tests for diagnosis. Defer any issue that needs real data.

The run root is `/root/autodl-tmp/or2-d86f9f1/runs`. Qwen2.5 outputs are
on the data volume. Llama 3.1 and Qwen3 use links to separate directories in
`/root/or2-d86f9f1/` on the system volume. Preserve both volumes. A backup
must include the link targets. The launcher checks for at least 2 GiB free at
each model start and each progress message. Space can run out between checks.
The server environment uses the
existing Python 3.10 interpreter and a job-local threadpoolctl 3.7.0.

## Clean Linux deployment

The supplementary archive includes the original R4 files unchanged. Use an
empty directory. Follow [OR2_SERVER.md](OR2_SERVER.md) for Python, CUDA,
the four dataset files and snapshot revisions. Mount the existing data at
`data/`. Set `HF_HUB_CACHE` to the offline snapshot cache and `OR2_ROOT` to
a dedicated persistent path. These commands assume the bundle root.

```bash
set -eu
umask 077
sha256sum --quiet -c BEFORE_REPEAT.sha256
sha256sum --quiet -c SHA256SUMS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m pytest -q -p no:cacheprovider tests
record=configs/or2/pilot_record.2026-12-14.json
python -B scripts/45_or2_before_repeat.py check --record "$record"
python -B scripts/45_or2_before_repeat.py preflight
```

Use the following only for an authorized first launch or a resume on the same
root. Keep a single active writer for the study. Never run a second job in
parallel with the existing A800 job.

```bash
python -B -u scripts/45_or2_before_repeat.py run --record "$record"
python -B scripts/45_or2_before_repeat.py status
```

The launcher verifies or repeats synthetic full-weight BF16 replay for all
three models before collecting any training data. It runs A1 at temperature
0.7 in order, Qwen2.5-7B, Llama-3.1-8B, then Qwen3-8B. The target is 400
training questions per dataset, 1,200 per model and 3,600 checkpoints.
MiniLM is used for the full synthetic dry runs and later fitting. Real
collection uses only the three generator snapshots. The process ends after
collection and checksum verification. It does not power off the instance.

Before the independent repeat, display only counts, checksum and resume
results, timings, memory and error counts. Keep all real items, labels,
traces and raw diagnostics hidden, including earlier OR1 runs. Fitting,
masked review and registration wait for the independent repeat and the
subsequent steps in Section 8 of RC4. The planned repeat is 17 December
2026 in Brisbane, after at least five full days.
