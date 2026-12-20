# OR2 evaluation collection · commit 9d334cc

This is an operating supplement. It leaves the 41 registered source files unchanged. It targets only the existing project A800 and its two persistent volumes. The final record, masked decision, split, settings and evaluation selector are included from the registered commit. There are no credentials, weights, raw dataset files or training payloads in the release.

## Build and check

From the repository root, run `python -B ops/or2_eval/build.py ../report`. The build reads the pinned Git objects and adds the external operating files. Use the archive and adjacent SHA-256 from the same build. The launcher requires a verified extracted release. Local validation can use `python -B ops/or2_eval/launch.py verify --root PATH_TO_TRAIN_RUN_ROOT` from its extracted root, with the five pinned dataset files available under `data/`.

## Cross-platform verification

The server release built after the first staging check is in `report/or2-eval-deployment-2026-12-18/`. Keep the earlier offline build for provenance. The registered Windows audit passes the original verifier with the freeze argument. The A800 Linux build reproduces every selection, group, exclusion and overlap but differs in 26 of 54 diagnostic maximum cosine values by at most three units in the last place. The original script with the freeze argument rejects the Linux report because its hash covers those floats.

The operating wrapper still requires an exact reconstruction by `load_freeze`, verifies the registered source and audit file and runs the original audit in aggregate mode on Linux. It accepts only the exact registered digest or the single pinned Linux digest. For the latter it independently restricts differences to 26 maximum cosines, within four units of the last place and strictly below the near-duplicate boundary. All other fields must agree exactly. The original evidence, analysis and cutoffs remain unchanged.

## Target layout

Verify the archive with `sha256sum -c or2-eval-9d334cc.tar.gz.sha256` from `/root/autodl-tmp` before first extraction. Use a fresh `or2-eval-9d334cc` directory. Do not extract over an existing run. Use the same directory on resume. The launcher verifies the contents with `RELEASE.sha256`. Check both disks and the currently available GPU before starting.

The existing `/root/autodl-tmp/or2-d86f9f1/runs/train` tree and the system-volume destinations of its links must remain intact. Preparation links the dataset subdirectories and original collection configurations into the new run and copies only the masked evidence. Dataset files are resolved by their registered hashes from the prior release's `data/`, then from the new release's `fallback/data/`. The frozen sample also needs TriviaQA for historical comparison. Only add missing pinned files to the fallback, preserving the repository-relative paths. Keep the old environment, job-local dependency directory and offline model cache.

## Stages

Run the following from `/root/autodl-tmp/or2-eval-9d334cc` as separate actions.

| Command | Scope |
|---|---|
| `bash ops/or2_eval/run.sh prepare` | Stage links and masked evidence, verify training hashes, rebuild the selected sample, check recovered draws, all three document pools and storage. No model loading. |
| `bash ops/or2_eval/run.sh verify` | Read-only CPU recheck after staging. |
| `bash ops/or2_eval/run.sh preflight` | Run the registered synthetic BF16 replay on each pinned model on the target. Require the exact training GPU, tokenizer, layers and runtime. |
| `bash ops/or2_eval/run.sh status` | Read counts and verify existing opaque checkpoints. No result rows are displayed. |
| `bash ops/or2_eval/run.sh collect` | Only after authorization, start a detached, single-writer test collector. Check its printed log and status. The same command resumes interrupted work. |

The last command is the only one that collects evaluation trajectories. It calls the existing script 43 with the external frozen digest. Start only after successful preflight. Qwen2.5 writes on the data volume and Llama and Qwen3 use links to `/root/or2-eval-9d334cc/evaluation/` on the system volume. Budget remaining space using the observed training files per model plus 25% headroom and 2 GiB per volume. This is an operational estimate. Free space is checked again during collection.

The collector checks complete markers and their file hashes, recomputes incomplete files and stops on corruption, foreign records or changed configuration. A completion receipt in `runs/or2_r4/evaluation-receipt.json` is written only after all 3,600 checks. Back up both physical directories and the receipt. Verify hashes on the destination before any prediction. No command starts scoring, C1, instance shutdown or release.
