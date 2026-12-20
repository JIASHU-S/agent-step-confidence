# OR2 prediction launcher · commit 9d334cc

An add-on to the deployed `or2-eval-9d334cc` release. It runs the registered `scripts/41_or2_confirm.py predict` once for each model on the CPU of the A800 instance. The 41 registered source files and the deployed operating files stay unchanged. It stops before C1 and scoring.

## Why on this machine

C1 needs the A800, and both C1 and scoring recompute the rollout plan and compare it with the sealed one bit for bit. Synthetic scores gave different last digits under different CPU instruction sets. Predict, run C1 and score on the same instance.

## Install

Upload `or2-predict-9d334cc.tar.gz`, its `.sha256` file and `minilm-1110a24.tar` to `/root/autodl-tmp`. Start the instance in its normal GPU mode.

```bash
cd /root/autodl-tmp
sha256sum -c or2-predict-9d334cc.tar.gz.sha256
tar xzkf or2-predict-9d334cc.tar.gz
mv -n minilm-1110a24.tar or2-eval-9d334cc/
cd or2-eval-9d334cc
```

The archive only adds `ops/or2_predict/`. The `k` option refuses to overwrite an existing file.

## Run

| Command | Effect |
|---|---|
| `bash ops/or2_predict/run.sh encoder` | Install the pinned MiniLM snapshot from the uploaded archive. If it is already there, only check its hashes. |
| `bash ops/or2_predict/run.sh check` | Verify the release, freeze, training data, all evaluation files, packages, MiniLM, memory and cores. Nothing is fitted. |
| `bash ops/or2_predict/run.sh predict` | Repeat the checks, then fit in the background. The command prints the log path. |
| `bash ops/or2_predict/run.sh status` | Show which models are sealed and whether a fit is still running. |

`predict` fits up to three models at once, with one thread each. It uses fewer if memory or cores are short. `--jobs 1` or `--jobs 2` sets a lower limit. It needs 26 GiB of free memory for one model and 20 GiB for each further model.

The log shows elapsed time and memory every ten minutes. It never shows a score.

## If something stops

- Run the same `predict` command again. Sealed models are checked and kept. Only missing models are fitted.
- A failed model does not stop the others. Its diagnostics are in `predict-logs/`. Read them before rerunning.
- Closing the SSH connection is safe. If the launcher itself dies, running fits continue and keep the lock, so a second start is refused until they finish.
- Exit code -9 usually means the container ran out of memory. Rerun with `--jobs 1`.
- If the machine is reported to round differently from the one that sealed the predictions, keep all files and do not refit.

Never delete or edit a sealed file to force a new fit. Do not open `private.npz` before scoring.

## Back up

When all three models are sealed, `runs/or2_r4/` contains `prediction-receipt.json` and `prediction.sha256`. Copy the files named in that list to the local `runs/or2_r4/`, keeping their paths. Then check them from that folder with `sha256sum -c prediction.sha256`.

## Checks

`python -m pytest ops/or2_predict/test_predict.py` uses synthetic files and a stand-in for script 41. `python ops/or2_predict/build.py OUTPUT` rebuilds the archive.

## Measured cost

A full rehearsal on 18 December 2026 used the Qwen2.5-7B development data twice, the second time with renamed questions as a stand-in target. It opened no evaluation data, and its predictions were neither saved nor displayed. It ran on the local Ryzen 7 9700X, with one thread for fitting.

| Step | Qwen2.5-7B | Llama-3.1-8B | Qwen3-8B |
|---|---:|---:|---:|
| Sentence encoding, one thread, per data set read | 45 min | 50 min | 43 min |
| All fits | 24 min | not measured | not measured |
| Peak memory | 13.2 GiB | about 17 GiB, scaled by array size | about 14 GiB, scaled by array size |

Encoding times are extrapolated from 72 batches per model. `predict` encodes the development and the evaluation data, so one model takes about two hours on that machine. The A800 host CPU has not been measured. `c1` and `score` each encode the evaluation data again before they start.
