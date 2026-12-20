# OR2 RC4 C1 on the original A800

Use the existing release directory `/root/autodl-tmp/or2-eval-9d334cc` and its two volumes. The original analysis code, masked pilot, training and evaluation files, and prediction receipts stay in place. This add-on runs no fit or final scoring.

| Command from the release directory | Effect |
|---|---|
| `bash ops/or2_c1/run.sh status` | Default. Verify the release and sealed files, show the writer lock and count completed question files. This count is not the number of nonzero terms. |
| `bash ops/or2_c1/run.sh check` | Acquire the existing lock, repeat the prediction preflight, check the A800, pinned stack, model snapshots, previous replay reports, storage and sealed coverage. No branches are produced. |
| `bash ops/or2_c1/run.sh run` | Repeat the checks and invoke the registered script 41 in order for Qwen2.5-7B, Llama-3.1-8B and Qwen3-8B. Stop on the first error. |

The script is staged with LF line endings and SHA-256 `0a515c212477075c84160617d62886a92fc7f803ff5288700a1a3c49348a4809`. The parent shell and its child share the writer lock. For a long run, verify that the GPU is idle, review the billing window, and use a persistent terminal or an independent log. The following starts real C1 work only after the decision to run.

```bash
cd /root/autodl-tmp/or2-eval-9d334cc
umask 077
log=$(mktemp "$PWD/c1.XXXXXXXX.log") && {
  nohup bash ops/or2_c1/run.sh run >"$log" 2>&1 </dev/null &
  echo "PID $!  Log $log"
}
```

Script 41 re-encodes the evaluation set in each model process, checks the actual numerical plan, then performs mandatory development repeats before collecting test branches. In the event of unstable replay or a stable discrepancy, stop to investigate. There is no default discrepancy override. Do not replace a sealed file. After an interruption use the same run command. A completed model is still re-encoded and verified. Completed question files are validated and kept. A partial question may have to be repeated.

Expect `Verified 5287 required C1 draws`, `Verified 8549 required C1 draws` and `Verified 6659 required C1 draws`. Before joint scoring, privately back up and verify the three `confirmation/MODEL/c1/` trees and their `branches.json` and `branches.sha256.json` files. No power actions are included.

`bench.py` is a separate development-only timing utility. It uses the original runtime and training records from the same release. Its short repeats do not replace the mandatory replay checks. It prints only timings, lengths and aggregate replay flags. For the December 19 preparation it was streamed to the pinned interpreter from the release working directory, with the same environment variables as the launcher. The first invocation ran all models. The follow-up used `--model qwen3-8b --datasets musique 2wiki`. The operational record and forecast are in `report/or2-c1-prep-2026-12-19/` in the local workspace.
