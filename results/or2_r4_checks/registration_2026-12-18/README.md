# OR2 registration evidence · 18 December 2026

The [final record](../../../protocols/open_retrieval_v2_registration_2026-12-18.md) documents the design and the [frozen sample](../../../manifests/open_retrieval/or2_freeze.2026-12-18.json). Use the [dated declaration](../../../configs/or2/registration.2026-12-18.json) for the recovered title-check intersections, which are also embedded under `declaration.overlap_audit` in the freeze. The historical nulls under `selection` are a fixed R4 message that predates recovery.

| Evidence | What it fixes |
|---|---|
| [Selection audit](selection_audit.json) | Full-graph MuSiQue components, ordered ID digests, 54 text and ID comparisons and the three recovered samples |
| [Training folds](development_folds.json) | Zero-based bucket for each development ID in the original manifest's order |
| [Reproducibility](reproducibility.json) | Source, prompt, input, data, software, test and training hashes |
| [Masked review](../masked_A1_07_2026-12-17/README.md) | Development-only decision and rollout planning |
| [Frozen digest](freeze.sha256) | SHA-256 of the exact LF manifest, relative to the repository root |

## Read-only verification

Run from the `agent-conf` repository root with the archived Python environment. The archive contains the source and evidence. Restore the pinned dataset files, the historical metadata listed in `reproducibility.json` and the original `runs/or2_r4/train` tree. The review files are also preserved in the evidence directory. The verifier reads the masked reports in the training tree.

```text
python -B scripts/42_or2_freeze.py --root runs/or2_r4 --record configs/or2/pilot_record.2026-12-17.json --out manifests/open_retrieval/or2_freeze.2026-12-18.json --verify --freeze-sha256 944cc90851675f0521e0c3a211cdc9ad5d98089f76c49872d580f5bfc2fc2eb7
python -B scripts/or2_registration_audit_2026-12-18.py manifests/open_retrieval/or2_freeze.2026-12-18.json
```

Both checks passed on 18 December. The first reconstructs the decision, selected IDs and grouping and verifies every training bundle. The second independently walks the full MuSiQue graph, checks historical text and IDs, reproduces all three 500-question draws and verifies the bound overlap evidence. It returns aggregate JSON only. Do not execute the historical exploratory scripts to verify membership.

The manifest was published once. The declaration, input checksums and original decision remain fixed. Retain this record for later evaluation and archive execution logs separately. The external archive is named `or2-rc4-registration-2026-12-18.zip`. Its internal `SHA256SUMS` is relative to the extracted archive's top directory.
