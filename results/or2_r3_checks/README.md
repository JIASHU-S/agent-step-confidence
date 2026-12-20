# R3 server bundle · 13 December 2026

**Local preflight passed. Target GPU preflight is pending.** This release
packages the revised A1 counters, expanded C1 repeat checks, their two test
files and both guides. The [release record](release.json) lists all seven
changed files and the exact environment. The RC4 protocol, the OR1 question
manifest and the collection hash are unchanged.

| Item | SHA-256 |
|---|---|
| or2-pilot-2026-12-13-r3.tar.gz | `4a72272d9ec3cd2b0b03ba7f92f4152d944e8f4c12ccac0f4c7f20b89b92c87e` |
| Collection | `c3e3d6566d628034ce0c8bc84f7733f01b281f858a7d45bb68628b987c07166f` |
| Pilot | `13119ef87b93ea3c30c0c967cc22f309365fd3f8cd21ea89964d27f07d0195ae` |
| Full analysis | `88a8a6421b8f1dcd2a9efc496ecd1bb761007f47c8da4fd56ee979a7aa59c4d3` |

The previous R3 archive was preserved under
`report/or2-archive/or2-pilot-2026-12-13-r3-c77c4d64.tar.gz` in the workspace.
Use the updated bundle in a fresh folder. Any existing pilot reports from
the earlier version require refreshed fitting and review. Use the current
analysis hash for the future Section 8 registration.

## Evidence

- Two builds produced identical bytes. The final archive matched all 60
  digests in SHA256SUMS and the source checkout. The launcher has mode 0755.
  Git Bash on Windows passed the syntax check and the default dry run.
  Python 3.10.10, CUDA PyTorch 2.6.0 and the ten server pins passed local
  version checks. The environment passed pip check.
- All 99 selected OR2 and open-retrieval regression tests passed. The
  [independent extraction](isolated.json) also passed all 49 packaged tests.
  The two counts overlap. A1 and A2 each exercised 36 fictional questions,
  66 Search prefixes, both scopes, MiniLM and the full pilot grids.
- The scripted questions in the full-grid runs had zero conversions.
  [Separate boundary probes](targeted_checks.json) ran the three pinned
  tokenizers through prefix construction and reporting. All produced 5/13
  A1 conversions and 0/13 A2 conversions. These designed strings cannot
  estimate the natural frequency or effect of re-encoding.
- The C1 integration test covered five replayable questions and ten states
  per dataset, plus interruption and resumption. A separate simulated
  schedule covered 18 states per dataset up to step seven. Injecting a
  divergence at step five blocked evaluation. The first five eligible
  questions can all be short. Verify the checked question IDs and step
  coverage in branches.json when running C1.
- [Nine entry points](registration_gates.json) rejected the blank pre-pilot
  record before writing run files. No real pilot, freeze, test collection,
  test scoring or human annotation work was performed. Local pinned data
  paths were checked for presence only. Server mounts have not been verified.
- The [Qwen2.5](or2_synthetic_replay_qwen2.5-7b.json) and
  [Llama](or2_synthetic_replay_llama3.1-8b.json) BF16 checks used synthetic
  tokens and CPU offload on a local RTX 4070 Ti. Singleton repeats and
  reversed order showed zero drift. Both reports were correctly rejected
  by the formal GPU gate. Qwen3 was checked at tokenizer level only.

## On the target machine

Keep the archive and its adjacent `.sha256` file together. Verify the archive
before extraction and use the [pilot guide](../../OR2_SERVER.md) for the
pinned environment and offline cache. Use only synthetic commands before
the independent repeat and the dated pre-pilot record.

```bash
sha256sum -c or2-pilot-2026-12-13-r3.tar.gz.sha256
tar -xzf or2-pilot-2026-12-13-r3.tar.gz
cd or2-pilot
sha256sum -c SHA256SUMS
OMP_NUM_THREADS=1 python -m pytest -q tests
bash scripts/run_or2_pilot.sh dry-run --design A1 --minilm --full-grid
bash scripts/run_or2_pilot.sh dry-run --design A2 --minilm --full-grid
bash scripts/run_or2_pilot.sh preflight --weights --models qwen3-8b qwen2.5-7b llama3.1-8b
```

The final command requires all three pinned weights on the target host and
full-GPU BF16 inference. The [registration guide](../../OR2_CONFIRM.md)
describes the separate historical metadata, input files and later gates.
