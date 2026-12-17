# RC4 Amendment 1 · A800 collection record

All times below use Brisbane time (UTC+10). This is a dated snapshot of the launch
and verification checks. The [operating guide](../../../OR2_BEFORE_REPEAT.md)
explains how to check live progress without exposing training items.

- At 20:09:02 on 14 December 2026, [d86f9f1](https://github.com/JIASHU-S/agent-step-confidence/commit/d86f9f12fb15b8099f4f29d0a3e93b7421e0f729)
  recorded [Amendment 1](../../../protocols/open_retrieval_v2.md) and the
  [declaration](../../../configs/or2/pilot_record.2026-12-14.json) in the same commit.
  The push and remote branch check both succeeded before the first collection.
- The minimum useful gains are 0.01 for Q1 and 0.01 F1 for U1. The target
  unconditional Q1 interval half-width is 0.005. The seed is 0. The repeat
  and registration dates remain unset.
- At 20:14:31 the single writer started A1 at temperature 0.7. The order is
  Qwen2.5-7B, Llama-3.1-8B and Qwen3-8B. Each model has 400 training IDs per
  dataset. Checkpoints bind to the collection declaration and code hashes.
- At 00:01:37 on 15 December, the first 861 checkpoints passed identity
  and SHA-256 checks. HotpotQA and MuSiQue were complete for Qwen2.5-7B.
  The remaining 61 verified checkpoints were from 2Wiki.
- At 00:04:01, the second check found 871 of 3,600 verified, with 71 of 400
  from 2Wiki and no incomplete markers. The same writer was active. The data
  volume had 12 GiB available and the system volume had 27 GiB. The later
  two models had yet to start.

## Verification evidence

The server used an NVIDIA A800-SXM4-80GB, Python 3.10.22, torch 2.6.0+cu124 and
transformers 4.57.6. The pinned threadpoolctl 3.7.0 was installed in an isolated
job directory. The four source files passed their digest checks on both machines.
All 50 R4 tests and the six launcher tests passed on Linux. The extracted
supplement passed 55 tests locally. One Linux lock test was skipped on Windows
and passed on the target server.

Each synthetic full-weight report passed 26 alignment cases, the direct-logit
check, repeated inference and reversed order with BF16 on GPU, batch size one
and no CPU offload. The maximum errors below exclude the diagnostic padded batch,
which R4 never uses for collection. The tolerance is 1e-5.

| Report | Maximum gated error | SHA-256 |
|---|---:|---|
| [Qwen2.5](or2_synthetic_replay_qwen2.5-7b.json) | 1.202e-8 | `28532c69d51db320aaa7126271488ae42ea499b4cd7f73b79b1f1c3646eed2d2` |
| [Llama 3.1](or2_synthetic_replay_llama3.1-8b.json) | 5.681e-8 | `10073ca2406fbf4d0be1486694b2026e723bfa1a1cb7f798ba6daa1945bbbaf5` |
| [Qwen3](or2_synthetic_replay_qwen3-8b.json) | 3.075e-8 | `9f7e6dfb94c4dcc001b01d69602807df3a3e7d9db2e66683fb5f6ea32c154482` |

Both A1 and A2 full-grid dry runs used only fictional data and pinned MiniLM.
Each verified 36 synthetic checkpoints, processed 66 prefixes and exercised both
scopes. The collection and fold digests matched between Windows and Linux.
The MiniLM transfer was verified before it was unpacked on the target.

| Artifact | SHA-256 |
|---|---|
| Original R4 archive | `f134d13e61817c060f072c93454d118bd23afe956cf71d02bd765adfb87d1f6a` |
| Supplement `or2-before-repeat-2026-12-15.tar.gz` | `db92a09bc9648eca745beb3e90a688974aa7b4bf1a9cbc7de4314ba15f1ef163` |
| Declaration file in Git | `50384a4d33289b233ff83327ca86117436402af4ef2c342ef5ac709917b63e87` |
| Collection declaration (canonical fields) | `94aa645e479893befcbfd6e6b37cc693698e9e42ef49802b20858d5d2a36b555` |
| Collection source | `c3e3d6566d628034ce0c8bc84f7733f01b281f858a7d45bb68628b987c07166f` |
| Launcher | `c394c250e362ed7c255c10bd07f095c28d3c9cb1ebe51a3559eb5da3a50b2bf1` |

The supplement retained every original R4 digest. Both builds were identical.
No training item, query, passage, raw model output, automatic label or audit
record was inspected for this run. No real fitting, review, label-derived
statistics, registration or test collection took place. The independent
repeat remains pending.
