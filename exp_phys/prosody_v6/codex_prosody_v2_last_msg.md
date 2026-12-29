Implemented `ProsodyBrain v2` in exactly the seven requested files under `exp_phys/prosody_v6/`.

**CPU verification passed — 20/20 tests.**

- Both OT-CFM stages, gradients, CFG, deterministic sampling and pitch anchoring passed.
- Four-rank CPU DDP completed two optimizer steps, distributed validation and single-writer checkpointing.
- Mock dev16 rendering verified `isDiph` alignment, `wire.BASE`, CPU P2 execution and absence of `override`.
- Checkpoint resume and temporary-output cleanup passed.

[Documentation and Superpod launch commands](exp_phys/prosody_v6/PROSODY_V2_CFM.md)

**Verification limits:** Production caches, pretrained DistilRoBERTa weights and GPU performance remain unverified locally. The recorded Expresso split contains no validation clips, so absent style groups report zero support and null metrics.

No GPUs, remote machines or existing project files were touched.