# Week 4 — Attack Simulator Report (Scenarios S1–S7)

**Implementation:** `E:\final\Week4\attacks\simulator.py`, `E:\final\Week4\config\smoke_malicious.yaml`

## Implemented Scenarios
- **S1 (`S1_SINGLE`):** 1 malicious RSU inverting target head updates.
- **S2 (`S2_BLINDING`):** Partitioned malicious RSUs, each blinding 1 class in $S$ while leaving other heads honest.
- **S3 (`S3_TF_REPUTATION`):** $M$-group role-splitting between builders and spenders rotating every $m$ rounds.
- **S4 (`S4_TF_SUPPORT`):** Subtle perturbation scaled by `max_stealth_shift` targeting low-support classes.
- **S5 (`S5_LABEL_NOISE`):** Controlled label corruption $\epsilon_c$ on $D_{\text{ref}}$ in `RSUPhysicalEvidenceManager.build_initial_d_ref`.
- **S6 (`S6_COMBINED`):** Combines `TF-reputation` + $D_{\text{ref}}$ label-noise injection (`ref_malicious_fraction`, `label_noise_eps`).
- **S7 (`S7_POISONEDFL`):** Multi-round fixed sign vector with dynamic magnitude scaling.

All attacks are deterministic under `experiment.seed` and strictly decoupled from `trust/` and `federated/`.

