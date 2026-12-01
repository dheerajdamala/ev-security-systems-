# Week 4 — Independent Forensic Audit

**Audit Date:** 30 November 2026  
**Audited Directory:** `E:\final\Week4\`  
**Overall Verdict:** **CONDITIONALLY VERIFIED (Ready for Week 5 after Forensic Fixes)**

During the initial pre-edit forensic audit of the original Week 4 implementation, **3 critical defects** and **3 high/medium defects** were uncovered—most notably that the original `smoke_honest` and `smoke_malicious` runs produced **bit-for-bit identical** test metrics (`overall_acc = 0.30833`) because small $D_{\text{ref}}$ support ($n_c = 20$) caused $\eta_c \approx 0.728 > s_{ic}$, freezing all heads `{h_c}` (`alpha == 0`) in both runs, and `S3_TF_REPUTATION` had `spenders = []` in odd rounds (`num_mal = 1, M = 2`). These defects have been fixed, original logs were preserved in `outputs/logs/original_smoke_*`, and all tests and smoke runs were independently reproduced.

---

## Component-by-Component Verdict (Phase 8)

| # | Component | Verdict | Supporting Evidence |
| :--- | :--- | :--- | :--- |
| 1 | **Environment** | **VERIFIED** | Python `3.12.1`, `torch 2.7.1+cpu` (CUDA `False`), `numpy 1.26.4`, `pandas 2.3.2`, `sklearn 1.7.2`, `PyYAML 6.0.2`, `pytest 9.0.2`, `matplotlib 3.10.3`, `seaborn 0.13.2` verified directly via Python. |
| 2 | **Data pipeline** | **VERIFIED** | `veremi_pipeline.py` enforces `sender`-disjoint 60/20/20 splits (0 NaNs, normalization on `train_df` only, `assert_no_leakage` passes). Note: uses `SYNTHETIC_VEREMI_SCHEMA` + `SIMULATED_RSU` because raw VeReMi CSVs are not on `E:\`. |
| 3 | **Model (`OvRV2XModel`)** | **VERIFIED** | Shared backbone $\phi$ + $C$ decoupled one-vs-rest heads $\{h_c\}$, matching Proposition 1–3 decomposition. |
| 4 | **Federated learning** | **VERIFIED** | Dirichlet non-IID RSU partitioning, local SGD, `aggregate_fedavg`, and `aggregate_class_conditioned` all execute cleanly. |
| 5 | **Physical evidence** | **PARTIALLY VERIFIED** | Fixed `label_noise_eps` mixture injection and `check_cross_rsu_quorum`; however, `check_kinematic_plausibility` and `check_temporal_consistency` remain standalone unit-tested functions not yet invoked inside `build_initial_d_ref`. |
| 6 | **Class-conditioned trust** | **VERIFIED** | Exact factor-32 $n_{\min}$, $\eta_c$, retention-mode switch, UD-1 participation filtering, and non-zero honest/malicious separation verified by `test_new_class_conditioned_separates_honest_vs_malicious` and `repro_smoke_*` (`alpha_col_sums > 0`). |
| 7 | **Global trust baseline** | **VERIFIED** | `GlobalReputationAggregator` (EMA without veto) and newly added `aggregate_fltrust` (`FLTrust`) both verified by unit tests (`test_new_global_rep_step_weights`, `test_new_fltrust_baseline`). `FLShield`, `BaFFLe`, and `LFighter` remain scheduled for Week 5. |
| 8 | **Attack simulator** | **PARTIALLY VERIFIED** | `S3_TF_REPUTATION` role rotation (`builders` / `spenders`) and `TRUST_FARMING_OSCILLATION` verified in `repro_smoke_malicious`. Scenarios `S1, S2, S4, S5, S6, S7` are implemented and deterministic (`S2` IDs tested), but full multi-round behavioral sweeps are pending Week 5. |
| 9 | **Security and rollback** | **VERIFIED** | L2 norm clipping ($\|\Delta_i^\phi\|_2 \le \tau$), anchored $\theta^{\text{best}}$ rollback (`ROLLBACK_TRIGGERED` observed in Round 1), and oscillation telemetry verified. |
| 10 | **Unit tests** | **VERIFIED** | Original 11/11 tests + 4 newly added forensic tests (**15/15 PASSED** in `37.72s`, 0 failed, 0 skipped). |
| 11 | **Integration tests** | **VERIFIED** | Post-fix `repro_smoke_honest` (`overall_acc: 0.8407`) and `repro_smoke_malicious` (`overall_acc: 0.3380`) exited with code `0`, generated distinct logs/checkpoints, and activated `S3_TF_REPUTATION`. |
| 12 | **Reproducibility** | **VERIFIED** | Deterministic seeding, frozen `config_snapshot.yaml`, JSONL logs, and finite 10-tensor `.pt` checkpoints verified. |

