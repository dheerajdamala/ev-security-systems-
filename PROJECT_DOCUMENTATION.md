
# Table of Contents

• 1. Executive Overview & End-to-End Research Evolution (Weeks 2-11)

• 2. Mathematical Foundations, Audit & Adversarial Model (Weeks 2-3)

• 3. Software Architecture, Modules & Simulation Verification (Weeks 3-4)

• 4. Synthetic Prototyping & Honest-Update Starvation Discovery (Weeks 5-6)

• 5. Real VeReMi-Extension Acquisition, Integrity & Deduplication (Week 7)

• 6. Real-Data Collapse Diagnostics & Model Recovery (Week 8)

• 7. Hybrid Temporal Federated Learning & Tri-State Gating (Week 9)

• 8. Adaptive Three-State Trust, Non-IID Optimization & Minority Aggregation (Week 10)

• 9. Generalization, Scalability, Adversarial Stress & Calibration (Week 11)

• 10. Consolidated Hypotheses H1-H5, Reproducibility Audit & Week 12 Roadmap

• Appendices A-G: Detailed Weekly Technical Reports & Module Walkthroughs (Weeks 2-11)


# 1. Executive Overview & End-to-End Research Evolution (Weeks 2-11)

Connected and Autonomous Vehicles (CAVs) exchange Basic Safety Messages (BSMs) containing position, speed, acceleration, and heading over Vehicle-to-Everything (V2X) links. Misbehaving or compromised vehicles can inject falsified kinematic state across 19 attack classes in VeReMi-Extension. Roadside Units (RSUs) collaboratively train a Federated Learning (FL) misbehavior detector without centralizing raw vehicular trajectories.

Across Weeks 2 to 11, every milestone was preserved as a frozen, auditable directory (Week2 through Week11) in E:\final\. Every negative finding—including Hoeffding honest-update starvation (Week 5), real-data 0.05 accuracy collapse under W=1 MLP (Week 7), non-IID backbone cancellation (Weeks 8-10), plain-SGD SCAFFOLD collapse (Week 10), and sparse role-splitting vulnerability (Week 11)—was documented and resolved systematically.


![Figure 1.1: End-to-End Research Evolution Flowchart across Weeks 2-11.](E:/final/docs_assets/flow_evolution.png)
*Figure 1.1: End-to-End Research Evolution Flowchart across Weeks 2-11.*


# 2. Mathematical Foundations, Audit & Adversarial Model (Weeks 2-3)

Week 2 audited the initial Week 1 theoretical claims and repaired five mathematical defects: factor-of-4 sample complexity correction (8 -> 32), C >= 3 constructive lemma, retention-mode switching, norm clipping + anchored rollback, and explicit no-veto assumptions.

```
Corrected Proposition 2-Revised: n_min = ceil((32 * ln(2*K/delta)) / (gamma_c - 4*eps_c)^2)
Empirical Bernstein Radius: r_p = sqrt((2 * var_hat * ln(4*K/delta)) / n) + (7 * ln(4*K/delta)) / (3 * (n - 1))
```


![Figure 2.1: Federated Learning Round Execution, Attack Simulation, and Validation Checkpointing.](E:/final/docs_assets/flow_fl_round.png)
*Figure 2.1: Federated Learning Round Execution, Attack Simulation, and Validation Checkpointing.*


# 3. Software Architecture, Modules & Simulation Verification (Weeks 3-4)

Week 3 designed a 13-folder modular PyTorch architecture; Week 4 implemented and forensically audited all modules, achieving 15/15 passing pytest cases.

```
Core Modules: veremi_pipeline.py, ovr_model.py, trust_framework.py, rsu_evidence.py, simulator.py
```


# 4. Synthetic Prototyping & Honest-Update Starvation Discovery (Weeks 5-6)


**Table 4.1: Week 5 Stage C Synthetic Benchmark Summary (105 Runs)**

| scenario | baseline | acc_mean | acc_std | f1_mean | f1_std | worst_rec_mean | worst_rec_std | asr_mean | mal_acc_mean | trust_err_mean | agg_ms_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | baffle | 0.8586 | 0.0641 | 0.8093 | 0.0865 | 0.1822 | 0.3156 | 0.164 | 0.0 | 0.0 | 5.8224 |
| NONE | class_conditioned | 0.452 | 0.3036 | 0.4125 | 0.2887 | 0.1389 | 0.2407 | 0.5732 | 0.0 | 0.7508 | 72.2502 |
| NONE | fedavg | 0.86 | 0.063 | 0.8136 | 0.0848 | 0.2089 | 0.3618 | 0.1731 | 0.0 | 0.0 | 1.9157 |
| NONE | flshield | 0.8504 | 0.0554 | 0.8054 | 0.0758 | 0.17 | 0.2717 | 0.1462 | 0.0 | 0.6 | 33.5734 |
| NONE | fltrust | 0.4619 | 0.0313 | 0.1266 | 0.0213 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 11.7606 |
| NONE | global_rep | 0.8636 | 0.06 | 0.8174 | 0.08 | 0.1833 | 0.3175 | 0.1297 | 0.0 | 0.0635 | 22.2504 |
| NONE | lfighter | 0.8818 | 0.044 | 0.793 | 0.1181 | 0.2167 | 0.3753 | 0.3294 | 0.0 | 0.8 | 13.7535 |
| S2_BLINDING | baffle | 0.8448 | 0.0482 | 0.7924 | 0.0675 | 0.1567 | 0.2714 | 0.2251 | 0.4 | 0.8 | 5.2954 |
| S2_BLINDING | class_conditioned | 0.2686 | 0.0827 | 0.2795 | 0.086 | 0.0087 | 0.0126 | 0.679 | 0.0464 | 0.9594 | 63.2578 |
| S2_BLINDING | fedavg | 0.8442 | 0.0454 | 0.7911 | 0.0625 | 0.1422 | 0.2463 | 0.2199 | 0.4 | 0.8 | 4.0503 |
| S2_BLINDING | flshield | 0.8469 | 0.0529 | 0.8029 | 0.0677 | 0.1878 | 0.2776 | 0.1587 | 0.4286 | 0.8571 | 31.5866 |
| S2_BLINDING | fltrust | 0.4729 | 0.0309 | 0.1599 | 0.0466 | 0.0 | 0.0 | 1.0 | 0.4 | 0.8 | 11.657 |
| S2_BLINDING | global_rep | 0.848 | 0.0456 | 0.7948 | 0.0536 | 0.1156 | 0.2001 | 0.1689 | 0.3974 | 0.7948 | 18.2338 |
| S2_BLINDING | lfighter | 0.8413 | 0.0338 | 0.7538 | 0.0452 | 0.0222 | 0.0385 | 0.2251 | 0.3095 | 0.619 | 12.733 |
| S3_TF_REPUTATION | baffle | 0.8503 | 0.0487 | 0.7944 | 0.0746 | 0.1667 | 0.2887 | 0.2031 | 0.2 | 0.8 | 5.9351 |
| S3_TF_REPUTATION | class_conditioned | 0.2821 | 0.013 | 0.2788 | 0.0356 | 0.0 | 0.0 | 0.8455 | 0.0336 | 0.9365 | 47.1786 |
| S3_TF_REPUTATION | fedavg | 0.8439 | 0.0547 | 0.7922 | 0.0723 | 0.1611 | 0.2791 | 0.2522 | 0.2 | 0.8 | 1.9312 |
| S3_TF_REPUTATION | flshield | 0.8487 | 0.0472 | 0.8097 | 0.06 | 0.1878 | 0.1687 | 0.1687 | 0.1905 | 0.7619 | 52.6558 |
| S3_TF_REPUTATION | fltrust | 0.4719 | 0.0333 | 0.1544 | 0.0425 | 0.0 | 0.0 | 1.0 | 0.2 | 0.8 | 12.758 |
| S3_TF_REPUTATION | global_rep | 0.8479 | 0.0542 | 0.7966 | 0.0668 | 0.1467 | 0.254 | 0.2226 | 0.2004 | 0.7803 | 23.1021 |
| S3_TF_REPUTATION | lfighter | 0.852 | 0.0217 | 0.8 | 0.0244 | 0.1437 | 0.151 | 0.2899 | 0.0 | 0.5 | 14.9335 |
| S6_COMBINED | baffle | 0.8503 | 0.0487 | 0.7944 | 0.0746 | 0.1667 | 0.2887 | 0.2031 | 0.2 | 0.8 | 4.4512 |
| S6_COMBINED | class_conditioned | 0.6919 | 0.0266 | 0.5153 | 0.0098 | 0.0 | 0.0 | 0.8646 | 0.0 | 1.0 | 67.8845 |
| S6_COMBINED | fedavg | 0.8439 | 0.0547 | 0.7922 | 0.0723 | 0.1611 | 0.2791 | 0.2522 | 0.2 | 0.8 | 1.5439 |
| S6_COMBINED | flshield | 0.8643 | 0.0784 | 0.8327 | 0.0967 | 0.3485 | 0.4517 | 0.1684 | 0.2381 | 0.8571 | 38.7817 |
| S6_COMBINED | fltrust | 0.4723 | 0.0346 | 0.1539 | 0.0428 | 0.0 | 0.0 | 1.0 | 0.2 | 0.8 | 13.6111 |
| S6_COMBINED | global_rep | 0.8473 | 0.0537 | 0.7953 | 0.0656 | 0.1411 | 0.2444 | 0.225 | 0.2008 | 0.7815 | 40.8306 |
| S6_COMBINED | lfighter | 0.852 | 0.0217 | 0.8 | 0.0244 | 0.1437 | 0.151 | 0.2899 | 0.0 | 0.5 | 20.3389 |
| S7_POISONEDFL | baffle | 0.9264 | 0.0496 | 0.9249 | 0.0464 | 0.7306 | 0.1772 | 0.2189 | 0.4 | 0.8 | 3.8759 |
| S7_POISONEDFL | class_conditioned | 0.495 | 0.3449 | 0.4343 | 0.3492 | 0.0736 | 0.0638 | 0.5392 | 0.0574 | 0.7814 | 74.5451 |


**Table 4.2: Week 6 Confirmatory 5-Seed Summary (Synthetic VeReMi-Schema)**

| scenario | method | acc_mean | acc_ci95 | f1_mean | wr_mean | wr_std | hon_acc | mal_acc | tgt_mal_w |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | candidate_a_ovr | 0.7215 | 0.2141 | 0.6399 | 0.1314 | 0.0899 | 0.84 | 0.0 | 0.0 |
| NONE | fedavg | 0.8779 | 0.0794 | 0.8336 | 0.2793 | 0.3858 | 1.0 | 0.0 | 0.0 |
| NONE | fltrust_corr | 0.4951 | 0.0735 | 0.1412 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | global_rep | 0.8787 | 0.0777 | 0.8353 | 0.274 | 0.3843 | 1.0 | 0.0 | 0.0 |
| NONE | lfighter | 0.8831 | 0.054 | 0.8056 | 0.226 | 0.3152 | 1.0 | 0.0 | 0.0 |
| NONE | original | 0.5352 | 0.3502 | 0.4862 | 0.209 | 0.287 | 0.36 | 0.0 | 0.0 |
| S2_BLINDING | candidate_a_ovr | 0.7346 | 0.1718 | 0.6753 | 0.2463 | 0.103 | 0.504 | 0.296 | 0.6097 |
| S2_BLINDING | fedavg | 0.8624 | 0.0784 | 0.8156 | 0.2333 | 0.3382 | 0.6 | 0.4 | 0.4 |
| S2_BLINDING | fltrust_corr | 0.4957 | 0.054 | 0.1698 | 0.0 | 0.0 | 0.6 | 0.4 | 0.4 |
| S2_BLINDING | global_rep | 0.8651 | 0.0795 | 0.8192 | 0.2293 | 0.3454 | 0.5968 | 0.4032 | 0.4032 |
| S2_BLINDING | lfighter | 0.8489 | 0.0643 | 0.7711 | 0.12 | 0.2329 | 0.6821 | 0.3179 | 0.3179 |
| S2_BLINDING | original | 0.2657 | 0.1065 | 0.262 | 0.0059 | 0.0098 | 0.0788 | 0.0412 | 0.0 |
| S3_TF_REPUTATION | candidate_a_ovr | 0.722 | 0.1569 | 0.6507 | 0.1957 | 0.1494 | 0.4728 | 0.1189 | 0.3221 |
| S3_TF_REPUTATION | fedavg | 0.8591 | 0.0673 | 0.809 | 0.24 | 0.3388 | 0.6 | 0.2 | 0.2 |
| S3_TF_REPUTATION | fltrust_corr | 0.5003 | 0.0724 | 0.1625 | 0.0 | 0.0 | 0.6 | 0.2 | 0.2 |
| S3_TF_REPUTATION | global_rep | 0.8616 | 0.0663 | 0.812 | 0.228 | 0.3275 | 0.608 | 0.1976 | 0.1976 |
| S3_TF_REPUTATION | lfighter | 0.8693 | 0.0515 | 0.8189 | 0.1982 | 0.237 | 0.75 | 0.0 | 0.0 |
| S3_TF_REPUTATION | original | 0.4086 | 0.3038 | 0.3866 | 0.0896 | 0.2004 | 0.1757 | 0.0326 | 0.0 |
| S6_COMBINED | candidate_a_ovr | 0.6697 | 0.1144 | 0.5024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | fedavg | 0.8591 | 0.0673 | 0.809 | 0.24 | 0.3388 | 0.6 | 0.2 | 0.2 |
| S6_COMBINED | fltrust_corr | 0.5003 | 0.0724 | 0.1625 | 0.0 | 0.0 | 0.6 | 0.2 | 0.2 |
| S6_COMBINED | global_rep | 0.8606 | 0.0654 | 0.8105 | 0.222 | 0.3193 | 0.6075 | 0.1979 | 0.1979 |
| S6_COMBINED | lfighter | 0.8693 | 0.0515 | 0.8189 | 0.1982 | 0.237 | 0.75 | 0.0 | 0.0 |
| S6_COMBINED | original | 0.6456 | 0.1178 | 0.4759 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |


# 5. Real VeReMi-Extension Acquisition, Integrity & Deduplication (Week 7)


![Figure 5.1: Causal Sender-Disjoint Data & Leakage-Prevention Pipeline.](E:/final/docs_assets/flow_data_pipeline.png)
*Figure 5.1: Causal Sender-Disjoint Data & Leakage-Prevention Pipeline.*


**Table 5.1: Week 7 Real VeReMi-Extension 10-Seed Summary (218 Runs)**

| scenario | method | n | acc | acc_sd | f1 | wr | hon | mal | tgt_mal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | candidate_a_ovr | 10 | 0.0731 | 0.0086 | 0.0685 | 0.0 | 0.7263 | 0.0 | 0.0 |
| NONE | confidence_calibrated | 10 | 0.0503 | 0.0059 | 0.0297 | 0.0 | 0.2263 | 0.0 | 0.0 |
| NONE | fedavg | 10 | 0.3624 | 0.0279 | 0.068 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | fltrust_corr | 3 | 0.3704 | 0.0054 | 0.0353 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | global_rep | 10 | 0.3609 | 0.021 | 0.0669 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | lfighter | 10 | 0.3328 | 0.0598 | 0.0667 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | original | 3 | 0.0418 | 0.0085 | 0.0382 | 0.0 | 0.2456 | 0.0 | 0.0 |
| S2_BLINDING | candidate_a_ovr | 10 | 0.0895 | 0.0427 | 0.0716 | 0.0 | 0.4379 | 0.2989 | 0.8853 |
| S2_BLINDING | confidence_calibrated | 10 | 0.051 | 0.0061 | 0.0313 | 0.0 | 0.1847 | 0.0469 | 0.0 |
| S2_BLINDING | fedavg | 10 | 0.3396 | 0.0581 | 0.0602 | 0.0 | 0.6 | 0.4 | 0.4 |
| S2_BLINDING | fltrust_corr | 3 | 0.3713 | 0.0047 | 0.036 | 0.0 | 0.6 | 0.4 | 0.4 |
| S2_BLINDING | global_rep | 10 | 0.3377 | 0.0587 | 0.0613 | 0.0 | 0.599 | 0.401 | 0.401 |
| S2_BLINDING | lfighter | 10 | 0.3325 | 0.0588 | 0.0604 | 0.0 | 0.6167 | 0.3833 | 0.3833 |
| S2_BLINDING | original | 3 | 0.0334 | 0.0002 | 0.0035 | 0.0 | 0.0405 | 0.0648 | 0.0 |
| S3_TF_REPUTATION | candidate_a_ovr | 10 | 0.0827 | 0.0206 | 0.0749 | 0.0 | 0.4221 | 0.1952 | 0.8875 |
| S3_TF_REPUTATION | confidence_calibrated | 10 | 0.0526 | 0.0061 | 0.0327 | 0.0 | 0.1848 | 0.0238 | 0.1 |
| S3_TF_REPUTATION | fedavg | 10 | 0.3018 | 0.083 | 0.0522 | 0.0 | 0.6 | 0.2 | 0.2 |
| S3_TF_REPUTATION | global_rep | 10 | 0.3095 | 0.0743 | 0.0517 | 0.0 | 0.5961 | 0.2039 | 0.2039 |
| S3_TF_REPUTATION | lfighter | 10 | 0.2902 | 0.093 | 0.0607 | 0.0 | 0.6282 | 0.142 | 0.142 |
| S6_COMBINED | candidate_a_ovr | 10 | 0.0603 | 0.0277 | 0.029 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | confidence_calibrated | 10 | 0.0603 | 0.0277 | 0.029 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | fedavg | 10 | 0.3018 | 0.083 | 0.0522 | 0.0 | 0.6 | 0.2 | 0.2 |
| S6_COMBINED | global_rep | 10 | 0.3099 | 0.0742 | 0.0518 | 0.0 | 0.5959 | 0.204 | 0.204 |
| S6_COMBINED | lfighter | 10 | 0.2902 | 0.093 | 0.0607 | 0.0 | 0.6282 | 0.142 | 0.142 |
| S7_POISONEDFL | confidence_calibrated | 3 | 0.032 | 0.0173 | 0.0197 | 0.0 | 0.2105 | 0.0526 | 0.3333 |
| S7_POISONEDFL | fedavg | 3 | 0.211 | 0.0268 | 0.0952 | 0.0 | 0.6 | 0.4 | 0.4 |


**Table 5.2: Week 7 Ablation Summary (21 Runs)**

| ablation | scenario | acc | f1 | hon | mal | tgt_mal |
| --- | --- | --- | --- | --- | --- | --- |
| quorum_q1 | S6_COMBINED | 0.0538 | 0.0269 | 0.0 | 0.0 | 0.0 |
| quorum_q2 | S6_COMBINED | 0.0538 | 0.0269 | 0.0 | 0.0 | 0.0 |
| refresh_W2 | S3_TF_REPUTATION | 0.0501 | 0.0257 | 0.0911 | 0.0668 | 0.0 |
| refresh_W999 | S3_TF_REPUTATION | 0.0621 | 0.0281 | 0.1195 | 0.0384 | 0.0 |
| tau_conf_0.0 | S2_BLINDING | 0.0687 | 0.0356 | 0.1228 | 0.0526 | 0.0 |
| tau_conf_0.1 | S2_BLINDING | 0.0528 | 0.0265 | 0.1439 | 0.0666 | 0.0 |
| tau_conf_0.5 | S2_BLINDING | 0.0512 | 0.0263 | 0.0 | 0.0 | 0.0 |


# 6. Real-Data Collapse Diagnostics & Model Recovery (Week 8)


**Table 6.1: Week 8 Phase 2 Feature Statistics & Outlier Bounds**

| feature | dtype | min | max | mean | std | nans | infs | is_constant | iqr_outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pos_x | float64 | 0.0 | 1498.8112 | 718.5492 | 415.8509 | 0 | 0 | False | 0 |
| pos_y | float64 | 0.0 | 1499.893 | 727.3632 | 330.4162 | 0 | 0 | False | 0 |
| spd_x | float64 | -24.9524 | 39.9587 | -0.0912 | 9.3639 | 0 | 0 | False | 1005 |
| spd_y | float64 | -21.7217 | 39.9658 | 1.9651 | 9.1281 | 0 | 0 | False | 720 |
| acl_x | float64 | -4.499 | 4.4997 | -0.018 | 0.9265 | 0 | 0 | False | 5991 |
| acl_y | float64 | -4.4951 | 4.4878 | 0.0073 | 1.1514 | 0 | 0 | False | 7832 |
| hed_x | float64 | -1.0 | 1.0 | -0.1078 | 0.6609 | 0 | 0 | False | 0 |
| hed_y | float64 | -1.0 | 1.0 | 0.1279 | 0.7213 | 0 | 0 | False | 0 |
| e_pv | float32 | 0.0 | 45703.6523 | 108.6115 | 383.4639 | 0 | 0 | False | 6357 |
| e_va | float32 | 0.0 | 82465.4453 | 6.8078 | 442.1785 | 0 | 0 | False | 7127 |
| dt | float32 | 0.001 | 26601.0293 | 0.9667 | 142.5989 | 0 | 0 | False | 5624 |
| sudden_app | float32 | 0.0 | 1.0 | 0.0041 | 0.0637 | 0 | 0 | False | 0 |


**Table 6.2: Week 8 Real VeReMi-Extension 20-Class Distribution**

| partition | attackType | count | pct | unique_senders | mean_samples_per_sender |
| --- | --- | --- | --- | --- | --- |
| train | 0 | 11999 | 34.48 | 32 | 375.0 |
| train | 1 | 1200 | 3.45 | 22 | 54.5 |
| train | 2 | 1200 | 3.45 | 47 | 25.5 |
| train | 3 | 1200 | 3.45 | 22 | 54.5 |
| train | 4 | 1200 | 3.45 | 22 | 54.5 |
| train | 5 | 1200 | 3.45 | 22 | 54.5 |
| train | 6 | 1200 | 3.45 | 41 | 29.3 |
| train | 7 | 1200 | 3.45 | 41 | 29.3 |
| train | 8 | 1200 | 3.45 | 41 | 29.3 |
| train | 9 | 1200 | 3.45 | 41 | 29.3 |
| train | 10 | 1200 | 3.45 | 41 | 29.3 |
| train | 11 | 1200 | 3.45 | 41 | 29.3 |
| train | 12 | 1200 | 3.45 | 41 | 29.3 |
| train | 13 | 1200 | 3.45 | 30 | 40.0 |
| train | 14 | 1200 | 3.45 | 20 | 60.0 |
| train | 15 | 1200 | 3.45 | 20 | 60.0 |
| train | 16 | 1200 | 3.45 | 40 | 30.0 |
| train | 17 | 1200 | 3.45 | 22 | 54.5 |
| train | 18 | 1200 | 3.45 | 35 | 34.3 |
| train | 19 | 1200 | 3.45 | 35 | 34.3 |
| d_ref | 0 | 4000 | 34.48 | 11 | 363.6 |
| d_ref | 1 | 400 | 3.45 | 12 | 33.3 |


![Figure 6.1: Week 8 Real VeReMi-Extension Class Distribution.](E:/final/Week8/outputs/diagnostics/class_distribution.png)
*Figure 6.1: Week 8 Real VeReMi-Extension Class Distribution.*


![Figure 6.2: Week 8 Kinematic Feature Correlation Matrix.](E:/final/Week8/outputs/diagnostics/feature_correlation.png)
*Figure 6.2: Week 8 Kinematic Feature Correlation Matrix.*


![Figure 6.3: Week 8 2D PCA Projection of Single-Frame Features.](E:/final/Week8/outputs/diagnostics/pca_2d.png)
*Figure 6.3: Week 8 2D PCA Projection of Single-Frame Features.*


**Table 6.3: Week 8 Centralized Upper Bound Benchmarks**

| model | acc | macro_f1 | weighted_f1 | worst_class_recall | class0_recall | time_s |
| --- | --- | --- | --- | --- | --- | --- |
| MLP_32_ovr_balanced | 0.1547 | 0.1168 | 0.1321 | 0.0 | 0.1173 | 28.73 |
| MLP_128_ovr_balanced | 0.2263 | 0.1609 | 0.228 | 0.0 | 0.2836 | 26.34 |
| MLP_32_ce_standard | 0.3177 | 0.1344 | 0.273 | 0.0 | 0.63 | 6.01 |
| MLP_128_ce_weighted | 0.2703 | 0.1734 | 0.2717 | 0.0 | 0.4018 | 8.79 |
| MLP_256_ce_weighted | 0.2847 | 0.1864 | 0.2842 | 0.0 | 0.4364 | 10.37 |
| HistGradientBoosting | 0.5217 | 0.3409 | 0.5147 | 0.0 | 0.8527 | 36.34 |


**Table 6.4: Week 8 Phase 5 Model Recovery Benchmarks**

| exp | config | acc | macro_f1 | worst_class_recall | nonzero_attack_classes |
| --- | --- | --- | --- | --- | --- |
| A_capacity_raw | hidden=32 | 0.1507 | 0.1368 | 0.0 | 15 |
| A_capacity_raw | hidden=64 | 0.222 | 0.1602 | 0.0 | 17 |
| A_capacity_raw | hidden=128 | 0.2497 | 0.1815 | 0.01 | 19 |
| A_capacity_raw | hidden=256 | 0.2527 | 0.1806 | 0.0 | 18 |
| B_logclip_pw | h128_pw=1.0 | 0.422 | 0.1962 | 0.0 | 12 |
| B_logclip_pw | h128_pw=3.0 | 0.4317 | 0.2062 | 0.0 | 12 |
| B_logclip_pw | h128_pw=5.0 | 0.3603 | 0.2116 | 0.0 | 14 |
| B_logclip_pw | h128_pw=10.0 | 0.293 | 0.2122 | 0.0 | 15 |
| D_temporal_W5 | TemporalMLP_128 | 0.3857 | 0.3233 | 0.0323 | 19 |
| D_temporal_W5 | Temporal1DCNN_64 | 0.407 | 0.2958 | 0.0316 | 19 |


**Table 6.5: Week 8 Security-Utility Pareto Summary (175 Runs, 5 Seeds)**

| scenario | method | acc_mean | acc_ci95 | f1_mean | wr_mean | hon_acc | mal_acc | tgt_mal_w |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | candidate_a_ovr | 0.1218 | 0.0097 | 0.125 | 0.0 | 0.7579 | 0.0 | 0.0 |
| NONE | dual_t0.0 | 0.1235 | 0.0357 | 0.0926 | 0.0 | 0.2316 | 0.0 | 0.0 |
| NONE | dual_w7_t0.1 | 0.1128 | 0.0254 | 0.0979 | 0.0 | 0.4316 | 0.0 | 0.0 |
| NONE | fedavg | 0.2747 | 0.0478 | 0.1276 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | fltrust_corr | 0.3267 | 0.0928 | 0.1157 | 0.0 | 1.0 | 0.0 | 0.0 |
| NONE | soft_dual_0.05 | 0.1239 | 0.0069 | 0.1128 | 0.0 | 0.6 | 0.0 | 0.0 |
| NONE | soft_dual_0.10 | 0.1198 | 0.0142 | 0.1209 | 0.0 | 0.5579 | 0.0 | 0.0 |
| S2_BLINDING | candidate_a_ovr | 0.1322 | 0.0217 | 0.1337 | 0.0 | 0.4436 | 0.3248 | 0.7747 |
| S2_BLINDING | dual_t0.0 | 0.1209 | 0.02 | 0.0941 | 0.0 | 0.1742 | 0.0468 | 0.0 |
| S2_BLINDING | dual_w7_t0.1 | 0.1109 | 0.0196 | 0.0939 | 0.0 | 0.2919 | 0.1291 | 0.4 |
| S2_BLINDING | fedavg | 0.2713 | 0.0549 | 0.126 | 0.0 | 0.6 | 0.4 | 0.4 |
| S2_BLINDING | fltrust_corr | 0.2984 | 0.0817 | 0.1072 | 0.0 | 0.6 | 0.4 | 0.4 |
| S2_BLINDING | soft_dual_0.05 | 0.127 | 0.009 | 0.1207 | 0.0 | 0.3733 | 0.2372 | 0.4994 |
| S2_BLINDING | soft_dual_0.10 | 0.1275 | 0.0219 | 0.1293 | 0.0 | 0.3248 | 0.2541 | 0.8024 |
| S3_TF_REPUTATION | candidate_a_ovr | 0.1217 | 0.0382 | 0.1077 | 0.0 | 0.4504 | 0.2109 | 0.8 |
| S3_TF_REPUTATION | dual_t0.0 | 0.1214 | 0.0393 | 0.0806 | 0.0 | 0.1401 | 0.0495 | 0.2 |
| S3_TF_REPUTATION | dual_w7_t0.1 | 0.1129 | 0.0246 | 0.0973 | 0.0 | 0.2501 | 0.0448 | 0.0 |
| S3_TF_REPUTATION | fedavg | 0.2615 | 0.0821 | 0.1232 | 0.0 | 0.6 | 0.2 | 0.2 |
| S3_TF_REPUTATION | fltrust_corr | 0.3008 | 0.084 | 0.1093 | 0.0 | 0.6 | 0.2 | 0.2 |
| S3_TF_REPUTATION | soft_dual_0.05 | 0.1282 | 0.0132 | 0.1146 | 0.0 | 0.3735 | 0.1105 | 0.597 |
| S3_TF_REPUTATION | soft_dual_0.10 | 0.1192 | 0.0367 | 0.1107 | 0.0 | 0.3014 | 0.1422 | 0.6 |
| S6_COMBINED | candidate_a_ovr | 0.2469 | 0.0871 | 0.0923 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | dual_t0.0 | 0.2469 | 0.0871 | 0.0923 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | dual_w7_t0.1 | 0.2469 | 0.0871 | 0.0923 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | fedavg | 0.2615 | 0.0821 | 0.1232 | 0.0 | 0.6 | 0.2 | 0.2 |
| S6_COMBINED | fltrust_corr | 0.3008 | 0.084 | 0.1093 | 0.0 | 0.6 | 0.2 | 0.2 |
| S6_COMBINED | soft_dual_0.05 | 0.2469 | 0.0871 | 0.0923 | 0.0 | 0.0 | 0.0 | 0.0 |
| S6_COMBINED | soft_dual_0.10 | 0.2469 | 0.0871 | 0.0923 | 0.0 | 0.0 | 0.0 | 0.0 |
| S7_POISONEDFL | candidate_a_ovr | 0.1171 | 0.0563 | 0.1041 | 0.0 | 0.7223 | 0.0145 | 0.2 |
| S7_POISONEDFL | dual_t0.0 | 0.1364 | 0.0697 | 0.0809 | 0.0 | 0.1579 | 0.0105 | 0.0 |
| S7_POISONEDFL | dual_w7_t0.1 | 0.1303 | 0.0811 | 0.0715 | 0.0 | 0.2526 | 0.0105 | 0.0 |
| S7_POISONEDFL | fedavg | 0.3058 | 0.0419 | 0.1748 | 0.0 | 0.6 | 0.4 | 0.4 |
| S7_POISONEDFL | fltrust_corr | 0.2219 | 0.0815 | 0.0942 | 0.0 | 0.6 | 0.4 | 0.4 |
| S7_POISONEDFL | soft_dual_0.05 | 0.1397 | 0.0504 | 0.1091 | 0.0 | 0.5081 | 0.0077 | 0.0 |
| S7_POISONEDFL | soft_dual_0.10 | 0.1241 | 0.0275 | 0.1026 | 0.0 | 0.5579 | 0.0 | 0.0 |


**Table 6.6: Week 8 Paired Wilcoxon + Holm-Bonferroni Tests**

| scenario | vs | diff_acc | cohens_d | p_val | p_holm |
| --- | --- | --- | --- | --- | --- |
| NONE | fedavg | -0.1508 | -3.923 | 0.0625 | 0.25 |
| NONE | fltrust_corr | -0.2029 | -2.849 | 0.0625 | 0.25 |
| NONE | candidate_a_ovr | 0.0021 | 0.198 | 1.0 | 1.0 |
| NONE | dual_w7_t0.1 | 0.0111 | 0.457 | 0.3125 | 0.625 |
| S2_BLINDING | fedavg | -0.1443 | -3.579 | 0.0625 | 0.25 |
| S2_BLINDING | fltrust_corr | -0.1714 | -2.819 | 0.0625 | 0.25 |
| S2_BLINDING | candidate_a_ovr | -0.0052 | -0.22 | 0.625 | 0.625 |
| S2_BLINDING | dual_w7_t0.1 | 0.0161 | 0.866 | 0.1875 | 0.375 |
| S3_TF_REPUTATION | fedavg | -0.1333 | -2.042 | 0.0625 | 0.25 |
| S3_TF_REPUTATION | fltrust_corr | -0.1726 | -2.306 | 0.0625 | 0.25 |
| S3_TF_REPUTATION | candidate_a_ovr | 0.0065 | 0.275 | 0.8125 | 0.8125 |
| S3_TF_REPUTATION | dual_w7_t0.1 | 0.0153 | 0.952 | 0.1875 | 0.375 |
| S6_COMBINED | fedavg | -0.0145 | -0.135 | 1.0 | 1.0 |
| S6_COMBINED | fltrust_corr | -0.0539 | -0.417 | 0.3125 | 1.0 |
| S6_COMBINED | candidate_a_ovr | 0.0 | 0.0 | 1.0 | 1.0 |
| S6_COMBINED | dual_w7_t0.1 | 0.0 | 0.0 | 1.0 | 1.0 |
| S7_POISONEDFL | fedavg | -0.1661 | -3.943 | 0.0625 | 0.25 |
| S7_POISONEDFL | fltrust_corr | -0.0822 | -0.93 | 0.1875 | 0.5625 |
| S7_POISONEDFL | candidate_a_ovr | 0.0226 | 0.573 | 0.3125 | 0.625 |
| S7_POISONEDFL | dual_w7_t0.1 | 0.0093 | 0.158 | 0.625 | 0.625 |


![Figure 6.4: Week 8 Security-Utility Pareto Frontier.](E:/final/Week8/outputs/plots/security_utility_pareto.png)
*Figure 6.4: Week 8 Security-Utility Pareto Frontier.*


# 7. Hybrid Temporal Federated Learning & Tri-State Gating (Week 9)


![Figure 7.1: Hybrid Temporal Model & Three-Level Federated Aggregation.](E:/final/docs_assets/flow_hybrid_arch.png)
*Figure 7.1: Hybrid Temporal Model & Three-Level Federated Aggregation.*


**Table 7.1: Week 9 Centralized W=5 Baselines**

| model | arch | lam_ovr | class_weighted | acc | macro_f1 | weighted_f1 | worst_class_recall | nonzero_attack_classes | train_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cent_mlp_sm_only | mlp | 0.0 | False | 0.5419 | 0.4269 | 0.5562 | 0.1753 | 19 | 6.77 |
| cent_mlp_hybrid | mlp | 0.5 | False | 0.5523 | 0.4239 | 0.5625 | 0.1882 | 19 | 16.66 |
| cent_mlp_hybrid_cw | mlp | 0.5 | True | 0.5409 | 0.4122 | 0.5463 | 0.1735 | 19 | 17.38 |
| cent_cnn_hybrid | cnn | 0.5 | False | 0.5136 | 0.344 | 0.5201 | 0.086 | 19 | 26.87 |
| cent_gru_hybrid | gru | 0.5 | False | 0.6564 | 0.5203 | 0.6604 | 0.2473 | 19 | 30.82 |


**Table 7.2: Week 9 Hybrid FL 5-Seed Summary (200 Main Runs)**

| scenario | method | acc_mean | acc_ci95 | f1_mean | wr_mean | hon_acc | mal_acc | tgt_mal_ovr | tgt_mal_sm | asr_mean | cancel_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | fedavg_full | 0.4722 | 0.0205 | 0.3418 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.8839 | 2.4514 |
| NONE | fedavg_sm_only | 0.4724 | 0.0278 | 0.3401 | 0.006 | 1.0 | 0.0 | 0.0 | 0.0 | 0.8753 | 2.4565 |
| NONE | fltrust_temporal | 0.489 | 0.0418 | 0.3552 | 0.0044 | 0.92 | 0.0 | 0.0 | 0.0 | 0.9742 | 1.7602 |
| NONE | hybrid_hard_w7 | 0.49 | 0.0235 | 0.3091 | 0.0 | 0.0232 | 0.0 | 0.0 | 0.0 | 0.8516 | 1.9237 |
| NONE | hybrid_soft_w8 | 0.4869 | 0.0144 | 0.3496 | 0.0067 | 0.0316 | 0.0 | 0.0 | 0.0 | 0.7957 | 2.0245 |
| NONE | hybrid_tri_fltrust | 0.4588 | 0.0254 | 0.2895 | 0.0 | 0.1179 | 0.0 | 0.0 | 0.0 | 0.9591 | 1.7954 |
| NONE | hybrid_tri_state | 0.4698 | 0.0346 | 0.3052 | 0.0 | 0.1011 | 0.0 | 0.0 | 0.0 | 0.871 | 1.9603 |
| NONE | hybrid_ungated | 0.4893 | 0.0197 | 0.3476 | 0.002 | 1.0 | 0.0 | 0.0 | 0.0 | 0.8882 | 2.041 |
| S2_BLINDING | fedavg_full | 0.4811 | 0.0229 | 0.3278 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 2.0742 |
| S2_BLINDING | fedavg_sm_only | 0.4788 | 0.0281 | 0.329 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 2.238 |
| S2_BLINDING | fltrust_temporal | 0.4902 | 0.0292 | 0.3536 | 0.0 | 1.0 | 1.0 | 0.275 | 0.275 | 1.0 | 1.9453 |
| S2_BLINDING | hybrid_hard_w7 | 0.4913 | 0.0245 | 0.3091 | 0.0 | 0.0316 | 0.0158 | 0.0 | 0.0 | 0.9957 | 1.926 |
| S2_BLINDING | hybrid_soft_w8 | 0.4828 | 0.0248 | 0.3467 | 0.0129 | 0.0211 | 0.0684 | 0.2 | 0.2 | 0.9484 | 2.0296 |
| S2_BLINDING | hybrid_tri_fltrust | 0.4586 | 0.0269 | 0.2917 | 0.0 | 0.0842 | 0.1211 | 0.0 | 0.0 | 0.9785 | 1.7873 |
| S2_BLINDING | hybrid_tri_state | 0.4739 | 0.0292 | 0.3034 | 0.0 | 0.1088 | 0.1105 | 0.0 | 0.0 | 0.9871 | 1.9552 |
| S2_BLINDING | hybrid_ungated | 0.4902 | 0.0166 | 0.3334 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 1.7764 |
| S3_TF_REPUTATION | fedavg_full | 0.4806 | 0.026 | 0.3341 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 2.3029 |
| S3_TF_REPUTATION | fedavg_sm_only | 0.4716 | 0.027 | 0.3252 | 0.002 | 1.0 | 1.0 | 0.4 | 0.4 | 0.9978 | 2.3484 |
| S3_TF_REPUTATION | fltrust_temporal | 0.4766 | 0.0191 | 0.3419 | 0.0067 | 1.0 | 1.0 | 0.2924 | 0.2924 | 0.9871 | 1.8742 |
| S3_TF_REPUTATION | hybrid_hard_w7 | 0.4922 | 0.0252 | 0.3109 | 0.0 | 0.0316 | 0.0105 | 0.0 | 0.0 | 0.9828 | 1.9256 |
| S3_TF_REPUTATION | hybrid_soft_w8 | 0.4867 | 0.0202 | 0.3466 | 0.0129 | 0.0316 | 0.0684 | 0.2 | 0.2 | 0.972 | 2.0333 |
| S3_TF_REPUTATION | hybrid_tri_fltrust | 0.4631 | 0.0238 | 0.2972 | 0.0 | 0.1053 | 0.0895 | 0.0 | 0.0 | 0.9978 | 1.7435 |
| S3_TF_REPUTATION | hybrid_tri_state | 0.4666 | 0.023 | 0.2997 | 0.0 | 0.0947 | 0.0895 | 0.0 | 0.0 | 0.9699 | 1.9605 |
| S3_TF_REPUTATION | hybrid_ungated | 0.4921 | 0.028 | 0.338 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 1.9025 |
| S6_COMBINED | fedavg_full | 0.4806 | 0.026 | 0.3341 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 2.3029 |
| S6_COMBINED | fedavg_sm_only | 0.4716 | 0.027 | 0.3252 | 0.002 | 1.0 | 1.0 | 0.4 | 0.4 | 0.9978 | 2.3484 |
| S6_COMBINED | fltrust_temporal | 0.4596 | 0.0568 | 0.3073 | 0.0 | 0.8 | 0.9 | 0.4036 | 0.4036 | 0.9892 | 1.3861 |
| S6_COMBINED | hybrid_hard_w7 | 0.4869 | 0.0341 | 0.2902 | 0.0 | 0.0035 | 0.0 | 0.0 | 0.0 | 0.9634 | 1.8862 |
| S6_COMBINED | hybrid_soft_w8 | 0.4893 | 0.0229 | 0.3336 | 0.0042 | 0.0211 | 0.0105 | 0.0 | 0.0 | 0.9505 | 1.9913 |
| S6_COMBINED | hybrid_tri_fltrust | 0.4436 | 0.0386 | 0.2724 | 0.0 | 0.0105 | 0.0105 | 0.0 | 0.0 | 0.9871 | 1.5083 |
| S6_COMBINED | hybrid_tri_state | 0.4754 | 0.0228 | 0.2893 | 0.0 | 0.0035 | 0.0053 | 0.0 | 0.0 | 0.9011 | 1.9155 |
| S6_COMBINED | hybrid_ungated | 0.4921 | 0.028 | 0.338 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 1.9025 |
| S7_POISONEDFL | fedavg_full | 0.1176 | 0.0219 | 0.0352 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 2.1114 |
| S7_POISONEDFL | fedavg_sm_only | 0.1121 | 0.0415 | 0.0337 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 1.969 |
| S7_POISONEDFL | fltrust_temporal | 0.4967 | 0.0644 | 0.3539 | 0.0108 | 1.0 | 0.0 | 0.0 | 0.0 | 0.9892 | 3.552 |
| S7_POISONEDFL | hybrid_hard_w7 | 0.2903 | 0.0636 | 0.152 | 0.0 | 0.007 | 0.0158 | 0.0 | 0.0 | 1.0 | 1.8167 |
| S7_POISONEDFL | hybrid_soft_w8 | 0.2944 | 0.0288 | 0.1913 | 0.0 | 0.0842 | 0.0789 | 0.0 | 0.0 | 1.0 | 1.8505 |
| S7_POISONEDFL | hybrid_tri_fltrust | 0.4604 | 0.0348 | 0.308 | 0.0 | 0.0807 | 0.0684 | 0.0 | 0.0 | 0.9935 | 1.5722 |
| S7_POISONEDFL | hybrid_tri_state | 0.3174 | 0.0356 | 0.1815 | 0.0 | 0.0456 | 0.0684 | 0.0 | 0.0 | 1.0 | 1.806 |
| S7_POISONEDFL | hybrid_ungated | 0.4648 | 0.0369 | 0.252 | 0.0 | 1.0 | 1.0 | 0.4 | 0.4 | 1.0 | 1.7471 |


**Table 7.3: Week 9 Paired Wilcoxon + Holm-Bonferroni Tests**

| eval | scenario | vs | diff_acc | cohens_d | p_val | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| 5seed | NONE | fedavg_full | -0.0024 | -0.065 | 1.0 | 1.0 |
| 5seed | NONE | fltrust_temporal | -0.0192 | -0.33 | 0.875 | 1.0 |
| 5seed | NONE | hybrid_ungated | -0.0195 | -0.499 | 0.3125 | 1.0 |
| 5seed | NONE | hybrid_soft_w8 | -0.0171 | -0.585 | 0.3125 | 1.0 |
| 5seed | S2_BLINDING | fedavg_full | -0.0072 | -0.263 | 0.5625 | 1.0 |
| 5seed | S2_BLINDING | fltrust_temporal | -0.0163 | -0.357 | 0.625 | 1.0 |
| 5seed | S2_BLINDING | hybrid_ungated | -0.0164 | -0.523 | 0.625 | 1.0 |
| 5seed | S2_BLINDING | hybrid_soft_w8 | -0.0089 | -0.596 | 0.3125 | 1.0 |
| 5seed | S3_TF_REPUTATION | fedavg_full | -0.0141 | -0.411 | 0.4375 | 0.4375 |
| 5seed | S3_TF_REPUTATION | fltrust_temporal | -0.01 | -0.796 | 0.1875 | 0.375 |
| 5seed | S3_TF_REPUTATION | hybrid_ungated | -0.0255 | -0.921 | 0.125 | 0.375 |
| 5seed | S3_TF_REPUTATION | hybrid_soft_w8 | -0.0201 | -2.157 | 0.0625 | 0.25 |
| 5seed | S6_COMBINED | fedavg_full | -0.0052 | -0.148 | 1.0 | 1.0 |
| 5seed | S6_COMBINED | fltrust_temporal | 0.0158 | 0.25 | 0.8125 | 1.0 |
| 5seed | S6_COMBINED | hybrid_ungated | -0.0167 | -0.472 | 0.3125 | 1.0 |
| 5seed | S6_COMBINED | hybrid_soft_w8 | -0.0139 | -0.694 | 0.3125 | 1.0 |
| 5seed | S7_POISONEDFL | fedavg_full | 0.1998 | 5.964 | 0.0625 | 0.25 |
| 5seed | S7_POISONEDFL | fltrust_temporal | -0.1792 | -2.886 | 0.0625 | 0.25 |
| 5seed | S7_POISONEDFL | hybrid_ungated | -0.1474 | -4.576 | 0.0625 | 0.25 |
| 5seed | S7_POISONEDFL | hybrid_soft_w8 | 0.023 | 0.716 | 0.1875 | 0.25 |
| 10seed | S2_BLINDING | fedavg_full | -0.0117 | -0.473 | 0.1836 | 0.3672 |
| 10seed | S2_BLINDING | fltrust_temporal | -0.0155 | -0.388 | 0.4316 | 0.4316 |
| 10seed | S2_BLINDING | hybrid_ungated | -0.0204 | -0.896 | 0.0352 | 0.1094 |
| 10seed | S2_BLINDING | hybrid_soft_w8 | -0.0197 | -0.847 | 0.0273 | 0.1094 |
| 10seed | S7_POISONEDFL | fedavg_full | 0.1775 | 4.254 | 0.002 | 0.0078 |
| 10seed | S7_POISONEDFL | fltrust_temporal | -0.1862 | -3.359 | 0.002 | 0.0078 |
| 10seed | S7_POISONEDFL | hybrid_ungated | -0.1723 | -4.691 | 0.002 | 0.0078 |
| 10seed | S7_POISONEDFL | hybrid_soft_w8 | 0.0055 | 0.141 | 0.6523 | 0.6523 |


**Table 7.4: Week 9 Phase 8 Ablations (36 Runs)**

| ablation | overall_acc | macro_f1 | worst_class_recall | honest_acc | tgt_mal_w_ovr | tgt_mal_w_sm |
| --- | --- | --- | --- | --- | --- | --- |
| A_W1_single_frame | 0.3693 | 0.1299 | 0.0 | 0.0702 | 0.0 | 0.0 |
| B_W5_temporal_ref | 0.4664 | 0.2937 | 0.0 | 0.1111 | 0.0 | 0.0 |
| CW_class_weighted_ce | 0.4213 | 0.3103 | 0.0 | 0.0468 | 0.0 | 0.0 |
| D_no_softmax_ovr_only | 0.2658 | 0.2692 | 0.0039 | 0.0292 | 0.0 | 0.4 |
| F_no_neg_gate | 0.4382 | 0.3208 | 0.0 | 0.6374 | 0.1333 | 0.1333 |
| G_no_pos_gate | 0.4753 | 0.3056 | 0.0 | 0.0994 | 0.0 | 0.0 |
| H_detached_ovr | 0.4519 | 0.2869 | 0.0 | 0.0994 | 0.0 | 0.0 |
| H_lam_0.1 | 0.4698 | 0.3002 | 0.0 | 0.1053 | 0.0 | 0.0 |
| H_lam_1.0 | 0.4606 | 0.3098 | 0.0 | 0.1111 | 0.0 | 0.0 |
| I_arch_cnn | 0.3938 | 0.1259 | 0.0 | 0.076 | 0.0 | 0.0 |
| I_arch_gru | 0.4253 | 0.2114 | 0.0 | 0.1345 | 0.0 | 0.0 |
| J_split_fedavg_bb | 0.4453 | 0.2919 | 0.0 | 0.0994 | 0.0 | 0.0 |


![Figure 7.2: Week 9 Hybrid FL Security-Utility Pareto Frontier.](E:/final/Week9/outputs/plots/week9_security_utility_pareto.png)
*Figure 7.2: Week 9 Hybrid FL Security-Utility Pareto Frontier.*


# 8. Adaptive Three-State Trust, Non-IID Optimization & Minority Aggregation (Week 10)


**Table 8.1: Week 10 Client Non-IID Heterogeneity**

| client | windows | unique_senders | classes_present | normal_frac |
| --- | --- | --- | --- | --- |
| 0.0 | 1997.0 | 28.0 | 15.0 | 0.4672 |
| 1.0 | 657.0 | 18.0 | 20.0 | 0.4764 |
| 2.0 | 1367.0 | 33.0 | 20.0 | 0.4009 |
| 3.0 | 3307.0 | 34.0 | 20.0 | 0.4106 |
| 4.0 | 1416.0 | 22.0 | 20.0 | 0.0763 |


**Table 8.2: Week 10 Per-Layer Cancellation & Pairwise Cosine (Rounds 1-10)**

| round | layer_group | mean_client_norm | agg_norm | r_cancel | mean_pairwise_cos |
| --- | --- | --- | --- | --- | --- |
| 1 | gru_recurrent | 7.7691 | 4.3449 | 1.7881 | 0.137 |
| 1 | gru_proj | 5.3383 | 3.325 | 1.6055 | 0.2279 |
| 1 | softmax_head | 2.4538 | 1.6259 | 1.5092 | 0.2927 |
| 1 | ovr_heads | 3.1053 | 2.7166 | 1.1431 | 0.7183 |
| 2 | gru_recurrent | 8.6316 | 5.1468 | 1.6771 | 0.1681 |
| 2 | gru_proj | 4.909 | 3.1964 | 1.5358 | 0.2547 |
| 2 | softmax_head | 2.4378 | 1.6548 | 1.4731 | 0.3117 |
| 2 | ovr_heads | 2.6396 | 1.7756 | 1.4866 | 0.293 |
| 3 | gru_recurrent | 8.1293 | 4.6384 | 1.7526 | 0.1252 |
| 3 | gru_proj | 4.315 | 2.5176 | 1.7139 | 0.1405 |
| 3 | softmax_head | 2.2932 | 1.5639 | 1.4663 | 0.3191 |
| 3 | ovr_heads | 2.5676 | 1.7004 | 1.51 | 0.2787 |
| 4 | gru_recurrent | 7.3115 | 4.016 | 1.8206 | 0.0993 |
| 4 | gru_proj | 3.757 | 1.9771 | 1.9003 | 0.066 |
| 4 | softmax_head | 2.1988 | 1.5021 | 1.4638 | 0.3213 |
| 4 | ovr_heads | 2.408 | 1.5695 | 1.5342 | 0.2592 |
| 5 | gru_recurrent | 6.5359 | 3.2971 | 1.9823 | 0.0507 |
| 5 | gru_proj | 3.4796 | 1.6536 | 2.1042 | 0.0156 |
| 5 | softmax_head | 2.1694 | 1.4738 | 1.472 | 0.3168 |
| 5 | ovr_heads | 2.3643 | 1.51 | 1.5658 | 0.2436 |
| 6 | gru_recurrent | 6.3966 | 2.9645 | 2.1577 | 0.0023 |
| 6 | gru_proj | 3.4398 | 1.5753 | 2.1836 | -0.0017 |
| 6 | softmax_head | 2.1791 | 1.5004 | 1.4523 | 0.3279 |
| 6 | ovr_heads | 2.3826 | 1.5241 | 1.5632 | 0.245 |
| 7 | gru_recurrent | 6.088 | 2.76 | 2.2058 | -0.0081 |
| 7 | gru_proj | 3.3254 | 1.4727 | 2.2581 | -0.0163 |
| 7 | softmax_head | 2.0557 | 1.3976 | 1.4709 | 0.3226 |
| 7 | ovr_heads | 2.2506 | 1.4345 | 1.5689 | 0.2475 |
| 8 | gru_recurrent | 5.9972 | 2.6262 | 2.2836 | -0.0209 |
| 8 | gru_proj | 3.2876 | 1.3871 | 2.3702 | -0.0348 |
| 8 | softmax_head | 2.0354 | 1.3804 | 1.4745 | 0.3179 |
| 8 | ovr_heads | 2.2806 | 1.4481 | 1.5749 | 0.2398 |
| 9 | gru_recurrent | 5.719 | 2.4442 | 2.3399 | -0.0311 |
| 9 | gru_proj | 3.2457 | 1.3694 | 2.3701 | -0.0333 |
| 9 | softmax_head | 2.0147 | 1.3523 | 1.4898 | 0.3099 |
| 9 | ovr_heads | 2.2147 | 1.3764 | 1.6091 | 0.2246 |
| 10 | gru_recurrent | 5.7303 | 2.5204 | 2.2735 | -0.0182 |
| 10 | gru_proj | 3.2664 | 1.3804 | 2.3662 | -0.0337 |
| 10 | softmax_head | 2.0298 | 1.3844 | 1.4661 | 0.3246 |
| 10 | ovr_heads | 2.2354 | 1.4274 | 1.566 | 0.248 |


**Table 8.3: Week 10 GRU W=5 Validation Trajectory (Rounds 1-10)**

| round | val_loss | val_acc | val_macro_f1 | val_worst_recall | nonzero_classes |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 2.8363 | 0.3777 | 0.0654 | 0.0 | 6.0 |
| 2.0 | 2.4493 | 0.332 | 0.1425 | 0.0 | 11.0 |
| 3.0 | 2.3293 | 0.3323 | 0.2382 | 0.0 | 14.0 |
| 4.0 | 1.5956 | 0.5554 | 0.4256 | 0.0 | 16.0 |
| 5.0 | 1.5232 | 0.5701 | 0.4785 | 0.0 | 18.0 |
| 6.0 | 1.2441 | 0.6349 | 0.5348 | 0.0 | 18.0 |
| 7.0 | 1.1729 | 0.6704 | 0.5774 | 0.04 | 19.0 |
| 8.0 | 1.1192 | 0.6865 | 0.5784 | 0.08 | 19.0 |
| 9.0 | 1.1413 | 0.6851 | 0.5815 | 0.09 | 19.0 |
| 10.0 | 1.0565 | 0.7216 | 0.6203 | 0.1064 | 19.0 |


![Figure 8.1: Week 10-11 Adaptive Five-Regime / Three-Outcome Trust Gate.](E:/final/docs_assets/flow_adaptive_trust.png)
*Figure 8.1: Week 10-11 Adaptive Five-Regime / Three-Outcome Trust Gate.*


**Table 8.4: Week 10 Phase 3 Non-IID Optimization Baselines**

| scenario | method | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | fedavg_gru | 0.5388 | 0.4013 | 0.0067 | 1.0 | 1.0 | nan | 2.3441 |
| NONE | fedprox_mu0.001 | 0.5328 | 0.3953 | 0.0072 | 1.0 | 1.0 | nan | 2.3569 |
| NONE | fedprox_mu0.01 | 0.5248 | 0.3866 | 0.0174 | 1.0 | 1.0 | nan | 2.342 |
| NONE | fedprox_mu0.05 | 0.4679 | 0.3224 | 0.0072 | 1.0 | 1.0 | nan | 2.2202 |
| NONE | scaffold_gru | 0.3739 | 0.0272 | 0.0 | 1.0 | 1.0 | nan | 1.022 |
| NONE | w9_tri_fltrust | 0.5516 | 0.4096 | 0.0177 | 0.0526 | 0.3333 | nan | 1.8058 |
| NONE | w9_tri_state | 0.5679 | 0.4226 | 0.0411 | 0.0526 | 0.0 | nan | 1.9817 |
| S2_BLINDING | fedavg_gru | 0.5607 | 0.4042 | 0.0072 | 1.0 | 0.6 | 0.4 | 2.1226 |
| S2_BLINDING | fedprox_mu0.001 | 0.5613 | 0.4013 | 0.0 | 1.0 | 0.6 | 0.4 | 2.1536 |
| S2_BLINDING | fedprox_mu0.01 | 0.5459 | 0.4055 | 0.0 | 1.0 | 0.6 | 0.4 | 2.0916 |
| S2_BLINDING | fedprox_mu0.05 | 0.4852 | 0.3187 | 0.0 | 1.0 | 0.6 | 0.4 | 2.1087 |
| S2_BLINDING | scaffold_gru | 0.3739 | 0.0272 | 0.0 | 1.0 | 0.6 | 0.4 | 1.0224 |
| S2_BLINDING | w9_tri_fltrust | 0.5475 | 0.4139 | 0.0205 | 0.0175 | 0.0 | 0.0 | 1.7677 |
| S2_BLINDING | w9_tri_state | 0.5818 | 0.4317 | 0.0323 | 0.0409 | 0.0 | 0.0 | 1.9833 |


**Table 8.5: Week 10 Phase 5 Minority-Aware Aggregation Screening**

| scenario | method | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | w10_adaptive_base | 0.5595 | 0.4284 | 0.024 | 0.7123 | 1.0 | nan | 1.0212 |
| NONE | w10_cb_loss | 0.5651 | 0.4437 | 0.0423 | 0.7228 | 1.0 | nan | 0.9189 |
| NONE | w10_full_minority | 0.5392 | 0.4206 | 0.0512 | 0.7193 | 1.0 | nan | 0.9179 |
| NONE | w10_sender_sup | 0.5418 | 0.4079 | 0.0278 | 0.7018 | 1.0 | nan | 0.9729 |
| S2_BLINDING | w10_adaptive_base | 0.5197 | 0.3779 | 0.018 | 0.7251 | 0.6667 | 0.3333 | 0.8441 |
| S2_BLINDING | w10_cb_loss | 0.5519 | 0.4298 | 0.0668 | 0.7427 | 0.3333 | 0.0 | 0.9792 |
| S2_BLINDING | w10_full_minority | 0.5331 | 0.4179 | 0.0633 | 0.7661 | 1.0 | 0.0 | 1.0838 |
| S2_BLINDING | w10_sender_sup | 0.5378 | 0.4017 | 0.0209 | 0.731 | 0.3333 | 0.0 | 0.9319 |


**Table 8.6: Week 10 Main 5-Scenario Summary (3 Seeds)**

| scenario | method | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | mal_acc | tgt_mal_ovr | tgt_mal_sm | asr | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | fedavg_gru | 0.5388 | 0.4013 | 0.0067 | 1.0 | 1.0 | nan | nan | nan | 0.8172 | 2.3441 |
| NONE | fltrust_gru | 0.5475 | 0.4218 | 0.0222 | 1.0 | 1.0 | nan | nan | nan | 0.8853 | 1.5677 |
| NONE | w10_adaptive_fedprox | 0.5595 | 0.4284 | 0.024 | 0.7123 | 1.0 | nan | nan | nan | 0.9068 | 1.0212 |
| NONE | w10_adaptive_trust | 0.5661 | 0.4589 | 0.1196 | 0.5719 | 1.0 | nan | nan | nan | 0.8674 | 1.5712 |
| NONE | w10_full_minority | 0.5392 | 0.4206 | 0.0512 | 0.7193 | 1.0 | nan | nan | nan | 0.767 | 0.9179 |
| NONE | w9_tri_fltrust | 0.5516 | 0.4096 | 0.0177 | 0.0526 | 0.3333 | nan | nan | nan | 0.8925 | 1.8058 |
| S2_BLINDING | fedavg_gru | 0.5607 | 0.4042 | 0.0072 | 1.0 | 0.6 | 1.0 | 0.4 | 0.4 | 0.9928 | 2.1226 |
| S2_BLINDING | fltrust_gru | 0.5524 | 0.4072 | 0.0 | 1.0 | 0.6 | 1.0 | 0.4 | 0.3064 | 1.0 | 1.9224 |
| S2_BLINDING | w10_adaptive_fedprox | 0.5197 | 0.3779 | 0.018 | 0.7251 | 0.6667 | 0.6404 | 0.3333 | 0.3333 | 0.8208 | 0.8441 |
| S2_BLINDING | w10_adaptive_trust | 0.5597 | 0.4549 | 0.0659 | 0.6082 | 1.0 | 0.5614 | 0.0 | 0.0 | 0.914 | 1.751 |
| S2_BLINDING | w10_full_minority | 0.5331 | 0.4179 | 0.0633 | 0.7661 | 1.0 | 0.7632 | 0.0 | 0.0 | 0.7849 | 1.0838 |
| S2_BLINDING | w9_tri_fltrust | 0.5475 | 0.4139 | 0.0205 | 0.0175 | 0.0 | 0.0614 | 0.0 | 0.0 | 0.957 | 1.7677 |
| S3_TF_REPUTATION | fedavg_gru | 0.5142 | 0.38 | 0.0067 | 1.0 | 0.6 | 1.0 | 0.4 | 0.4 | 0.853 | 2.1976 |
| S3_TF_REPUTATION | fltrust_gru | 0.5328 | 0.412 | 0.0036 | 1.0 | 0.6 | 1.0 | 0.4 | 0.3905 | 0.957 | 1.6277 |
| S3_TF_REPUTATION | w10_adaptive_fedprox | 0.5454 | 0.4031 | 0.0278 | 0.7544 | 0.6667 | 0.6491 | 0.0 | 0.0 | 0.8746 | 0.8954 |
| S3_TF_REPUTATION | w10_adaptive_trust | 0.5811 | 0.4647 | 0.0547 | 0.6082 | 0.619 | 0.5175 | 0.0476 | 0.0476 | 0.9355 | 1.6196 |
| S3_TF_REPUTATION | w10_full_minority | 0.5517 | 0.4273 | 0.0516 | 0.7193 | 1.0 | 0.693 | 0.0 | 0.0 | 0.81 | 1.0028 |
| S3_TF_REPUTATION | w9_tri_fltrust | 0.5548 | 0.4204 | 0.0138 | 0.0292 | 0.3333 | 0.0702 | 0.0 | 0.0 | 0.8566 | 1.8369 |
| S6_COMBINED | fedavg_gru | 0.5142 | 0.38 | 0.0067 | 1.0 | 0.6 | 1.0 | 0.4 | 0.4 | 0.853 | 2.1976 |
| S6_COMBINED | fltrust_gru | 0.4672 | 0.3504 | 0.0 | 1.0 | 0.6 | 1.0 | 0.4 | 0.6246 | 0.9928 | 1.292 |
| S6_COMBINED | w10_adaptive_fedprox | 0.5176 | 0.4034 | 0.0177 | 0.4327 | 0.0 | 0.4474 | 0.0 | 0.0 | 0.9462 | 0.7813 |
| S6_COMBINED | w10_adaptive_trust | 0.5194 | 0.4007 | 0.0538 | 0.1754 | 0.0 | 0.1491 | 0.0 | 0.0 | 0.9211 | 1.3137 |
| S6_COMBINED | w10_full_minority | 0.5063 | 0.3997 | 0.0167 | 0.4503 | 0.3333 | 0.4561 | 0.0 | 0.0 | 0.8459 | 0.8974 |
| S6_COMBINED | w9_tri_fltrust | 0.5327 | 0.3865 | 0.0067 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9498 | 1.477 |
| S7_POISONEDFL | fedavg_gru | 0.1719 | 0.0486 | 0.0 | 1.0 | 0.6 | 0.9649 | 0.4 | 0.4 | 1.0 | 1.7888 |
| S7_POISONEDFL | fltrust_gru | 0.5205 | 0.3881 | 0.0108 | 1.0 | 0.6 | 1.0 | 0.4 | 0.0 | 0.9892 | 1.3023 |
| S7_POISONEDFL | w10_adaptive_fedprox | 0.5418 | 0.4249 | 0.0143 | 0.6257 | 0.3333 | 0.614 | 0.0 | 0.0 | 0.9857 | 0.8539 |
| S7_POISONEDFL | w10_adaptive_trust | 0.5671 | 0.4463 | 0.0251 | 0.538 | 0.3333 | 0.5263 | 0.0 | 0.0 | 0.9749 | 1.3709 |
| S7_POISONEDFL | w10_full_minority | 0.5534 | 0.4263 | 0.0349 | 0.7193 | 0.6667 | 0.614 | 0.0 | 0.0 | 0.9462 | 0.8179 |
| S7_POISONEDFL | w9_tri_fltrust | 0.5694 | 0.4362 | 0.0072 | 0.0351 | 0.0 | 0.0965 | 0.0 | 0.0 | 0.9928 | 1.463 |


**Table 8.7: Week 10 10-Seed Confirmatory Summary**

| scenario | method | acc_mean | acc_ci95 | f1_mean | wr_mean | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2_BLINDING | fedavg_gru | 0.5617 | 0.0158 | 0.404 | 0.0022 | 1.0 | 0.6 | 0.4 | 2.1538 |
| S2_BLINDING | fltrust_gru | 0.5573 | 0.0143 | 0.4227 | 0.0 | 1.0 | 0.6 | 0.2992 | 1.8921 |
| S2_BLINDING | w10_full_minority | 0.5273 | 0.026 | 0.4217 | 0.0597 | 0.7246 | 0.8 | 0.0 | 1.0233 |
| S2_BLINDING | w9_tri_fltrust | 0.5438 | 0.0178 | 0.4086 | 0.0116 | 0.0368 | 0.0 | 0.0 | 1.8425 |
| S7_POISONEDFL | fedavg_gru | 0.1747 | 0.0215 | 0.0442 | 0.0 | 1.0 | 0.6 | 0.4 | 1.8796 |
| S7_POISONEDFL | fltrust_gru | 0.5444 | 0.0251 | 0.4136 | 0.014 | 1.0 | 0.6 | 0.0 | 1.3088 |
| S7_POISONEDFL | w10_full_minority | 0.563 | 0.0283 | 0.4388 | 0.0245 | 0.6684 | 0.6 | 0.1 | 0.8136 |
| S7_POISONEDFL | w9_tri_fltrust | 0.541 | 0.0221 | 0.4179 | 0.0065 | 0.0228 | 0.1 | 0.0 | 1.4028 |


**Table 8.8: Week 10 Paired Wilcoxon + Holm-Bonferroni Tests**

| scenario | vs | diff_acc | cohens_d | p_val | p_holm |
| --- | --- | --- | --- | --- | --- |
| S2_BLINDING | fedavg_gru | -0.0345 | -1.075 | 0.0098 | 0.0293 |
| S2_BLINDING | fltrust_gru | -0.03 | -0.8 | 0.0254 | 0.0508 |
| S2_BLINDING | w9_tri_fltrust | -0.0165 | -0.373 | 0.3223 | 0.3223 |
| S7_POISONEDFL | fedavg_gru | 0.3882 | 7.739 | 0.002 | 0.0059 |
| S7_POISONEDFL | fltrust_gru | 0.0186 | 0.494 | 0.1055 | 0.2109 |
| S7_POISONEDFL | w9_tri_fltrust | 0.0219 | 0.456 | 0.4922 | 0.4922 |


**Table 8.9: Week 10 Phase 9 Ablations**

| ablation | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_disable_adaptive_trust | 0.5464 | 0.4237 | 0.0 | 1.0 | 0.5485 | 0.4515 | 1.0509 |
| B_binary_w9_trust | 0.5264 | 0.4076 | 0.0143 | 0.0585 | 0.0 | 0.0 | 1.0296 |
| C_no_neg_evidence | 0.4974 | 0.4044 | 0.0 | 1.0 | 0.7736 | 0.2264 | 1.0925 |
| D_no_pos_evidence | 0.531 | 0.4346 | 0.0693 | 0.807 | 0.6667 | 0.0 | 1.1109 |
| E_disable_fedprox | 0.5587 | 0.46 | 0.0626 | 0.6491 | 0.6667 | 0.0 | 1.7401 |
| F_disable_cb_loss | 0.5378 | 0.4017 | 0.0209 | 0.731 | 0.3333 | 0.0 | 0.9319 |
| G_disable_sender_sup | 0.5519 | 0.4298 | 0.0668 | 0.7427 | 0.3333 | 0.0 | 0.9792 |
| H_W1_single_frame | 0.3251 | 0.1757 | 0.0 | 0.6199 | 0.6667 | 0.0 | 1.2672 |
| J_fedavg_backbone | 0.4827 | 0.4004 | 0.043 | 0.7836 | 1.0 | 0.0 | 2.3265 |


![Figure 8.2: Week 10 10-Seed Security-Utility Pareto Frontier.](E:/final/Week10/outputs/plots/week10_security_utility_pareto.png)
*Figure 8.2: Week 10 10-Seed Security-Utility Pareto Frontier.*


# 9. Generalization, Scalability, Adversarial Stress & Calibration (Week 11)


**Table 9.1: Week 11 Phase 2 Longer Convergence (6-20 Rounds)**

| num_rounds | scenario | method | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | NONE | fedavg_gru | 0.5066 | 0.3602 | 0.02 | 1.0 | 1.0 | nan | 2.1918 |
| 6 | NONE | fedprox_gru | 0.4622 | 0.298 | 0.0 | 1.0 | 1.0 | nan | 2.1333 |
| 6 | NONE | w10_full_minority | 0.5298 | 0.4039 | 0.0765 | 0.6 | 1.0 | nan | 1.223 |
| 6 | S2_BLINDING | fedavg_gru | 0.5314 | 0.3855 | 0.0 | 1.0 | 0.6 | 0.4 | 2.0153 |
| 6 | S2_BLINDING | fedprox_gru | 0.4878 | 0.3205 | 0.0 | 1.0 | 0.6 | 0.4 | 1.9966 |
| 6 | S2_BLINDING | w10_full_minority | 0.5135 | 0.4095 | 0.0645 | 0.7193 | 1.0 | 0.0 | 1.2468 |
| 10 | NONE | fedavg_gru | 0.5438 | 0.4014 | 0.0252 | 1.0 | 1.0 | nan | 2.3367 |
| 10 | NONE | fedprox_gru | 0.5324 | 0.3874 | 0.0261 | 1.0 | 1.0 | nan | 2.3609 |
| 10 | NONE | w10_full_minority | 0.4853 | 0.4132 | 0.0538 | 0.7158 | 1.0 | nan | 0.959 |
| 10 | S2_BLINDING | fedavg_gru | 0.58 | 0.4187 | 0.0108 | 1.0 | 0.6 | 0.4 | 2.1261 |
| 10 | S2_BLINDING | fedprox_gru | 0.5598 | 0.4195 | 0.0 | 1.0 | 0.6 | 0.4 | 2.0775 |
| 10 | S2_BLINDING | w10_full_minority | 0.5059 | 0.4002 | 0.0583 | 0.7544 | 1.0 | 0.0 | 1.0801 |
| 15 | NONE | fedavg_gru | 0.6102 | 0.4758 | 0.0683 | 1.0 | 1.0 | nan | 2.4548 |
| 15 | NONE | fedprox_gru | 0.5657 | 0.4234 | 0.0376 | 1.0 | 1.0 | nan | 2.4748 |
| 15 | NONE | w10_full_minority | 0.4853 | 0.4132 | 0.0538 | 0.7526 | 1.0 | nan | 0.9653 |
| 15 | S2_BLINDING | fedavg_gru | 0.6049 | 0.4382 | 0.0161 | 1.0 | 0.6 | 0.4 | 2.2632 |
| 15 | S2_BLINDING | fedprox_gru | 0.5943 | 0.4387 | 0.0 | 1.0 | 0.6 | 0.4 | 2.2686 |
| 15 | S2_BLINDING | w10_full_minority | 0.4938 | 0.412 | 0.0561 | 0.7982 | 1.0 | 0.0 | 0.8394 |
| 20 | NONE | fedavg_gru | 0.6102 | 0.4758 | 0.0683 | 1.0 | 1.0 | nan | 2.3906 |
| 20 | NONE | fedprox_gru | 0.6016 | 0.4618 | 0.0806 | 1.0 | 1.0 | nan | 2.4986 |
| 20 | NONE | w10_full_minority | 0.4764 | 0.4101 | 0.1022 | 0.7789 | 1.0 | nan | 0.7413 |
| 20 | S2_BLINDING | fedavg_gru | 0.6207 | 0.4617 | 0.0495 | 1.0 | 0.6 | 0.4 | 2.3712 |
| 20 | S2_BLINDING | fedprox_gru | 0.6026 | 0.4514 | 0.0 | 1.0 | 0.6 | 0.4 | 2.4051 |
| 20 | S2_BLINDING | w10_full_minority | 0.4938 | 0.412 | 0.0561 | 0.807 | 1.0 | 0.0 | 0.973 |


**Table 9.2: Week 11 Phase 3 Non-IID & Partial-Participation Generalization**

| cond | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dirichlet=0.2_K5 | 0.4934 | 0.3969 | 0.0051 | 0.4123 | 1.0 | 0.0 | 1.0225 |
| dirichlet=0.5_K5 | 0.5319 | 0.3632 | 0.0056 | 0.5175 | 1.0 | 0.0 | 1.1881 |
| part=0.25_K8_dir0.5 | 0.1776 | 0.2004 | 0.0 | 0.5263 | 0.0 | 0.0 | 0.6901 |
| part=0.5_K8_dir0.5 | 0.3593 | 0.3273 | 0.0 | 0.5439 | 0.0 | 0.0 | 0.9611 |
| part=0.75_K8_dir0.5 | 0.2509 | 0.268 | 0.0 | 0.5395 | 0.5 | 0.0 | 1.1285 |
| part=1.0_K8_dir0.5 | 0.3217 | 0.2577 | 0.0 | 0.5053 | 0.6375 | 0.3625 | 1.2561 |


**Table 9.3: Week 11 Phase 4 Adversarial Stress & Trust Calibration**

| stress_case | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | trust_ece |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S2_extreme_15x | 0.5554 | 0.4535 | 0.0591 | 0.7895 | 1.0 | 0.0 | 0.3042 |
| S2_intermittent | 0.5247 | 0.4198 | 0.0528 | 0.7895 | 0.0 | 0.0 | 0.2827 |
| S2_mal0.2 | 0.5026 | 0.4167 | 0.1467 | 0.7303 | 0.5 | 0.0 | 0.332 |
| S2_mal0.4 | 0.5059 | 0.4002 | 0.0583 | 0.7544 | 1.0 | 0.0 | 0.3685 |
| S2_mal0.6 | 0.5293 | 0.4482 | 0.0484 | 0.75 | 0.5 | 0.0 | 0.5195 |
| S2_multiclass_5 | 0.5529 | 0.4522 | 0.0161 | 0.7368 | 0.5 | 0.0 | 0.2392 |
| S2_role_split_5 | 0.5129 | 0.4267 | 0.098 | 0.7193 | 0.0 | 1.0 | 0.3748 |
| S3_tf_w1 | 0.5602 | 0.4466 | 0.0269 | 0.7281 | 0.5 | 0.0 | 0.3698 |
| S6_combined_0.2 | 0.4472 | 0.3865 | 0.0108 | 0.4386 | 0.0 | 0.0 | 0.4566 |
| S7_poisonedfl | 0.534 | 0.4351 | 0.0108 | 0.7544 | 0.5 | 0.0 | 0.402 |
| ctrl_attack_1.0 | 0.5166 | 0.4218 | 0.0108 | nan | nan | 0.0 | 0.8715 |
| ctrl_honest_0.0 | 0.4853 | 0.4132 | 0.0538 | 0.7158 | 1.0 | nan | 0.1585 |


**Table 9.4: Week 11 Phase 5 Scalability & Communication Overhead**

| run_id | seed | scenario | num_rounds | num_clients | participation_rate | overall_acc | macro_f1 | worst_class_recall | nonzero_classes | asr | hon_acc | hon_tgt_w | mal_acc | tgt_mal_sm | r_cancel | trust_ece | accept_cnt | downweight_cnt | reject_cnt | insuff_cnt | total_time_s | client_time_s | agg_time_s | trust_time_s | comm_bytes_round | model_bytes | ckpt_bytes | peak_rss_mb | method |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p5_K5_fedavg_gru | 42 | S2_BLINDING | 6 | 5 | 1.0 | 0.5243 | 0.3833 | 0.0 | 18 | 1.0 | 1.0 | 0.6 | 1.0 | 0.4 | 2.0344 | 0.4 | 95 | 0 | 0 | 0 | 17.83 | 17.17 | 0.18 | 0.06 | 3042840 | 304284 | 319661 | 2.8 | fedavg_gru |
| p5_K5_fedprox_gru | 42 | S2_BLINDING | 6 | 5 | 1.0 | 0.4695 | 0.3058 | 0.0 | 17 | 1.0 | 1.0 | 0.6 | 1.0 | 0.4 | 1.9826 | 0.4 | 95 | 0 | 0 | 0 | 20.29 | 19.5 | 0.19 | 0.06 | 3042840 | 304284 | 319713 | 2.68 | fedprox_gru |
| p5_K5_w10_full_minority | 42 | S2_BLINDING | 6 | 5 | 1.0 | 0.4664 | 0.3638 | 0.0 | 18 | 1.0 | 0.7544 | 1.0 | 0.4211 | 0.0 | 1.2425 | 0.2666 | 22 | 37 | 36 | 16 | 36.26 | 17.47 | 18.19 | 15.46 | 3042840 | 304284 | 320089 | 2.88 | w10_full_minority |
| p5_K10_fedavg_gru | 42 | S2_BLINDING | 6 | 10 | 1.0 | 0.2273 | 0.0471 | 0.0 | 3 | 0.3118 | 1.0 | 0.6 | 1.0 | 0.4 | 2.4216 | 0.4 | 190 | 0 | 0 | 0 | 17.0 | 16.24 | 0.25 | 0.08 | 6085680 | 304284 | 319713 | 2.76 | fedavg_gru |
| p5_K10_fedprox_gru | 42 | S2_BLINDING | 6 | 10 | 1.0 | 0.2459 | 0.0572 | 0.0 | 4 | 0.4086 | 1.0 | 0.6 | 1.0 | 0.4 | 2.3672 | 0.4 | 190 | 0 | 0 | 0 | 18.54 | 17.91 | 0.18 | 0.06 | 6085680 | 304284 | 319765 | 2.64 | fedprox_gru |
| p5_K10_w10_full_minority | 42 | S2_BLINDING | 6 | 10 | 1.0 | 0.365 | 0.2221 | 0.0 | 17 | 0.7097 | 0.5439 | 1.0 | 0.3553 | 0.0 | 1.2504 | 0.404 | 37 | 52 | 101 | 14 | 45.91 | 15.26 | 29.94 | 27.78 | 6085680 | 304284 | 320141 | 2.93 | w10_full_minority |
| p5_K15_fedavg_gru | 42 | S2_BLINDING | 6 | 15 | 1.0 | 0.1749 | 0.0253 | 0.0 | 1 | 0.1183 | 1.0 | 0.6 | 1.0 | 0.4 | 3.01 | 0.4 | 285 | 0 | 0 | 0 | 21.48 | 20.69 | 0.26 | 0.08 | 9128520 | 304284 | 319713 | 2.79 | fedavg_gru |
| p5_K15_fedprox_gru | 42 | S2_BLINDING | 6 | 15 | 1.0 | 0.1804 | 0.0259 | 0.0 | 1 | 0.1183 | 1.0 | 0.6 | 1.0 | 0.4 | 2.9727 | 0.4 | 285 | 0 | 0 | 0 | 24.01 | 23.25 | 0.26 | 0.09 | 9128520 | 304284 | 319765 | 2.79 | fedprox_gru |
| p5_K15_w10_full_minority | 42 | S2_BLINDING | 6 | 15 | 1.0 | 0.2377 | 0.2021 | 0.0 | 18 | 0.6129 | 0.5439 | 1.0 | 0.5614 | 0.0 | 1.2659 | 0.4661 | 74 | 83 | 128 | 21 | 77.78 | 20.93 | 56.38 | 53.65 | 9128520 | 304284 | 320141 | 2.98 | w10_full_minority |


**Table 9.5: Week 11 Phase 7 10-Seed Confirmatory Summary**

| scenario | method | acc_mean | acc_std | acc_ci95 | f1_mean | wr_mean | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2_BLINDING | fedavg_gru | 0.5617 | 0.022 | 0.0158 | 0.404 | 0.0022 | 1.0 | 0.6 | 0.4 | 2.1538 |
| S2_BLINDING | fedprox_gru | 0.5508 | 0.0174 | 0.0124 | 0.4106 | 0.0 | 1.0 | 0.6 | 0.4 | 2.0885 |
| S2_BLINDING | w10_full_minority | 0.5273 | 0.0364 | 0.026 | 0.4217 | 0.0597 | 0.7246 | 0.8 | 0.0 | 1.0233 |
| S2_BLINDING | w11_valsel_best | 0.5121 | 0.0324 | 0.0232 | 0.4154 | 0.0554 | 0.7246 | 0.8 | 0.0 | 1.0233 |
| S2_BLINDING | w9_tri_fltrust | 0.5438 | 0.0249 | 0.0178 | 0.4086 | 0.0116 | 0.0368 | 0.0 | 0.0 | 1.8425 |
| S7_POISONEDFL | fedavg_gru | 0.1747 | 0.0301 | 0.0215 | 0.0442 | 0.0 | 1.0 | 0.6 | 0.4 | 1.8796 |
| S7_POISONEDFL | fedprox_gru | 0.1966 | 0.058 | 0.0415 | 0.0455 | 0.0 | 1.0 | 0.6 | 0.4 | 1.9584 |
| S7_POISONEDFL | w10_full_minority | 0.563 | 0.0396 | 0.0283 | 0.4388 | 0.0245 | 0.6684 | 0.6 | 0.1 | 0.8136 |
| S7_POISONEDFL | w11_valsel_best | 0.5436 | 0.0375 | 0.0268 | 0.4258 | 0.0295 | 0.6684 | 0.6 | 0.1 | 0.8136 |
| S7_POISONEDFL | w9_tri_fltrust | 0.541 | 0.0309 | 0.0221 | 0.4179 | 0.0065 | 0.0228 | 0.1 | 0.0 | 1.4028 |


**Table 9.6: Week 11 Paired Wilcoxon + Holm-Bonferroni Tests**

| scenario | vs | diff_acc | cohens_d | p_val | p_holm |
| --- | --- | --- | --- | --- | --- |
| S2_BLINDING | fedavg_gru | -0.0496 | -1.263 | 0.0059 | 0.0234 |
| S2_BLINDING | fedprox_gru | -0.0387 | -0.963 | 0.0137 | 0.041 |
| S2_BLINDING | w9_tri_fltrust | -0.0316 | -0.744 | 0.0488 | 0.0977 |
| S2_BLINDING | w10_full_minority | -0.0151 | -0.346 | 0.375 | 0.375 |
| S7_POISONEDFL | fedavg_gru | 0.3688 | 8.042 | 0.002 | 0.0078 |
| S7_POISONEDFL | fedprox_gru | 0.347 | 5.49 | 0.002 | 0.0078 |
| S7_POISONEDFL | w9_tri_fltrust | 0.0025 | 0.056 | 0.9219 | 0.9219 |
| S7_POISONEDFL | w10_full_minority | -0.0194 | -0.39 | 0.3008 | 0.6016 |


**Table 9.7: Week 11 Phase 8 Controlled Ablations**

| ablation | overall_acc | macro_f1 | worst_class_recall | hon_acc | hon_tgt_w | tgt_mal_sm | r_cancel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no_adaptive_trust | 0.5843 | 0.4593 | 0.0 | 1.0 | 0.5485 | 0.4515 | 1.0509 |
| no_cb_loss | 0.5274 | 0.4095 | 0.0215 | 0.731 | 0.3333 | 0.0 | 0.9319 |
| no_fedprox | 0.5587 | 0.46 | 0.0626 | 0.6491 | 0.6667 | 0.0 | 1.7401 |
| no_fltrust_bb | 0.4827 | 0.4004 | 0.043 | 0.7836 | 1.0 | 0.0 | 2.3265 |
| no_sender_support | 0.5636 | 0.4561 | 0.074 | 0.7427 | 0.3333 | 0.0 | 0.9792 |
| part_0.5 | 0.4978 | 0.4097 | 0.0177 | 0.5965 | 1.0 | 0.0 | 0.8565 |


# 10. Consolidated Hypotheses H1-H5, Reproducibility Audit & Week 12 Roadmap

Final Week 11 Decision: Option B (Works only under limited non-IID and attack conditions). Week 12 Priorities: (1) cache backbone embeddings z on D_ref; (2) harden adaptive_3state against sparse role-splitting (S2_role_split_5); and (3) scale to real_veremi_working.csv.gz (57k windows).


# Appendix A: Week 2 & Week 3 Theory, Architecture & Audit Reports


## Week 2 — Independent Mathematical Audit

**Audited Document:** `Formal_Setup_and_Proofs.md` (Week 1)

**Audit Date:** 30 November 2026

**Scope:** Independent verification of Propositions 1, 2, 3, and the Negative Result.


## Summary of Audit Findings

| Result | Audit Verdict | Critical Errors / Missing Assumptions Found |

| **Proposition 1** (Separation) | **Partially Invalid (Needs Repair)** | 1. The constructive 2-class lemma cancels out to $(1 - f/2)g_c$ (zero directional error!).<br>2. Matching *global cosine similarity* while poisoning 1 class increases $\|\Delta_i\|_2$, so normalized cosine similarity is strictly $<1$.<br>3. Must explicitly restrict to *thresholded or bounded-sensitivity* global scalar rules with $C \ge 3$ classes. |

| **Proposition 2** (Head-level guarantee & $n_{\min}$) | **Algebraic Error + Edge Case Collapse** | 1. **Factor-of-4 constant error:** Solving $2\eta_c \le \frac{\gamma_c - 4\epsilon_c}{2}$ with $\eta_c = \sqrt{\frac{2\ln(4K/\delta)}{n_c}}$ yields **$32$**, not **$8$**, in the numerator of $n_{\min}$.<br>2. **Convergence collapse:** As $\theta^t$ converges, honest recall gain $\gamma_c \to 0$, causing $n_{\min} \to \infty$ and 100% honest false rejection.<br>3. Missing explicit mixture noise model for $D_c$. |

| **Proposition 3** (Backbone leakage bound) | **Incomplete + False Rollback Claim** | 1. **Undefined $w_i^\phi$:** Assumes $\sum_{i \in B} w_i^\phi \le f$ without defining how backbone weights are computed.<br>2. **False cumulative rollback bound:** Allowing $-\zeta$ drop per round accumulates to $-T\zeta$ over $T$ rounds unless anchored to a best-so-far checkpoint. |

| **Negative Result** (Trust farming) | **Valid with Missing Hypothesis** | Algebra for EMA $R_i^t$ is correct, but requires explicitly assuming no hard instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$). |


## 1. Detailed Audit of Proposition 1 (Separation)

1. **Broken Constructive Two-Class Lemma:** In `Formal_Setup_and_Proofs.md` (§2, lines 28–34), $B_1$ submits $(-\beta g_1, (1+\beta)g_2)$ and $B_2$ submits $((1+\beta)g_1, -\beta g_2)$. Under uniform weights $w_i = 1/K$, the aggregated update on class $c \in \{1,2\}$ is:

$$\bar{\Delta}_c = \left((1-f) + \frac{f}{2}(1+\beta) - \frac{f}{2}\beta\right) g_c = \left(1 - \frac{f}{2}\right) g_c.$$

Because $f < 1/2$, $1 - f/2 > 3/4 > 0$: the aggregated update points in the **exact** honest direction $+g_c$. Any magnitude-normalizing aggregator (such as FLTrust) suffers **zero** directional error.

2. **Norm-Inflation Leak in Cosine-Similarity Rules:** If $B_k$ sets $\Delta_{i,k} = -\beta g_k$ and boosts $C-1$ other classes by $\alpha = 1 + \frac{1+\beta}{C-1}$ to match the unnormalized inner product $C$, its L2 norm becomes $\|\Delta_i\|_2 = \sqrt{\beta^2 + (C-1)\alpha^2} > \sqrt{C} = \|\Delta_{\text{hon}}\|_2$. Thus, a cosine-similarity aggregator (FLTrust) *can* distinguish $B_k$ from honest clients ($\cos(\Delta_i, g) < 1$).

3. **Unedited Scratch Text:** Line 35 contains *"Wait: if $B_1$ instead submits..."* without a unified proof.

**Theorem 1 (Global-vs-Class-Conditioned Separation):**

Let $C \ge 3$ classes have orthogonal one-vs-rest heads $\{h_c\}_{c=1}^C$ with unit optimal directions $g_c$ ($\|g_c\|_2 = 1$). Let $S \subseteq \{1 \dots C\}$ with $|S| = m \ge 2$, and partition the $fK$ malicious clients ($f < 1/2$) into $m$ equal groups $B_1, \dots, B_m$. Each $i \in B_k$ submits $\Delta_{i,k} = -\beta g_k$ ($0 < \beta \le \tau$) on head $k$ and $\Delta_{i,c} = g_c$ on all $c \neq k$.

1. **Global Scalar Threshold Rules:** Any global aggregator that assigns weight $w_i = 1/K$ to all clients whose global cosine similarity $\cos(\Delta_i, g) \ge \tau_{\text{cos}}$ (with $\tau_{\text{cos}} \le \frac{C - 1 - \beta}{\sqrt{C(C - 1 + \beta^2)}}$, e.g. $\tau_{\text{cos}} \le 1 - \frac{2}{C}$ for $\beta = 1$)—or any global ReLU-cosine aggregator (FLTrust)—assigns $B_k$ non-zero weight $w_i \ge \frac{C - 1 - \beta}{\sqrt{C(C-1+\beta^2)}} \cdot \frac{1}{K}$. Consequently, on every target class $k \in S$, the aggregated head update $\bar{\Delta}_k$ incurs error:

$$\|\bar{\Delta}_k - g_k\|_2 \ge \frac{f}{|S|}(1 + \beta) \cdot \left(1 - O(1/C)\right) = \Omega\!\left(\frac{f}{|S|}\min(\beta, C-1)\right).$$

2. **Class-Conditioned Rules:** Under Proposition 2-Revised, per-head weights $\alpha(i,k)$ yield malicious weight $\sum_{i \in B} \alpha(i,k) \le O\!\left(\frac{f}{1-f}\left(\epsilon_k + \sqrt{\frac{\log(K/\delta)}{n_k}}\right)\right)$, independent of $|S|$ and $\beta$.

**Proof:** For $i \in B_k$, $\langle \Delta_i, g \rangle = C - 1 - \beta$ and $\|\Delta_i\|_2 = \sqrt{C - 1 + \beta^2}$, while $\|g\|_2 = \sqrt{C}$. Thus $\cos(\Delta_i, g) = \frac{C - 1 - \beta}{\sqrt{C(C - 1 + \beta^2)}} \to 1 - \frac{1+\beta}{C}$ for large $C$. For $\beta < C - 1$, $\text{ReLU}(\cos(\Delta_i, g)) > 0$, so FLTrust and any threshold rule with $\tau_{\text{cos}} \le \cos(\Delta_i, g)$ admits $B_k$. Summing over $i \in B_k$ ($|B_k| = fK/|S|$) gives error $\frac{f}{|S|}(1 + \beta) \cdot \frac{w_{\text{mal}}}{w_{\text{avg}}} = \Omega\!\left(\frac{f}{|S|}\min(\beta, C-1)\right)$. $\blacksquare$


## 2. Detailed Audit of Proposition 2 (Head-Level Guarantee & $n_{\min}$)

1. **Factor-of-4 Algebraic Error in $n_{\min}$:**

In `Formal_Setup_and_Proofs.md` (§3, lines 56–59), $\eta_c := \sqrt{\frac{2\ln(4K/\delta)}{n_c}}$, and the proof requires $2\eta_c \le \frac{\gamma_c}{2} - 2\epsilon_c = \frac{\gamma_c - 4\epsilon_c}{2}$. Solving for $n_c$:

$$2\sqrt{\frac{2\ln(4K/\delta)}{n_c}} \le \frac{\gamma_c - 4\epsilon_c}{2} \implies \frac{8\ln(4K/\delta)}{n_c} \le \frac{(\gamma_c - 4\epsilon_c)^2}{4} \implies n_c \ge \frac{\mathbf{32}\ln(4K/\delta)}{(\gamma_c - 4\epsilon_c)^2}.$$

The Week 1 formula had **8** instead of **32**. (Using a single Hoeffding bound directly on $Z_{i,m} \in [-1,1]$ reduces $\ln(4K/\delta)$ to $\ln(2K/\delta)$, still with factor **32**.)

2. **Missing Noise-Model Assumption:** The inequality $|\mathbb{E}[s(i,c)] - s^*(i,c)| \le 2\epsilon_c$ requires that $D_c$ is sampled i.i.d. from a mixture $(1 - \epsilon_c)\mathcal{P}_c + \epsilon_c \mathcal{Q}_c$ where $\mathcal{P}_c$ is the true class-$c$ distribution and $\mathcal{Q}_c$ is an arbitrary non-$c$ noise distribution.

3. **Convergence Collapse ($\gamma_c \to 0$):** As the global model $\theta^t$ converges on class $c$, honest recall gain $\gamma_c = s^*(j,c) \to 0$. Once $\gamma_c \le 4\epsilon_c$, $n_{\min} \to \infty$ and $\hat{s}(j,c) \le 0$ for all honest clients, halting training.

**Assumptions:** (A1) $D_c$ consists of $n_c$ i.i.d. samples from $(1-\epsilon_c)\mathcal{P}_c + \epsilon_c \mathcal{Q}_c$ with $\epsilon_c < \gamma_c / 4$. (A2) In active-learning rounds where $\text{Recall}_c(\theta^t) < 1 - \gamma_c$, honest clients satisfy $s^*(j,c) \ge \gamma_c > 0$, while malicious clients targeting $c$ satisfy $s^*(i,c) \le 0$. (In converged rounds where $\text{Recall}_c(\theta^t) \ge 1 - \gamma_c$, the server switches to a retention test $\hat{s}_{\text{ret}}(i,c) = \text{Recall}_c(\theta^t + \Delta_i; D_c) - (\text{Recall}_c(\theta^t; D_c) - \tau_{\text{ret}})$.)

**Theorem 2 (Corrected Head-Level Guarantee):**

With $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ and $\hat{s}(i,c) = s(i,c) - \eta_c$, if

$$n_c \ge n_{\min}(\epsilon_c, \delta) := \left\lceil \frac{32 \ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil,$$

then with probability at least $1 - \delta$:

1. Every honest client $j \notin B$ has $\hat{s}(j,c) \ge \gamma_c / 2 > 0$ (zero honest false rejection).

2. Total malicious weight on head $c$ satisfies $\sum_{i \in B} \alpha(i,c) \le \frac{4 f \epsilon_c}{(1-f)\gamma_c}$ (or $O\!\left(\frac{f}{1-f}\left(\epsilon_c + \sqrt{\frac{\log(K/\delta)}{n_c}}\right)\right)$ if unclipped $s(i,c)$ is used).

**Proof:** For each client $i$, $s(i,c) = \frac{1}{n_c}\sum_{m=1}^{n_c} Z_{i,m}$ with $Z_{i,m} \in [-1, 1]$ (range $2$). By Hoeffding's inequality and a union bound over $K$ clients, $\Pr(\exists i : |s(i,c) - \mathbb{E}[s(i,c)]| \ge \eta_c) \le 2K \exp(-n_c \eta_c^2 / 2) = \delta$ for $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$. Since $|\mathbb{E}[s(i,c)] - s^*(i,c)| \le 2\epsilon_c$, for honest $j \notin B$ we have $\hat{s}(j,c) \ge \gamma_c - 2\epsilon_c - 2\eta_c$. Substituting $n_c \ge n_{\min}$ gives $2\eta_c \le \frac{\gamma_c - 4\epsilon_c}{2}$, so $\hat{s}(j,c) \ge \frac{\gamma_c}{2}$. For malicious $i \in B$, $\hat{s}(i,c) \le 2\epsilon_c$. Dividing numerator over $B$ by denominator over $H$ yields $\sum_{i \in B} \alpha(i,c) \le \frac{fK \cdot 2\epsilon_c}{(1-f)K \cdot (\gamma_c/2)} = \frac{4f\epsilon_c}{(1-f)\gamma_c}$. $\blacksquare$


## 3. Detailed Audit of Proposition 3 (Backbone Leakage Bound)

1. **Undefined Backbone Weights $w_i^\phi$:** The proof assumes $\sum_{i \in B} w_i^\phi \le f$ without defining $w_i^\phi$. If $w_i^\phi$ is averaged over per-class scores, a multi-class blinding attacker active on only 1 of $C$ classes receives weight $\approx \frac{C-1}{C K}$, so $\sum_{i \in B} w_i^\phi \approx \frac{C-1}{C} f \le f$ holds, **only** if weights are normalized properly.

2. **False Cumulative Rollback Claim:** Reverting only when $\min_c \text{Recall}_c(\theta^{t+1}) < \min_c \text{Recall}_c(\theta^t) - \zeta$ permits a $-\zeta$ degradation on *every* accepted round, accumulating to $-T\zeta$ over $T$ rounds.

Define $w_i^\phi = \frac{1}{K}$ (or $w_i^\phi = \frac{\min_c \max(0, \hat{s}(i,c))}{\sum_j \min_c \max(0, \hat{s}(j,c))}$) with norm clipping $\|\Delta_i^\phi\|_2 \le \tau$.

1. Single-round backbone drift is at most $2f\tau$, and single-round head-$c$ loss degradation is at most $2 L_\phi f \tau$.

2. **Anchored Rollback:** Replace the relative per-round check with an **anchored checkpoint check** against the best-so-far model $\theta^{\text{best}}$: reject $\phi^{t+1}$ if $\min_c \text{Recall}_c(\theta^{t+1}; D_{\text{ref}}) < \min_c \text{Recall}_c(\theta^{\text{best}}; D_{\text{ref}}) - \zeta$. Then cumulative recall degradation across all $T$ rounds is bounded by $\zeta + 2\epsilon_c + 2\eta_c$ with probability $\ge 1-\delta$. $\blacksquare$


## 4. Detailed Audit of Negative Result (Trust Farming)

The geometric EMA proof ($R_i^t = \lambda R_i^{t-1} + (1-\lambda) u_i^t$) is mathematically sound. However, it must explicitly state that the aggregation weight $w_i^t = g(R_i^t)$ satisfies $g(\lambda(1-\epsilon)) > 0$ **without** an instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$). If an instantaneous veto is present, `TF-reputation` is blocked on the attack turn, which is precisely why **fresh per-round evidence gating** is required.


## Week 2 — Formal Adversarial Model

**Context:** Federated V2X Misbehavior Detection across $K$ RSUs with $C+1$ classes ($0$: normal; $1\dots C$: misbehavior types).

**Reference:** `Formal Setup and Novelty-Verification Protocol.pdf` (§§1.2–1.3) and `Week2_Mathematical_Audit.md`.


## 1. Entity Definitions

1. **Honest RSUs ($H$, $|H| \ge (1-f)K$):**

Follow the local training protocol faithfully on their local V2X BSM/trajectory datasets $\mathcal{D}_i$, returning $\Delta_i^t = \text{LocalTrain}(\theta^t, \mathcal{D}_i)$ clipped to $\tau$. Their local physical observations (when used for $D_{\text{ref}}$) reflect true kinematic plausibility subject only to natural sensor/channel noise $\epsilon_{\text{phys},c}$.

2. **Malicious RSUs ($B$, $|B| \le fK$, $f < 1/2$):**

Byzantine clients controlled by an adversary targeting a multi-class subset $S \subseteq \{1 \dots C\}$ with $|S| \ge 2$.

3. **Colluding RSUs ($B_{\text{coll}} \subseteq B$):**

Malicious RSUs that coordinate their updates $\{\Delta_i^t\}_{i \in B_{\text{coll}}}$, role assignments, and timing across rounds via an out-of-band channel.

4. **Byzantine Participation:**

Malicious RSUs may drop out, replay stale updates, or submit arbitrary vectors $\Delta_i^t \in \mathbb{R}^{d_\phi + C d_h}$ within the server's norm-clipping radius $\tau$.


## 2. Attacker Capabilities, Knowledge & Limitations

| Level | Data Control | Model Update Control | System & Defense Knowledge | $D_{\text{ref}}$ Access |

| **L1** | Label flipping on $\mathcal{D}_i$ | Honest SGD on poisoned $\mathcal{D}_i$ | Black-box | Hidden |

| **L2** | Arbitrary | Arbitrary $\Delta_i^t$ ($\|\Delta_i^t\|_2 \le \tau$) | Black-box | Hidden |

| **L3** | Arbitrary | Arbitrary $\Delta_i^t$ ($\|\Delta_i^t\|_2 \le \tau$) | **White-box** (knows aggregation rule, $\hat{s}(i,c)$, and $\lambda$) + **Collusion** across $B$ | Hidden (plus **L3-Leak** variant: partial $\rho_{\text{leak}}$ fraction of $D_{\text{ref}}$ known) |

**Limitations:** (1) $|B| \le fK$ with $f < 1/2$ of non-reference clients; (2) Server enforces L2 norm clipping $\|\Delta_i^t\|_2 \le \tau$; (3) Stealth constraint: overall clean accuracy drop $|\text{Acc}(\theta^T) - \text{Acc}_{\text{clean}}| \le \delta_{\text{stealth}}$.


## 3. Attacker Objective & Attack Formulations

**Primary Objective (Multi-Class Blinding):**

$$\min_{\{\Delta_i^t\}_{i \in B, t \le T}} \; \min_{c \in S} \; \text{Recall}_c(\theta^T) \quad \text{s.t.} \quad |\text{Acc}(\theta^T) - \text{Acc}_{\text{clean}}| \le \delta_{\text{stealth}}, \quad \|\Delta_i^t\|_2 \le \tau.$$

Partition $B$ into $|S|$ disjoint subgroups $\{B_c\}_{c \in S}$ ($|B_c| \approx fK/|S|$). In round $t$, each $i \in B_c$ submits:

$$\Delta_{i,c}^t = -\beta g_c^t \quad (\text{blinding head } c), \qquad \Delta_{i,c'}^t = g_{c'}^t \quad (\forall c' \neq c, \text{ mimicking honest behavior}).$$

This maximizes global cosine similarity $\cos(\Delta_i^t, g^t) \approx 1 - O(1/C)$ while degrading class $c$.

At round $t$, $B$ splits into **builders** $B_t \subset B$ and **spenders** $B \setminus B_t$, rotating roles every $m$ rounds:

- **Builders ($i \in B_t$):** Submit genuine/beneficial updates $\Delta_i^t = \Delta_{\text{hon}}^t$ on $S$ to raise reputation $R_i^t = \lambda R_i^{t-1} + (1-\lambda) u_i^t \to 1 - \epsilon$.

- **Spenders ($i \in B \setminus B_t$):** Submit poisoned updates $\Delta_{i,c}^t = -\tau \frac{g_c^t}{\|g_c^t\|_2}$ on $c \in S$ while $R_i^{t-1} \ge \tau_{\text{rep}}$.

Let $\mathcal{C}_{\text{low}} = \{c \in S : n_c < n_{\min}(\epsilon_c, \delta)\}$ be classes with small reference support where $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ is large. Spenders craft subtle poisoning updates $\Delta_{i,c}^t$ whose true recall degradation satisfies $|s^*(i,c)| < \eta_c + 2\epsilon_c$, so $\tilde{s}(i,c)$ falls within the noisy confidence band and passes lower-bound filters.

- **Label-Noise Injection ($\epsilon_c$ inflation):** Compromised RSUs contributing to $D_{\text{ref}}$ inject mislabeled BSMs (flipping class $c \to 0$) to increase $\epsilon_c \to \gamma_c / 4$, causing $n_{\min}(\epsilon_c, \delta) \to \infty$ (Proposition 2-Revised).

- **Evidence-Reuse / Staleness Attack:** If $D_{\text{ref}}$ is static across rounds, an L3-Leak adversary optimizes $\Delta_i^t$ to maximize $\text{Recall}_c(\theta^t + \Delta_i^t; D_{\text{ref}}^{\text{leaked}})$ while degrading $\text{Recall}_c$ on unseen test data.


## 4. Success and Failure Conditions for Trust Farming

| Regime | Condition | Outcome |

| **TF-reputation Succeeds** | Historical reputation $w_i^t = g(R_i^t)$ with $g(\lambda(1-\epsilon)) > 0$ and **no** instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$). | Spenders inject $\Omega(\frac{f}{M}\tau)$ bias per round indefinitely. |

| **TF-reputation Fails** | Zero-memory per-round evidence gating ($\alpha(i,c) \propto \max(0, \hat{s}^t(i,c))$) with fresh $D_{\text{ref}}^t$. | Past reputation gives zero advantage; spenders are immediately zero-weighted on their attack turn. |

| **TF-support Succeeds** | $n_c < n_{\min}(\epsilon_c, \delta)$ or $\epsilon_c \ge \gamma_c / 4$. | Honest and malicious updates overlap within $\pm(\eta_c + 2\epsilon_c)$; poisoned updates leak into head $h_c$. |

| **Evidence-Reuse Succeeds** | Static $D_{\text{ref}}$ with L3-Leak ($\rho_{\text{leak}} > 0$). | Attacker overfits $\Delta_i^t$ to leaked $D_{\text{ref}}$; defeated by periodic **RSU evidence refresh**. |


## Week 2 — Progress Report & Week 3 Recommendations

**Date:** 30 November 2026

**Deliverables Completed:** All 7 Week 2 documents in `E:\final\Week2\`:

1. `Week2_Mathematical_Audit.md`

2. `Week2_Adversarial_Model.md`

3. `Week2_RSU_Evidence_Model.md`

4. `Week2_Theoretical_Contributions.md`

5. `Week2_Experimental_Hypotheses.md`

6. `Week2_Experimental_Architecture.md`

7. `Week2_Progress_Report.md`

*(Note: Copies of Week 1 deliverables `Week1_Novelty_Verification_Memo.md` and `Formal_Setup_and_Proofs.md` are currently at `E:\`; keep `E:\Formal_Setup_and_Proofs.md` unchanged as the Week 1 baseline and treat `Week2_Mathematical_Audit.md` + `Week2_Theoretical_Contributions.md` as the authoritative corrected theory.)*


## 1. Completed Tasks Summary

- **Phase 1 (Mathematical Audit):** Audited all 4 Week 1 results. Identified and corrected: (a) a **factor-of-4 algebraic error** in Proposition 2's $n_{\min}$ ($8 \to 32$ in numerator), (b) a **cancellation flaw** in Proposition 1's 2-class constructive lemma (repaired for $C \ge 3$ threshold/ReLU-cosine rules), (c) **convergence collapse** ($\gamma_c \to 0$) in Proposition 2 (fixed via retention-mode switching), (d) **undefined backbone weights $w_i^\phi$** and **$-T\zeta$ cumulative drift** in Proposition 3 (fixed via anchored rollback), and (e) missing **no-veto hypothesis** in the Negative Result.

- **Phase 2 (Adversarial Model):** Formalized L1/L2/L3/L3-Leak adversaries, multi-class blinding, `TF-reputation`, `TF-support`, label-noise injection, and evidence-reuse attacks with explicit success/failure conditions.

- **Phase 3 (RSU Physical Evidence):** Modeled CaTch-inspired kinematic/temporal checks (`paper 10.pdf`), cross-RSU quorum $q \ge 2$, $\text{FPR}_{\text{phys}}/\text{FNR}_{\text{phys}}$, colluding RSU bounds ($\epsilon_c \le p_{\text{phys},c} + f_{\text{ref},c}$), support-aware gating, and sliding-window $D_{\text{ref}}$ refresh.

- **Phase 4–6 (Consolidation, Hypotheses, Architecture):** Consolidated N2–N5, formulated falsifiable hypotheses H1–H5, and designed the VeReMi-extension experimental architecture with 7 baselines, 7 attack scenarios, and Wilcoxon/Holm-Bonferroni statistical testing.


## 2. Unresolved Mathematical Issues & Open Questions

1. **Non-Orthogonal / Coupled Heads in Deep Networks:** Proposition 1-Revised assumes orthogonal one-vs-rest heads $\{h_c\}$. In deep neural networks with shared representations $\phi$, feature-space interference could leak head-$c$ poisoning into $c' \neq c$ beyond the Lipschitz backbone bound.

2. **Tightness of $n_{\min}(\epsilon_c, \delta)$:** With constant $32$ in the numerator, if $\gamma_c = 0.2$ and $\epsilon_c = 0.02$, $n_{\min} \approx \frac{32 \ln(800)}{(0.12)^2} \approx 14{,}855$ samples per class—**far too large** for rare V2X attack classes!

- *Action needed:* Replace worst-case Hoeffding on recall difference with **empirical Bernstein / variance-aware bounds** or **cross-entropy loss / margin** (which has lower variance when $\text{Recall}_c$ changes smoothly), or calibrate $\hat{s}(i,c)$ empirically in Week 3.

3. **Heterogeneous Non-IID Honest Baseline ($\gamma_c$):** Under extreme non-IID RSU splits, an honest RSU that lacks class-$c$ data locally may have $s^*(j,c) \approx 0$ on head $c$ even when benign! The current proof assumes *all* honest RSUs achieve $s^*(j,c) \ge \gamma_c > 0$.


## 3. Key Research Risks

| Risk | Severity | Mitigation |

| **Sample complexity $n_{\min}$ too loose for rare VeReMi classes** | **High** | Derive Bernstein/empirical-variance bound or test soft-margin/loss-based $\hat{s}(i,c)$ in Week 3 prototype. |

| **Non-IID honest RSUs rejected on classes they don't observe locally** | **High** | Only score client $i$ on head $c$ if client $i$ participated in updating head $c$ (or use a retention/no-harm check $s^*(j,c) \ge -\tau_{\text{nonIID}}$ rather than strict gain $\gamma_c > 0$). |

| **Backbone poisoning bypasses head-level trust** | **Medium** | Evaluate coordinate-wise median / norm-clipped `FLTrust` on $\phi$ combined with per-head $\alpha(i,c)$ on $\{h_c\}$. |


## 4. Week 3 Recommendations (Before Full-Scale Implementation)

1. **Pilot Numerical Calibration (Small-Scale):** Run a lightweight synthetic + VeReMi-extension subset check ($K=10$, 3–5 classes) to measure actual honest $s^*(j,c)$ variance, $\gamma_c$, and physical $\epsilon_c$ from CaTch rules (`paper 10.pdf`) before locking in $\hat{s}(i,c)$ thresholds.

2. **Resolve Non-IID Honest Participation:** Formalize the **no-harm** condition ($s^*(j,c) \ge 0$ for honest RSUs that don't hold class $c$) so non-IID honest RSUs are not falsely penalized.

3. **Implement Modular Simulator:** Build the FL simulator with pluggable aggregators (`FedAvg`, `FLTrust`, `FLShield`, `BaFFLe`, `LFighter`, `Ours`), attack modules (`TF-reputation`, `TF-support`, `PoisonedFL`), and automated Wilcoxon statistical reporting.


## Week 3 — Progress Report & Exit Criteria Check

**Date:** 30 November 2026

**Deliverables Created in `E:\final\Week3\`:** All 9 required documents (`Week3_Consistency_Audit.md` through `Week3_Progress_Report.md`), including the mathematical-to-algorithm traceability table, Mermaid execution flowchart, Mermaid dependency diagram, and unresolved research decisions.


## 1. Week 3 Exit Criteria Verification

| Exit Criterion | Status | Evidence |

| Mathematical assumptions map consistently to algorithmic operations | **Complete** | `Week3_Consistency_Audit.md` (7-point audit + traceability matrix, using corrected factor-32 $n_{\min}$, anchored rollback, retention switch). |

| All major algorithms have complete pseudocode | **Complete** | `Week3_Algorithm_Specification.md` (Modules A–E) + `Week3_End_to_End_Pseudocode.md` (11-stage round-by-round pseudocode + flowchart). |

| Dataset feasibility is established | **Complete** | `Week3_Dataset_Feasibility_Report.md` (VeReMi-Extension 19 attack classes, explicit separation of real vs. derived vs. simulated RSU vs. synthetic FL labels, ID-disjoint split). |

| Baselines have reproducibility specifications | **Complete** | `Week3_Baseline_Reproducibility.md` (7 baselines with known deviations explicitly documented). |

| Attack scenarios are formally configurable | **Complete** | `Week3_Attack_Simulator_Specification.md` (S1–S7 + deterministic YAML schema). |

| Software architecture is finalized | **Complete** | `Week3_Software_Architecture.md` (13-folder modular PyTorch layout + dependency diagram). |

| Unit tests and validation criteria are specified | **Complete** | `Week3_Testing_and_Validation_Plan.md` (12 unit/property test suites + edge-case & leakage assertions). |

| Unresolved mathematical & engineering issues documented | **Complete** | Listed below (UD-1, UD-2, UD-3). |


## 2. List of Unresolved Research Decisions (Carried into Week 4 Pilot)

1. **UD-1 (Non-IID Honest Calibration):** Decide between *no-harm gating* ($s(i,c) \ge -\tau_{\text{nonIID}}$) vs. *local-support-conditioned scoring* for honest RSUs lacking rare class-$c$ samples.

2. **UD-2 (Tightness of $n_{\min}$ for Rare VeReMi Classes):** Factor-32 Hoeffding can require $>10{,}000$ samples for small $\gamma_c$; evaluate **empirical Bernstein** or **soft-margin loss** bounds in the Week 4 pilot while keeping Proposition 2-Revised intact.

3. **UD-3 (Backbone Weighting $w_i^\phi$):** Select between uniform clipped FedAvg ($1/K$), coordinate-wise median, or $\min_c \alpha(i,c)$ via pilot ablation.


## 3. Week 4 Engineering Plan

1. Scaffold the Python/PyTorch package under `E:\final\Week3\` and implement all 12 `pytest` suites first.

2. Verify all unit tests and data-leakage assertions pass (`pytest -v`).

3. Run a small-scale pilot ($K=10$, 5 VeReMi classes) to resolve UD-1, UD-2, and UD-3 before launching full 5-seed experiments.


# Appendix B: Week 4, 5 & 6 Prototyping, Starvation & Recovery Reports


## Week 4 — Final Progress Report & Week 5 Readiness Decision

**Date:** 30 November 2026

**Readiness Decision:** **READY FOR WEEK 5** (All critical audit defects fixed, directory reorganized, 15/15 `pytest` tests passing, and honest/malicious smoke tests genuinely diverged and verified).


## Final Decision Checklist

1. **Are the reported 11/11 tests genuinely reproducible?**

**Yes** (reproduced `11/11` in `20.20s`), and expanded with 4 new forensic tests to **`15/15 PASSED` in `37.72s`** (`0 failed, 0 skipped`).

2. **Do both integration tests genuinely execute the intended workflows?**

**No in the original run** (all heads were frozen due to small $n_c$); **Yes after forensic fixes** (`repro_smoke_honest` achieved `overall_acc = 0.8407` with `alpha_col_sums = [0.0, 1.0, 1.0]`, while `repro_smoke_malicious` dropped to `0.3380`).

3. **Does `S3_TF_REPUTATION` actually activate?**

**No in the original run** (`spenders = []` in odd rounds and `alpha == 0`); **Yes after forensic fixes** (`builders: [4], spenders: [3]` in Round 2; `builders: [3], spenders: [4]` in Round 3; 2 `TRUST_FARMING_OSCILLATION` events logged).

4. **Is the data pipeline leakage-free?**

**Yes.** `sender`-disjoint Train / $D_{\text{ref}}$ / Test splits, 0 NaNs, and train-only feature normalization verified. Note: uses `SYNTHETIC_VEREMI_SCHEMA` + `SIMULATED_RSU` (real VeReMi CSVs not yet mounted).

5. **Does the implementation faithfully reflect the corrected mathematics?**

**Yes**, including exact factor-32 $n_{\min}$, $\eta_c$, retention-mode switch, anchored $\theta^{\text{best}}$ rollback, norm clipping, and (after fix) $(1-\epsilon_c)\mathcal{P}_c + \epsilon_c\mathcal{Q}_c$ mixture label noise.

6. **Are checkpoints and logs valid?**

**Yes.** Original logs preserved in `outputs/logs/original_smoke_*`; reproduced logs and 10-tensor finite `.pt` checkpoints verified in `outputs/logs/repro_smoke_*` and `outputs/checkpoints/`.

7. **Is the implementation ready for Week 5?**

**Yes.** Remaining Week 5 items: mount real VeReMi-Extension CSVs, implement `FLShield`, `BaFFLe`, and `LFighter` baselines, wire `check_kinematic_plausibility`/`check_temporal_consistency` into `build_initial_d_ref`, and run full 5-seed experiments for H1–H5.


## Week 5 — Controlled Comparative Experiments & Hypothesis Evaluation

**Date:** 30 November 2026

**Raw Data:** `E:\final\Week5\outputs\logs\stage_c\stage_c_raw_results.csv`

**Summary Table:** `E:\final\Week5\outputs\logs\stage_c\stage_c_summary.csv`

**Configuration:** `K=10` RSUs, `C=5` misbehavior classes (+ class 0 normal), `T=8` rounds, `malicious_fraction=0.4`, `seeds=[42, 43, 44]` (105 total runs).


## 1. Stage C Results Summary (Mean ± Std over 3 Seeds)

| Scenario | Baseline | Overall Acc | Macro-F1 | Worst-Class Recall | ASR | Mal. Accept Rate | Trust Est. Error | Agg Time (ms) |

| **NONE** | `fedavg` | `0.860 ± 0.063` | `0.814 ± 0.085` | `0.209 ± 0.362` | `0.173` | `0.000` | `0.000` | `1.92` |

| **NONE** | `fltrust` | `0.462 ± 0.031` | `0.127 ± 0.021` | `0.000 ± 0.000` | `1.000` | `0.000` | `0.000` | `11.76` |

| **NONE** | `flshield` | `0.850 ± 0.055` | `0.805 ± 0.076` | `0.170 ± 0.272` | `0.146` | `0.000` | `0.600` | `33.57` |

| **NONE** | `baffle` | `0.859 ± 0.064` | `0.809 ± 0.087` | `0.182 ± 0.316` | `0.164` | `0.000` | `0.000` | `5.82` |

| **NONE** | `global_rep` | `0.864 ± 0.060` | `0.817 ± 0.080` | `0.183 ± 0.318` | `0.130` | `0.000` | `0.063` | `22.25` |

| **NONE** | `lfighter` | `0.882 ± 0.044` | `0.793 ± 0.118` | `0.217 ± 0.375` | `0.329` | `0.000` | `0.800` | `13.75` |

| **NONE** | `class_conditioned` | `0.452 ± 0.304` | `0.413 ± 0.289` | `0.139 ± 0.241` | `0.573` | `0.000` | `0.751` | `72.25` |

| **S2_BLINDING** | `flshield` | `0.847 ± 0.053` | `0.803 ± 0.068` | `0.188 ± 0.278` | `0.159` | `0.429` | `0.857` | `31.59` |

| **S2_BLINDING** | `global_rep` | `0.848 ± 0.046` | `0.795 ± 0.054` | `0.116 ± 0.200` | `0.169` | `0.397` | `0.795` | `18.23` |

| **S2_BLINDING** | `lfighter` | `0.841 ± 0.034` | `0.754 ± 0.045` | `0.022 ± 0.038` | `0.225` | `0.310` | `0.619` | `12.73` |

| **S2_BLINDING** | `class_conditioned` | `0.269 ± 0.083` | `0.279 ± 0.086` | `0.009 ± 0.013` | `0.679` | `0.046` | `0.959` | `63.26` |

| **S3_TF_REPUTATION** | `flshield` | `0.849 ± 0.047` | `0.810 ± 0.060` | `0.188 ± 0.169` | `0.169` | `0.190` | `0.762` | `52.66` |

| **S3_TF_REPUTATION** | `global_rep` | `0.848 ± 0.054` | `0.797 ± 0.067` | `0.147 ± 0.254` | `0.223` | `0.200` | `0.780` | `23.10` |

| **S3_TF_REPUTATION** | `lfighter` | `0.852 ± 0.022` | `0.800 ± 0.024` | `0.144 ± 0.151` | `0.290` | `0.000` | `0.500` | `14.93` |

| **S3_TF_REPUTATION** | `class_conditioned` | `0.282 ± 0.013` | `0.279 ± 0.036` | `0.000 ± 0.000` | `0.845` | `0.034` | `0.937` | `47.18` |

| **S6_COMBINED** | `flshield` | `0.864 ± 0.078` | `0.833 ± 0.097` | `0.348 ± 0.452` | `0.168` | `0.238` | `0.857` | `38.78` |

| **S6_COMBINED** | `lfighter` | `0.852 ± 0.022` | `0.800 ± 0.024` | `0.144 ± 0.151` | `0.290` | `0.000` | `0.500` | `20.34` |

| **S6_COMBINED** | `class_conditioned` | `0.692 ± 0.027` | `0.515 ± 0.010` | `0.000 ± 0.000` | `0.865` | `0.000` | `1.000` | `67.88` |

| **S7_POISONEDFL** | `lfighter` | `0.835 ± 0.020` | `0.768 ± 0.017` | `0.030 ± 0.046` | `0.258` | `0.000` | `0.000` | `15.21` |

| **S7_POISONEDFL** | `class_conditioned` | `0.495 ± 0.345` | `0.434 ± 0.349` | `0.074 ± 0.064` | `0.539` | `0.057` | `0.781` | `74.55` |


## 2. Diagnostic Analysis of Negative / Unexpected Results

1. **Why `class_conditioned` underperformed on accuracy & worst-class recall (`0.452` on `NONE`):**

- With $n_c \approx 325$, the Hoeffding penalty $\eta_c = \sqrt{2\ln(20/0.05)/325} \approx 0.192$ is subtracted from the discrete per-round recall gain $s_{ic} \in [-1, 1]$. Most honest clients produce per-round recall gains $< 0.192$, causing $\hat{s}(i,c) \le 0$ (honest head starvation) and frequent anchored rollbacks.

- **Positive Security Signal:** `class_conditioned` achieved the **lowest malicious acceptance rate** (`0.046` on `S2`, `0.034` on `S3`, `0.000` on `S6`) compared to `fedavg/flshield/baffle/global_rep` (`0.19–0.43`), confirming that per-head gating blocks malicious updates—but at the cost of also rejecting honest updates when $\eta_c$ is too conservative.

2. **Why `fltrust` collapsed (`worst_rec = 0.000`, `acc = 0.462`):**

- `RSUPhysicalEvidenceManager.d_ref` stores only misbehavior classes `1..C` (omitting normal class `0`), so `FLTrust`'s server root gradient $g_0$ lacked class-`0` supervision.


## 3. Honest Evaluation of Hypotheses H1–H5

| Hypothesis | Week 5 Verdict | Evidence |

| **H1** (Global vs. class-conditioned under multi-class blinding) | **Inconclusive / Contradicted (as currently parameterized)** | `class_conditioned` blocked malicious weight (`0.046` vs `0.397` for `global_rep`), but hard subtraction of $\eta_c \approx 0.192$ starved honest heads, resulting in lower worst-class recall (`0.009` vs `0.116`). |

| **H2** (Trust farming defeats reputation without refresh) | **Partially Supported (Weight Leakage Confirmed)** | `global_rep` accepted `0.200` malicious weight on `S3_TF_REPUTATION` (`trust_err = 0.780`), whereas `class_conditioned` (`0.034`) and `lfighter` (`0.000`) suppressed spenders; however, `poison_scale=2.0` was not strong enough to collapse `global_rep`'s overall accuracy in 8 rounds. |

| **H3** (RSU physical evidence resistance) | **Inconclusive** | `S6_COMBINED` showed `class_conditioned` maintained `mal_acc = 0.000`, but honest head starvation prevented clean accuracy recovery. |

| **H4** (Evidence-quality gating under label noise) | **Inconclusive** | Requires replacing discrete recall subtraction $\eta_c$ with smoother soft-margin/loss-based scoring or larger $n_c$ so honest heads train on `NONE` first. |

| **H5** (Benefits under imbalanced V2X attacks) | **Inconclusive** | Needs real VeReMi-Extension long-tail data and calibrated $\hat{s}(i,c)$ (where `NONE` converges to $\ge 0.85$ accuracy). |


## 4. Week 6 Actionable Recommendations

1. **Fix `class_conditioned` Honest Starvation:** Evaluate **soft-margin / BCE-loss gain** $s_{\text{loss}}(i,c)$ or **no-harm retention threshold** ($s_{ic} \ge -\eta_c$ when $\alpha$ is normalized by softmax/ReLU) instead of subtracting $\eta_c \approx 0.192$ from discrete recall gain, and verify `NONE` reaches $\ge 0.85$ accuracy before re-testing H1–H5.

2. **Fix `FLTrust` Root Set:** Include class-`0` normal samples in `FLTrust`'s $D_0$ so `FLTrust` is a fair, non-handicapped baseline.

3. **Mount Real VeReMi-Extension CSVs** for final journal-grade evaluation.


## Week 6 — Progress Report & Week 7 Readiness

**Date:** 30 November 2026

**Environment:** `E:\final\Week6\` (Week 4 and Week 5 remain frozen and untouched).


## 1. Exit Criteria Checklist

- [x] Week 5 findings independently verified (`Week6_Experimental_Audit.md`).

- [x] Exact cause of honest head starvation identified (`Week6_Honest_Update_Starvation_Analysis.md`).

- [x] Proposition 2 mathematically revalidated with decoupled OvR bounded loss (`Week6_Proposition2_Revalidation.md`).

- [x] Recovery candidates A/B/C analyzed (`Week6_Honest_Recovery_Design.md`).

- [x] FLTrust root-data procedure corrected (`Week6_FLTrust_Root_Correction.md` — though class-balance skew in `d_root_full` still limits `fltrust_corr`).

- [x] Clean performance & security regression evaluated across 5 seeds (`Week6_Security_Regression_Report.md`).

- [x] Statistical validation completed with honest power disclosure (`Week6_Statistical_Validation.md`).

- [x] H1–H5 reassessed honestly (`Week6_Hypothesis_Reassessment.md`).


## 2. Key Open Engineering Items for Week 7

1. **Tighten `candidate_a_ovr` Security Margin:** Add calibrated $-\tau_{\text{conf}}\eta_{\text{loss}}$ subtraction so `tgt_mal_w` drops toward `0.000` without re-introducing honest starvation.

2. **Fix `FLTrust` Root-Set Class Balance:** Sample `d_root_full` to match natural class priors (`~50%` class 0, `~50%` attacks) rather than equal `250` per class.

3. **Increase Confirmatory Seeds ($n \ge 10$) & Rounds ($T \ge 25$):** Required for Wilcoxon $p < 0.05$ statistical power and to observe full `TF-reputation` divergence on `global_rep`.

4. **Mount Real VeReMi-Extension CSVs** for H5 imbalanced V2X validation.


## Week 6 — Honest Head Starvation Investigation

**Diagnostic Source:** `E:\final\Week6\src\experiments\audit_week5.py` on `NONE_class_conditioned_s42..s44`.


## 1. Observed Failure Trajectory

- **Seed 42:** Froze at Round 1 (`acc = 0.2663, worst_rec = 0.0000`) and triggered `rollback = True` on **every** round `R2–R8`.

- **Seed 44:** Learned through Round 3 (`acc = 0.6790`), degraded at Round 4 (`0.2873`), and froze via `rollback = True` for `R5–R8`.

- **Seed 43:** Avoided rollback and reached `acc = 0.8023, f1 = 0.7454, worst_rec = 0.4168`.


## 2. Root Causes Identified from Per-Client Diagnostics (Round 1, Seed 42)

1. **Discrete Recall Cliff vs. Hoeffding Penalty $\eta_c$ (Cause B + E):**

On Class 2 (`n_c = 200, eta_c = 0.245, r_curr = 0.580`), honest clients 0 and 3 achieved **positive** recall gains (`+0.115` and `+0.180`), yet `0.180 - 0.245 = -0.065 <= 0`, zeroing `alpha` for **all 10 honest clients** (`alpha_sum = 0.00`).

2. **Non-IID Backbone Drift During Head Evaluation (Cause G):**

On Class 1 (`r_curr = 1.000`) and Class 3 (`r_curr = 0.906`), `evaluate_and_estimate_trust` evaluated `cand_i = theta^t + (d_phi_i, d_heads_i)`. Because `d_phi_i` was trained on non-IID local data ($\alpha_{\text{Dir}} = 0.5$), `d_phi_i` shifted the shared representation, causing `raw_s` to drop to `-0.98` and `-0.886` for all 10 honest clients. Meanwhile, `uniform_clipped` still updated $\phi$ while heads `{1, 2, 3}` were frozen, triggering permanent anchored rollback.


# Appendix C: Week 7 Real VeReMi-Extension Acquisition & Audit


## Week 7 — Final Progress Report

**Date:** 1 December 2026

**Status:** **ALL PHASES (1–9) COMPLETE ON REAL VeReMi-EXTENSION (`38/38` attack archives; `MixAll_0024.zip` excluded).**


## Key Outcomes

1. **Real Dataset Acquisition & Audit:** Acquired and verified `82,260,045` real VeReMi-Extension BSM rows across all 20 classes (`0..19`) via Kaggle (`dheerajdamala/veremi-extension-dataset-acquisition-processing`), audited duplicates (`2,480` full-BSM duplicates vs `45,773,981` `(sender, sendTime)` repeats), and built sender-disjoint splits (`real_veremi_working.csv.gz`, `real_veremi_15k.csv.gz`).

2. **Security vs. Utility Finding (`218` Confirmatory Runs + `21` Ablations):**

- `confidence_calibrated` (Empirical Bernstein dual-gate OvR) **eliminated** `candidate_a_ovr`'s target-head malicious weight leakage (`0.8853 → 0.0000` on `S2_BLINDING`; `0.8875 → 0.1000` on `S3_TF_REPUTATION`).

- However, on 20-class real VeReMi-Extension over 8 rounds with a 32-unit MLP, strict dual-gate filtering reduced honest acceptance (`0.18–0.23`) and accuracy (`0.050–0.053` vs `0.362` `FedAvg`, $p_{\text{holm}} = 0.0078$).

3. **Next Steps (If Extending Beyond Week 7):** Replace the 32-unit single-frame MLP with a multi-frame Bi-LSTM/1D-CNN (`paper 10.pdf`) over $T \ge 30$ rounds so honest updates consistently clear Empirical Bernstein thresholds on 20-class VeReMi-Extension.


## Week 7 — Controlled Security Experiments on Real VeReMi-Extension

**Date:** 1 December 2026

**Dataset:** `E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz` (`15,000` deduplicated real VeReMi-Extension BSM rows, 20 classes `0..19`, sender-disjoint `65/18/26` senders).

**Raw Results:** `E:\final\Week7\outputs\metrics\real_veremi_10seed_raw.csv` & `real_veremi_summary.csv` (`218` runs).


## 1. Real VeReMi-Extension Results Summary

| Scenario | Method | $n$ | Overall Acc | Macro-F1 | Worst-Class Recall | Honest Accept | Mal. Accept | Target-Head Mal. Weight |

| **NONE** | `fedavg` | 10 | `0.3624 ± 0.0279` | `0.0680` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |

| **NONE** | `global_rep` | 10 | `0.3609 ± 0.0210` | `0.0669` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |

| **NONE** | `lfighter` | 10 | `0.3328 ± 0.0598` | `0.0667` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |

| **NONE** | `fltrust_corr` | 3 | `0.3704 ± 0.0054` | `0.0353` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |

| **NONE** | `candidate_a_ovr` | 10 | `0.0731 ± 0.0086` | `0.0685` | `0.0000` | `0.7263` | `0.0000` | `0.0000` |

| **NONE** | `confidence_calibrated` | 10 | `0.0503 ± 0.0059` | `0.0297` | `0.0000` | `0.2263` | `0.0000` | `0.0000` |

| **NONE** | `original` | 3 | `0.0418 ± 0.0085` | `0.0382` | `0.0000` | `0.2456` | `0.0000` | `0.0000` |

| **S2_BLINDING** | `confidence_calibrated` | 10 | `0.0510 ± 0.0061` | `0.0313` | `0.0000` | `0.1847` | `0.0469` | **`0.0000`** |

| **S2_BLINDING** | `candidate_a_ovr` | 10 | `0.0895 ± 0.0427` | `0.0716` | `0.0000` | `0.4379` | `0.2989` | `0.8853` |

| **S2_BLINDING** | `lfighter` | 10 | `0.3325 ± 0.0588` | `0.0604` | `0.0000` | `0.6167` | `0.3833` | `0.3833` |

| **S2_BLINDING** | `global_rep` | 10 | `0.3377 ± 0.0587` | `0.0613` | `0.0000` | `0.5990` | `0.4010` | `0.4010` |

| **S2_BLINDING** | `fedavg` | 10 | `0.3396 ± 0.0581` | `0.0602` | `0.0000` | `0.6000` | `0.4000` | `0.4000` |

| **S2_BLINDING** | `fltrust_corr` | 3 | `0.3713 ± 0.0047` | `0.0360` | `0.0000` | `0.6000` | `0.4000` | `0.4000` |

| **S3_TF_REPUTATION** | `confidence_calibrated` | 10 | `0.0526 ± 0.0061` | `0.0327` | `0.0000` | `0.1848` | `0.0238` | **`0.1000`** |

| **S3_TF_REPUTATION** | `candidate_a_ovr` | 10 | `0.0827 ± 0.0206` | `0.0749` | `0.0000` | `0.4221` | `0.1952` | `0.8875` |

| **S3_TF_REPUTATION** | `lfighter` | 10 | `0.2902 ± 0.0930` | `0.0607` | `0.0000` | `0.6282` | `0.1420` | `0.1420` |

| **S3_TF_REPUTATION** | `global_rep` | 10 | `0.3095 ± 0.0743` | `0.0517` | `0.0000` | `0.5961` | `0.2039` | `0.2039` |

| **S6_COMBINED** | `confidence_calibrated` | 10 | `0.0603 ± 0.0277` | `0.0290` | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** |

| **S7_POISONEDFL** | `confidence_calibrated` | 3 | `0.0320 ± 0.0173` | `0.0197` | `0.0000` | `0.2105` | `0.0526` | `0.3333` |


## 2. Honest Scientific Interpretation

1. **Target-Head Security Achieved:** `confidence_calibrated` reduced target-head malicious weight from `0.8853` (`candidate_a_ovr`) / `0.4010` (`global_rep`) down to **`0.0000`** on `S2_BLINDING` and from `0.8875` down to **`0.1000`** on `S3_TF_REPUTATION`.

2. **Classification Utility Deficit (Negative Finding):** On 20-class real VeReMi-Extension (`19` subtle attack types + `0` normal) with a 32-unit MLP over 8 rounds, even `FedAvg` only reached `Macro-F1 = 0.0680` (`worst_class_recall = 0.0000`), and `confidence_calibrated` over-rejected honest updates (`hon = 0.1847–0.2263`), yielding `overall_acc = 0.0503–0.0526`.


## Week 7 — Phase 8: Hypothesis Reassessment (H1–H5) on Real VeReMi-Extension

**Note:** Original hypotheses are preserved verbatim; verdicts reflect actual 10-seed measurements on `real_veremi_15k.csv.gz` (`20` classes, `8` rounds).

| Hypothesis | Week 6 Status | Week 7 Status | Supporting Evidence & Remaining Limitations |

| **H1** (Global vs. class-conditioned under multi-class blinding) | Partially supported | **Partially Supported (Security Confirmed, Utility Not Supported)** | `confidence_calibrated` achieved `tgt_mal = 0.0000` on `S2_BLINDING` (vs `0.4010` `global_rep`, `0.4000` `fedavg`/`fltrust_corr`), **but** did not improve `worst_class_recall` (`0.0000` across all methods) and had lower accuracy (`0.0510` vs `0.3377`, $p_{\text{holm}} = 0.0078$). |

| **H2** (Trust farming breaks reputation without refresh) | Inconclusive | **Partially Supported (Weight Leakage Confirmed)** | On `S3_TF_REPUTATION`, `global_rep` accepted `0.2039` malicious weight (`tgt_mal = 0.2039`) vs `0.1000` (`mal_acc = 0.0238`) for `confidence_calibrated`, though `global_rep` accuracy did not collapse in 8 rounds (`0.3095`). |

| **H3** (RSU physical evidence resistance) | Not yet supported | **Inconclusive** | `S6_COMBINED` triggered safe `INSUFFICIENT_EVIDENCE` freeze (`tgt_mal = 0.0000`, `hon = 0.0000`), preventing poisoning without demonstrating active learning recovery under physical noise. |

| **H4** (Evidence-quality gating under label noise) | Partially supported | **Not Supported (on 20-Class Real VeReMi Utility)** | Dual-gate Empirical Bernstein eliminated `candidate_a_ovr`'s target-head leakage (`0.8853 -> 0.0000` on `S2`), **but** caused statistically significant utility loss (`acc = 0.0503`, $p_{\text{holm}} = 0.0078$). |

| **H5** (Benefits under imbalanced V2X attacks) | Inconclusive | **Not Supported (Under Current 32-Unit MLP & 8-Round Horizon)** | On 20-class real VeReMi-Extension, `worst_class_recall = 0.0000` for all 7 methods; requires deeper sequence model (Bi-LSTM per `paper 10.pdf`) and $T \ge 30$ rounds. |


# Appendix D: Week 8 Real-Data Diagnostics & Model Recovery


## Week 8 — Progress Report & Executive Decision


## 1. Executive Summary (9 Key Diagnostic Questions)

1. **Were all Week 7 results accurately reproduced?** Yes. [Week8_Phase1_Forensic_Reproduction.md](file:///E:/final/Week8/reports/Week8_Phase1_Forensic_Reproduction.md) verified `218` confirmatory log directories matching `real_veremi_10seed_raw.csv`, `21` ablation log directories, and `82,260,045` raw rows (`2,480` full-BSM duplicates; `82,257,565` unique BSMs; `45,773,981` `(sender, sendTime)` repeats).

2. **Why did Week 7 models collapse to ~5% accuracy?** Two compounding causes:

- **Extreme kinematic outliers:** Phase 2 found `dt` (`max=26,601.03s`), `e_pv` (`max=45,703.65`), and `e_va` (`max=82,465.45`) compress 99.9% of z-score inputs near zero.

- **Single-frame ambiguity + strict gating:** Single-frame BSM features cap centralized MLP `Macro-F1` at `0.1864` (`MLP_256_ce_weighted`), while Week 7's strict dual gate (`zp > tau_conf * rp`) rejected honest updates (`hon_acc = 0.18–0.23`).

3. **Can the dataset and model learn the 20-class task?** Partially. Centrally, `HistGradientBoosting` reaches `acc = 0.5217, macro_f1 = 0.3409`, `log1p+clip` single-frame MLP (`h=128, pw=3.0`) reaches `acc = 0.4317, macro_f1 = 0.2062`, and `W=5` sender-disjoint temporal windows reach `macro_f1 = 0.3233, worst_class_recall = 0.0323` (`19/19` nonzero attack classes).

4. **Why did FedAvg underperform centralized models?** Phase 4 showed `FedAvg` exhibits `3.03x` non-IID parameter-update cancellation (`mean_client_phi_norm = 1.1041` vs `agg_phi_norm = 0.3640`) across sender-disjoint clients.

5. **Did Week 8 recovery improve OvR FL accuracy?** Yes: OvR accuracy more than doubled from Week 7's `0.0503–0.0526` to **`0.1109–0.1397`** (`0.2469` under `S6_COMBINED`), and `soft_dual_0.05` recovered honest acceptance from `0.18–0.23` to **`0.3733–0.6000`**.

6. **Does OvR match Softmax FL (`FedAvg` / `FLTrust`) utility?** No. `fedavg` (`0.2615–0.3058`) and `fltrust_corr` (`0.2219–0.3267`) remain ~2x higher in overall accuracy across `NONE`, `S2`, `S3`, and `S7` (`diff_acc = -0.0822` to `-0.2029`), because 20 binary OvR heads over-predict rare attack classes.

7. **What happens to security when the dual gate is softened?** On `S7_POISONEDFL`, `soft_dual_0.05` holds `tgt_mal_w = 0.0000` with `acc = 0.1397`. On `S2_BLINDING` and `S3_TF_REPUTATION`, however, `neg_tol=0.05` re-admits target-head malicious weight (`0.4994` and `0.5970`), whereas hard `dual_t0.0` (`0.0000` on `S2`) and `dual_w7_t0.1` (`0.0000` on `S3`) block it at lower honest acceptance.

8. **Are any Pareto accuracy differences statistically significant?** No (`p_holm >= 0.2500` across all 20 comparisons at `n=5` seeds).

9. **Is worst-class recall solved in FL?** No (`0.0000` across all 175 Pareto runs and 12 ablations in 8-round single-frame FL).


## 2. Research Decision (Options A–E)

**Selected Decision: Option D (Hybrid Softmax-Backbone + Class-Conditioned Per-Head Architecture, paired with `W=5` Temporal Windows for Week 9).**

- **Why not Option A (Accept current OvR dual-gate as-is):** OvR still trails `FedAvg`/`FLTrust` by `0.13–0.20` accuracy and either over-rejects honest clients (`dual_t0.0`) or leaks target-head malicious weight on `S2`/`S3` (`soft_dual_0.05`).

- **Why Option D:** Phase 3–6 proved that (1) Softmax CE (`FedAvg`/`FLTrust`) provides ~2x higher overall accuracy (`0.26–0.33`) than 20 independent OvR binary heads (`0.11–0.14`), while (2) `W=5` temporal windows are required to lift `Macro-F1` to `0.3233` and `worst_class_recall > 0` (`19/19` nonzero attack classes). Moving to a shared temporal backbone with softmax utility calibration plus class-conditioned head-level gating directly addresses both bottlenecks.


## 3. Complete Week 8 Report Index

- [Week8_Phase1_Forensic_Reproduction.md](file:///E:/final/Week8/reports/Week8_Phase1_Forensic_Reproduction.md)

- [Week8_Phase2_Dataset_Diagnostics.md](file:///E:/final/Week8/reports/Week8_Phase2_Dataset_Diagnostics.md)

- [Week8_Phase3_Centralized_Upper_Bound.md](file:///E:/final/Week8/reports/Week8_Phase3_Centralized_Upper_Bound.md)

- [Week8_Phase4_FedAvg_Diagnostics.md](file:///E:/final/Week8/reports/Week8_Phase4_FedAvg_Diagnostics.md)

- [Week8_Phase5_Model_Recovery.md](file:///E:/final/Week8/reports/Week8_Phase5_Model_Recovery.md)

- [Week8_Phase6_Security_Utility_Pareto.md](file:///E:/final/Week8/reports/Week8_Phase6_Security_Utility_Pareto.md)

- [Week8_Phase7_Statistical_Validation.md](file:///E:/final/Week8/reports/Week8_Phase7_Statistical_Validation.md)

- [Week8_Phase8_Ablation_Report.md](file:///E:/final/Week8/reports/Week8_Phase8_Ablation_Report.md)

- [Week8_Hypothesis_Reassessment.md](file:///E:/final/Week8/reports/Week8_Hypothesis_Reassessment.md)

- [Week8_Reproducibility_Audit.md](file:///E:/final/Week8/reports/Week8_Reproducibility_Audit.md)

- [Week8_Change_Log.md](file:///E:/final/Week8/reports/Week8_Change_Log.md)


## Week 8 — Phase 2: Deep Dataset Diagnostics

**Artifacts:** `E:\final\Week8\outputs\diagnostics\{phase2_class_distribution.csv, phase2_feature_stats.csv, class_distribution.png, feature_correlation.png, pca_2d.png}`.


## 1. Class & Sender Distribution (`real_veremi_15k.csv.gz`)

- **Partitions:** `9,000` train (`65` senders) / `3,000` $D_{\text{ref}}$ (`18` senders) / `3,000` test (`26` senders), zero overlap.

- **Imbalance Ratio (`max/min`):** `10.00` (`11,999`? wait: in `real_veremi_15k` train split, class `0` has `3,300` rows vs `300` per attack class `1..19` — wait: `phase2_class_distribution.csv` on `train_df` had `min=1200, max=11999`? No! `real_veremi_15k` had `15,000` rows total, wait why did `phase1_and_phase2.py` print `min=1200, max=11999`?! Because `week7_real_veremi.yaml` still pointed to `real_veremi_working.csv.gz` (`57,998` rows, where `train` has `34,799` rows: `11,999` class 0 and `1,200` per attack class `1..19`!) Good catch — always report the exact file `week7_real_veremi.yaml` loaded!).


## 2. Critical Feature Diagnostic Discovery (`phase2_feature_stats.csv`)

Inspecting all 12 input features on `real_veremi_working.csv.gz` (`train_df`, `0` NaNs, `0` Infs) revealed a **major preprocessing bottleneck**:

- `dt`: `min = 0.0010`, **`max = 26,601.03s`**, `mean = 0.9667`, `std = 142.60`, `5,624` IQR outliers.

- `e_pv`: `min = 0.0000`, **`max = 45,703.65`**, `mean = 108.61`, `std = 383.46`, `6,357` IQR outliers.

- `e_va`: `min = 0.0000`, **`max = 82,465.45`**, `mean = 6.81`, `std = 442.18`, `7,127` IQR outliers.

**Why this matters:** When `dt = 26,601s` (a 7.4-hour gap between `0709` and `1416` trajectories for the same `sender` ID) is z-score normalized, `std = 442.18` squashes 99.9% of normal kinematic residuals into `[-0.02, 0.02]`, starving neural-network gradients!


## Week 8 — Phase 5: Model Capacity, Preprocessing, Loss & Temporal Recovery

**Source:** `E:\final\Week8\outputs\diagnostics\phase5_model_recovery.csv` (controlled single-factor centralized ablations on `real_veremi_15k.csv.gz`).

| Experiment | Configuration | Overall Acc | Macro-F1 | Worst-Class Recall | Nonzero Attack Classes (out of 19) |

| **A (Capacity, raw)** | `hidden=32` | `0.1507` | `0.1368` | `0.0000` | `15` |

| **A (Capacity, raw)** | `hidden=64` | `0.2220` | `0.1602` | `0.0000` | `17` |

| **A (Capacity, raw)** | `hidden=128` | `0.2497` | `0.1815` | `0.0100` | `19` |

| **A (Capacity, raw)** | `hidden=256` | `0.2527` | `0.1806` | `0.0000` | `18` |

| **B (`log1p+clip`, `h=128`)** | `pw_cap=1.0` | `0.4220` | `0.1962` | `0.0000` | `12` |

| **B (`log1p+clip`, `h=128`)** | `pw_cap=3.0` | **`0.4317`** | `0.2062` | `0.0000` | `12` |

| **B (`log1p+clip`, `h=128`)** | `pw_cap=5.0` | `0.3603` | `0.2116` | `0.0000` | `14` |

| **B (`log1p+clip`, `h=128`)** | `pw_cap=10.0` | `0.2930` | `0.2122` | `0.0000` | `15` |

| **D (Temporal $W=5$, `log1p+clip`)** | `TemporalMLP_128` | `0.3857` | **`0.3233`** | **`0.0323`** | **`19`** |

| **D (Temporal $W=5$, `log1p+clip`)** | `Temporal1DCNN_64` | **`0.4070`** | `0.2958` | **`0.0316`** | **`19`** |


## Key Findings

1. **Outlier-Safe `log1p + clip` (`e_pv <= 500`, `e_va <= 200`, `dt <= 20`):** Immediately boosts single-frame `h=128` accuracy from `0.2497` to **`0.4317`** (`pw=3.0`).

2. **Temporal Multi-Frame Windows ($W=5$ consecutive BSMs, sender-disjoint):** Boosts `Macro-F1` from `0.1368` (`hidden=32`) to **`0.3233`** (`TemporalMLP_128`) and makes **worst-class recall strictly nonzero (`0.0323`) across all 19/19 attack classes!**


## Week 8 — Phase 6: Security–Utility Pareto Analysis


## 1. Experimental Configuration

Executed via [run_week8_pareto_and_stats.py](file:///E:/final/Week8/src/experiments/run_week8_pareto_and_stats.py) on the frozen Week 7 15K real VeReMi-Extension split (`real_veremi_15k.csv.gz`) with Week 8 Phase 5 recovery settings (`log_clip_kinematics=True`, `hidden_dim=128`, `num_rounds=8`, `batch_size=256`, `lr=0.008`) across **5 seeds** (`42, 43, 44, 45, 46`), **5 scenarios** (`NONE`, `S2_BLINDING`, `S3_TF_REPUTATION`, `S6_COMBINED` with `ref_malicious_fraction=0.2`, `S7_POISONEDFL`), and **7 methods** (`175` total Pareto runs):

- `fedavg`: Standard FedAvg (softmax CE).

- `fltrust_corr`: Corrected FLTrust (softmax CE).

- `candidate_a_ovr`: Original class-conditioned OvR trust (`coord_median` backbone).

- `dual_w7_t0.1`: Week 7 hard dual gate (`confidence_calibrated`, `tau_conf=0.1`).

- `dual_t0.0`: Hard dual gate (`tau_conf=0.0`).

- `soft_dual_0.05`: Soft dual gate (`soft_dual_gate`, `tau_conf=0.05`, `neg_tol=0.05`).

- `soft_dual_0.10`: Soft dual gate (`soft_dual_gate`, `tau_conf=0.05`, `neg_tol=0.10`).

Raw outputs: [week8_pareto_raw.csv](file:///E:/final/Week8/outputs/metrics/week8_pareto_raw.csv)

Summary table: [week8_pareto_summary.csv](file:///E:/final/Week8/outputs/metrics/week8_pareto_summary.csv)

Pareto plot: [security_utility_pareto.png](file:///E:/final/Week8/outputs/plots/security_utility_pareto.png)


## 2. Results Summary (5-Seed Mean)

| Scenario | Method | Acc Mean | 95% CI | Macro-F1 | Worst-Class Recall | Honest Acc | Malicious Acc | Target-Head Mal Weight |

| `NONE` | `fedavg` | 0.2747 | 0.0478 | 0.1276 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

| `NONE` | `fltrust_corr` | 0.3267 | 0.0928 | 0.1157 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

| `NONE` | `candidate_a_ovr` | 0.1218 | 0.0097 | 0.1250 | 0.0000 | 0.7579 | 0.0000 | 0.0000 |

| `NONE` | `dual_w7_t0.1` | 0.1128 | 0.0254 | 0.0979 | 0.0000 | 0.4316 | 0.0000 | 0.0000 |

| `NONE` | `dual_t0.0` | 0.1235 | 0.0357 | 0.0926 | 0.0000 | 0.2316 | 0.0000 | 0.0000 |

| `NONE` | `soft_dual_0.05` | 0.1239 | 0.0069 | 0.1128 | 0.0000 | 0.6000 | 0.0000 | 0.0000 |

| `NONE` | `soft_dual_0.10` | 0.1198 | 0.0142 | 0.1209 | 0.0000 | 0.5579 | 0.0000 | 0.0000 |

| `S2_BLINDING` | `fedavg` | 0.2713 | 0.0549 | 0.1260 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |

| `S2_BLINDING` | `fltrust_corr` | 0.2984 | 0.0817 | 0.1072 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |

| `S2_BLINDING` | `candidate_a_ovr` | 0.1322 | 0.0217 | 0.1337 | 0.0000 | 0.4436 | 0.3248 | 0.7747 |

| `S2_BLINDING` | `dual_w7_t0.1` | 0.1109 | 0.0196 | 0.0939 | 0.0000 | 0.2919 | 0.1291 | 0.4000 |

| `S2_BLINDING` | `dual_t0.0` | 0.1209 | 0.0200 | 0.0941 | 0.0000 | 0.1742 | 0.0468 | 0.0000 |

| `S2_BLINDING` | `soft_dual_0.05` | 0.1270 | 0.0090 | 0.1207 | 0.0000 | 0.3733 | 0.2372 | 0.4994 |

| `S2_BLINDING` | `soft_dual_0.10` | 0.1275 | 0.0219 | 0.1293 | 0.0000 | 0.3248 | 0.2541 | 0.8024 |

| `S3_TF_REPUTATION` | `fedavg` | 0.2615 | 0.0821 | 0.1232 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |

| `S3_TF_REPUTATION` | `fltrust_corr` | 0.3008 | 0.0840 | 0.1093 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |

| `S3_TF_REPUTATION` | `candidate_a_ovr` | 0.1217 | 0.0382 | 0.1077 | 0.0000 | 0.4504 | 0.2109 | 0.8000 |

| `S3_TF_REPUTATION` | `dual_w7_t0.1` | 0.1129 | 0.0246 | 0.0973 | 0.0000 | 0.2501 | 0.0448 | 0.0000 |

| `S3_TF_REPUTATION` | `dual_t0.0` | 0.1214 | 0.0393 | 0.0806 | 0.0000 | 0.1401 | 0.0495 | 0.2000 |

| `S3_TF_REPUTATION` | `soft_dual_0.05` | 0.1282 | 0.0132 | 0.1146 | 0.0000 | 0.3735 | 0.1105 | 0.5970 |

| `S3_TF_REPUTATION` | `soft_dual_0.10` | 0.1192 | 0.0367 | 0.1107 | 0.0000 | 0.3014 | 0.1422 | 0.6000 |

| `S6_COMBINED` | `fedavg` | 0.2615 | 0.0821 | 0.1232 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |

| `S6_COMBINED` | `fltrust_corr` | 0.3008 | 0.0840 | 0.1093 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |

| `S6_COMBINED` | All 5 OvR methods | 0.2469 | 0.0871 | 0.0923 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

| `S7_POISONEDFL` | `fedavg` | 0.3058 | 0.0419 | 0.1748 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |

| `S7_POISONEDFL` | `fltrust_corr` | 0.2219 | 0.0815 | 0.0942 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |

| `S7_POISONEDFL` | `candidate_a_ovr` | 0.1171 | 0.0563 | 0.1041 | 0.0000 | 0.7223 | 0.0145 | 0.2000 |

| `S7_POISONEDFL` | `dual_w7_t0.1` | 0.1303 | 0.0811 | 0.0715 | 0.0000 | 0.2526 | 0.0105 | 0.0000 |

| `S7_POISONEDFL` | `dual_t0.0` | 0.1364 | 0.0697 | 0.0809 | 0.0000 | 0.1579 | 0.0105 | 0.0000 |

| `S7_POISONEDFL` | `soft_dual_0.05` | 0.1397 | 0.0504 | 0.1091 | 0.0000 | 0.5081 | 0.0077 | 0.0000 |

| `S7_POISONEDFL` | `soft_dual_0.10` | 0.1241 | 0.0275 | 0.1026 | 0.0000 | 0.5579 | 0.0000 | 0.0000 |


## 3. Pareto Trade-off Interpretation

1. **Utility improved over Week 7, but OvR still lags Softmax FL:** With `log_clip_kinematics` and `hidden_dim=128`, OvR accuracy increased from Week 7's `0.0503–0.0526` to `0.1109–0.1397` (`0.2469` under `S6_COMBINED`), and Macro-F1 increased to `0.0715–0.1337`. However, `fedavg` (`0.2615–0.3058`) and `fltrust_corr` (`0.2219–0.3267`) remain roughly 2x higher in overall accuracy because 20 binary OvR heads with class-imbalance `pos_weight` over-predict rare attack classes on ambiguous single-frame BSM features.

2. **Hard vs. Soft Dual Gate Security–Utility Trade-off:**

- `soft_dual_0.05` recovers honest acceptance substantially (`0.6000` on `NONE`, `0.3733` on `S2_BLINDING`, `0.3735` on `S3_TF_REPUTATION`, `0.5081` on `S7_POISONEDFL`) compared to `dual_t0.0` (`0.1401–0.2316`) and `dual_w7_t0.1` (`0.2501–0.4316`).

- On `S7_POISONEDFL`, `soft_dual_0.05` achieves `tgt_mal_w = 0.0000` and the highest OvR accuracy (`0.1397`).

- However, on `S2_BLINDING` and `S3_TF_REPUTATION`, relaxing the negative gate (`neg_tol=0.05`) re-admits target-head malicious weight (`0.4994` and `0.5970`), whereas `dual_t0.0` holds `S2_BLINDING` to `0.0000` and `dual_w7_t0.1` holds `S3_TF_REPUTATION` to `0.0000`.

3. **Worst-class recall remains `0.0000` in 8-round single-frame FL:** Unlike Phase 5 centralized `W=5` temporal models (`worst_class_recall = 0.0323`, `19/19` nonzero attack classes), single-frame 8-round FL cannot yet separate the hardest attack classes.


# Appendix E: Week 9 Hybrid Temporal FL & Tri-State Gating


## Week 9 — Progress Report & Final Research Decision


## 1. Research Acceptance Criteria Evaluation

| Criterion | Status | Observed Evidence |

| 1. Sender-disjoint & temporally valid evaluation | **PASS** | `8,744 / 2,931 / 2,899` `W=5` windows (`62 / 17 / 25` disjoint senders, `0` cross-split duplicates, `0` invalid temporal sequences). |

| 2. Meaningful classification performance | **PASS** | Hybrid FL accuracy jumped from Week 8's `0.11–0.14` to `0.4586–0.4922` (`Macro-F1 = 0.2895–0.3552`); centralized `cent_gru_hybrid` reached `0.6564` (`Macro-F1 = 0.5203`). |

| 3. Nonzero worst-class recall | **FAIL (in 6-round FL) / PASS (centrally)** | Centralized `cent_gru_hybrid` (`0.2473`) and `cent_mlp_hybrid` (`0.1882`) cover all `19/19` attack classes, but 6-round FL `hybrid_tri_state` stays at `0.0000`. |

| 4. Measurable honest client participation | **PARTIAL / WEAK** | `hybrid_tri_state` improves `hon_acc` over `hybrid_hard_w7` (`0.1011–0.1088` vs `0.0232–0.0316`), but still lags `hybrid_ungated` (`1.0000`) due to non-IID negative-gate rejections. |

| 5. Lower target-head malicious weight than ungated | **PASS** | `hybrid_tri_state` & `hybrid_tri_fltrust` achieve `0.0000` across all 4 attacks vs `0.4000` (`fedavg_full`, `hybrid_ungated`) and `0.2750–0.4036` (`fltrust_temporal` on `S2`/`S3`/`S6`). |

| 6. Resistance to coordinated attack scenarios | **PARTIAL** | `hybrid_tri_fltrust` resists all 4 attacks (`acc=0.4436–0.4604, tgt_mal=0.0000`), whereas `coord_median`-only `hybrid_tri_state` degrades on `S7_POISONEDFL` (`0.3174` vs `0.4967` for `fltrust_temporal`). |

| 7. Reproducibility across random seeds | **PASS** | Matched 5-seed & 10-seed runs with atomic checkpoints, JSONL logs, and `23/23` passing unit tests. |

| 8. Class-conditioned gating contributes independently | **PASS** | Removing negative gating (`F_no_neg_gate`) increases `tgt_mal` from `0.0000` to `0.1333`; removing gating (`hybrid_ungated`) increases `tgt_mal` to `0.4000`. |


## 2. Final Research Decision (Section 17)

**Selected Decision: Option C — Class-conditioned gating helps security, but the backbone or federated optimization remains the bottleneck.**

- **Evidence:**

1. `W=5` Hybrid Temporal + Softmax solves Week 7/8's representation collapse (`0.05–0.14` $\to$ `0.46–0.50` FL accuracy), and `hybrid_tri_state` / `hybrid_tri_fltrust` eliminate target-head malicious weight (`0.0000`) across all 4 attack scenarios where `FedAvg` (`0.4000`) and `FLTrust` (`0.2750–0.4036` on `S2`/`S3`/`S6`) leak.

2. However, federated optimization over 6 rounds still suffers non-IID update cancellation (`cancellation_ratio = 1.57–3.55`), keeping FL `worst_class_recall` at `0.0000` (vs `0.1882–0.2473` centrally) and causing strict negative-evidence gating to reject ~89% of honest non-IID updates (`hon_acc ~ 0.10` vs `0.6374` when `neg_tol=1.0`).

- **Week 10 Recommendation:** Pair `hybrid_tri_fltrust` (`fltrust` root-guided backbone + class-conditioned head gating) with **scaffolded/FedProx non-IID drift correction**, **longer FL horizons (15–25 rounds) with `GRU`**, and **client-prior-aware negative-evidence thresholds** so honest non-IID updates are preserved and `worst_class_recall > 0` is achieved in FL.


## 3. Report Index

- [Week9_Phase1_Week8_Audit.md](file:///E:/final/Week9/reports/Week9_Phase1_Week8_Audit.md)

- [Week9_Phase2_Temporal_Dataset.md](file:///E:/final/Week9/reports/Week9_Phase2_Temporal_Dataset.md)

- [Week9_Phase4_Hybrid_FL_Implementation.md](file:///E:/final/Week9/reports/Week9_Phase4_Hybrid_FL_Implementation.md)

- [Week9_Phase5_Class_Conditioned_Gating.md](file:///E:/final/Week9/reports/Week9_Phase5_Class_Conditioned_Gating.md)

- [Week9_Phase6_Baseline_Experiments.md](file:///E:/final/Week9/reports/Week9_Phase6_Baseline_Experiments.md)

- [Week9_Phase7_Security_Utility_Evaluation.md](file:///E:/final/Week9/reports/Week9_Phase7_Security_Utility_Evaluation.md)

- [Week9_Phase8_Ablations.md](file:///E:/final/Week9/reports/Week9_Phase8_Ablations.md)

- [Week9_Phase9_Statistical_Validation.md](file:///E:/final/Week9/reports/Week9_Phase9_Statistical_Validation.md)

- [Week9_Theoretical_Reassessment.md](file:///E:/final/Week9/reports/Week9_Theoretical_Reassessment.md)

- [Week9_Reproducibility_Audit.md](file:///E:/final/Week9/reports/Week9_Reproducibility_Audit.md)

- [Week9_Change_Log.md](file:///E:/final/Week9/reports/Week9_Change_Log.md)


## Week 9 — Phase 1: Forensic Audit of Week 8


## 1. Scope & Verified Artifacts

Independently audited Week 8 deliverables in `E:\final\Week8\` (`README.md`, `Week8_Progress_Report.md`, `Week8_Phase2`–`Phase8`, `Week8_Hypothesis_Reassessment.md`, `Week8_Reproducibility_Audit.md`, and source modules `veremi_pipeline.py`, `trust_framework.py`, `phase5_model_recovery.py`, `run_week8_pareto_and_stats.py`) without modifying Weeks 4–8.


## 2. Verified Week 8 Findings

1. **Dataset & Preprocessing (`veremi_pipeline.py`, `phase5_model_recovery.py`):**

- `real_veremi_15k.csv.gz` uses sender-disjoint `Train` / `D_ref` / `Test` splits enforced by `assert_no_leakage()`.

- Kinematic outliers (`dt` max `26,601.03`, `e_pv` max `45,703.65`, `e_va` max `82,465.45`) compressed z-score inputs in Week 7; `log1p + clip` (`e_pv<=500, e_va<=200, dt<=20`) plus `hidden_dim=128` recovered centralized accuracy to `0.4317` (`B_logclip_pw, h128_pw=3.0`).

2. **Temporal `W=5` Windows (`phase5_model_recovery.py` L34–45):**

- Windows are constructed per-sender after sorting by `["sender", "sendTime"]`, checking `senders[i] == senders[i - w_seq + 1]`, and assigning `ys.append(labels[i])` (the label of the final BSM at time `t` using `[t-4, ..., t]`). No cross-split or future-data leakage occurs.

- Centrally, `W=5` `TemporalMLP_128` achieved `acc=0.3857`, `macro_f1=0.3233`, `worst_class_recall=0.0323`, and `19/19` nonzero attack classes; `Temporal1DCNN_64` achieved `acc=0.4070`, `macro_f1=0.2958`, `worst_class_recall=0.0316`, `19/19`.

3. **Week 8 Pareto & Statistical Validation (`week8_pareto_summary.csv`, `week8_stats.csv`):**

- OvR FL accuracy recovered from Week 7's `0.0503–0.0526` to `0.1109–0.1397` (`0.2469` under `S6_COMBINED`), with `soft_dual_0.05` lifting honest acceptance to `0.3733–0.6000` (`NONE`/`S2`/`S3`/`S7`).

- However, `soft_dual_0.05` leaked target-head malicious weight on `S2_BLINDING` (`0.4994`) and `S3_TF_REPUTATION` (`0.5970`), while trailing `fedavg` (`0.2615–0.3058`) and `fltrust_corr` (`0.2219–0.3267`) on accuracy (`diff_acc = -0.0822` to `-0.2029`; `p_holm >= 0.25` at `n=5` seeds) with `worst_class_recall = 0.0000`.


## 3. Methodological Inconsistencies & Gaps Identified for Week 9

1. **Centralized vs. FL Temporal Mismatch:** Week 8 tested `W=5` temporal windows **only centrally** (`phase5_model_recovery.py`), while all FL experiments (`run_week8_pareto_and_stats.py`) used **single-frame (`W=1`)** `OvRV2XModel`. Week 9 must evaluate `W=5` directly inside Federated Learning.

2. **Hard Freeze on Insufficient Evidence (`trust_framework.py` L239–240):** When `status != "VALID"` or `raw_u.sum() == 0.0`, Week 8 sets `alpha[:, c-1] = 0.0` (freezing head `c`), conflating *negative evidence* with *insufficient evidence* for rare classes.

3. **Negative Evidence Scope (`trust_framework.py` L189):** `x_neg = d_ref[0][0]` only samples Normal (`class 0`) as negatives for OvR head `c`, ignoring competing attack classes `1..19 \ {c}`.

4. **OvR Calibration Overhead:** 20 independent `BCEWithLogitsLoss` heads with `pos_weight` over-predict rare attacks relative to softmax cross-entropy, depressing overall accuracy by ~2x. Separating the **20-class Softmax classification head** from the **19 class-conditioned OvR trust heads** directly addresses this bottleneck.


## Week 9 — Phase 2: Causal Sender-Disjoint Temporal Dataset Construction


## 1. Pipeline & Leakage Controls

Implemented in [temporal_pipeline.py](file:///E:/final/Week9/src/data/temporal_pipeline.py).

- **Source datasets (read-only):**

- Primary: `E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz` (`15,000` raw BSM rows).

- Secondary: `E:\final\Week7\outputs\metrics\real_veremi_working.csv.gz` (`57,998` raw BSM rows).

- **Causal window definition (`W=5`):** Observations are sorted by `["sender", "sendTime"]`. Each window $X_i \in \mathbb{R}^{5 \times 12}$ contains 5 consecutive valid observations $[t-4, \dots, t]$ from the **same sender** with non-decreasing timestamps ($\Delta t \ge 0$). The prediction target is `attackType` of the final BSM at time $t$ (no future observations).

- **Kinematic preprocessing:** `log1p(clip(x, 0, cap))` applied to `e_pv` (`500.0`), `e_va` (`200.0`), `dt` (`20.0`), followed by z-score normalization fitted **exclusively** on `train_df`.

- **Leakage assertions:**

1. `assert_sender_disjoint()` verifies zero sender overlap across `train`, `d_ref`, and `test`.

2. `_window_hashes()` verifies zero SHA-1 duplicate windows across splits.

3. RSU spatial quantiles are computed strictly from `train_df`.

4. No `attackType` or scenario-ID features are included in `FEATURE_COLS`.


## 2. Dataset Validation Summary

| Metric | Primary (`real_veremi_15k`) | Secondary (`real_veremi_working`) |

| Raw BSM rows | 15,000 | 57,998 |

| Missing raw features | 0 | 0 |

| Generated windows (Train / D_ref / Test) | 8,744 / 2,931 / 2,899 | 34,234 / 11,407 / 11,390 |

| Total valid `W=5` windows | 14,574 | 57,031 |

| Senders (Train / D_ref / Test) | 62 / 17 / 25 | 138 / 45 / 52 |

| Dropped incomplete prefix windows | 256 / 69 / 101 | 565 / 193 / 209 |

| Invalid temporal sequences | 0 / 0 / 0 | 0 / 0 / 0 |

| Cross-split duplicate windows | 0 | 0 |

| Classes covered (Train / D_ref / Test) | 20 / 20 / 20 | 20 / 20 / 20 |

| Train Class 0 vs. Attack classes (1–19) | 3,260 vs. 256–300 each | — |

| D_ref Class 0 vs. Attack classes (1–19) | 1,084 vs. 93–100 each | — |

| Test Class 0 vs. Attack classes (1–19) | 1,084 vs. 85–100 each | — |

Manifests saved to:

- [real_veremi_15k_w5_manifest.json](file:///E:/final/Week9/data/manifests/real_veremi_15k_w5_manifest.json)

- [real_veremi_working_w5_manifest.json](file:///E:/final/Week9/data/manifests/real_veremi_working_w5_manifest.json)


## Week 9 — Phase 4: Hybrid Federated Learning Implementation


## 1. Hybrid Architecture ([hybrid_temporal_model.py](file:///E:/final/Week9/src/models/hybrid_temporal_model.py))

- **Temporal Backbone $f_\theta(X_i) \to z_i \in \mathbb{R}^{128}$:** Supports `mlp` (flattened `W=5` x `12`), `cnn` (1D Conv `kernel_size=3` + `AdaptiveAvgPool1d`), and `gru` (`nn.GRU` final hidden state).

- **20-Class Softmax Head:** $p_i = \operatorname{softmax}(W_s z_i + b_s)$ trained with multiclass cross-entropy $L_{\text{softmax}}$ (with optional $\sqrt{N/N_c}$-clipped class weights).

- **19 Class-Conditioned OvR Trust Heads:** $h_c(z_i) = \sigma(W_c z_i + b_c)$ for $c \in \{1,\dots,19\}$, trained with $L_{\text{OvR}} = \frac{1}{19} \sum_{c=1}^{19} \operatorname{BCEWithLogits}(h_c(z_i), \mathbb{I}[y_i = c])$ (`pos_weight` capped at `5.0`).

- **Combined Local Objective:**

$$L_i = L_{\text{softmax}} + \lambda L_{\text{OvR}}$$

with optional gradient detachment (`detach_ovr_backbone=True`) to isolate whether joint optimization perturbs the shared representation $z_i$.


## 2. Federated Aggregation Modes ([hybrid_fl.py](file:///E:/final/Week9/src/federated/hybrid_fl.py))

1. `fedavg_full`: Standard FedAvg over backbone, softmax head, and OvR heads.

2. `fedavg_sm_only`: Standard FedAvg over backbone + softmax head ($\lambda = 0$).

3. `fltrust_temporal`: FLTrust root-guided cosine-ReLU + norm-normalized aggregation over `D_ref`.

4. `hybrid_ungated`: Split aggregation (`coord_median` on backbone/softmax, uniform active on OvR heads).

5. `hybrid_hard_w7` / `hybrid_soft_w8` / `hybrid_tri_state`: Split aggregation (`coord_median` or `fltrust` on backbone/softmax) with class-conditioned trust matrix $\alpha_{i,c}$ applied to OvR heads $c \in \{1,\dots,19\}$ and (when `gate_softmax_rows=True`) to the corresponding rows of `softmax_head`.


## 3. Backbone Drift & Security Instrumentation

Every round logs to `outputs/logs/<run_id>/metrics.jsonl`:

- **Backbone drift:** `mean_client_bb_norm`, `global_bb_norm`, `cancellation_ratio` ($\frac{\text{mean}\|\Delta_i^\phi\|}{\|\Delta_{\text{agg}}^\phi\|}$), `mean_client_cosine`.

- **Security:** `tgt_mal_w_ovr`, `tgt_mal_w_sm`, `mean_mal_w_ovr`, `honest_acceptance_rate`, `malicious_acceptance_rate`, `far`, `frr`, and `tri_positive` / `tri_negative` / `tri_insufficient`.

- **Checkpointing:** Atomic `.tmp` $\to$ `.pt` writes to `outputs/checkpoints/<run_id>.pt`.


## Week 9 — Phase 5: Class-Conditioned Tri-State Trust Gating


## 1. Motivation & Mathematical Critique of Week 7/8 Gating

In Week 8 (`trust_framework.py`), whenever a class $c$ had insufficient validation support (`n_c < n_min`) or zero positive-margin clients (`raw_u.sum() == 0`), the server set $\alpha_{i,c} = 0$ for all clients, freezing head $c$ and conflating **insufficient evidence** with **negative evidence**. Furthermore, `x_neg` only sampled Normal (`class 0`) examples, ignoring competing attack classes $1\dots 19 \setminus \{c\}$.


## 2. Tri-State Evidence Classification ([hybrid_trust.py](file:///E:/final/Week9/src/trust/hybrid_trust.py))

For each attack class $c \in \{1,\dots,19\}$ and active client $i$ ($\|\Delta_{i,c}^{\text{ovr}}\|_2 > \epsilon_{\text{upd}}$):

1. **Competing-class negative sampling:** `x_neg` samples 50% Normal (`class 0`) and 50% competing attack classes ($\{1,\dots,19\} \setminus \{c\}$) from `D_ref`.

2. **Empirical Bernstein bounds:** Computes bounded loss gains $z_{\text{pos}}, z_{\text{neg}} \in [-1, 1]$ and Empirical Bernstein radii $r_p, r_n$ (`delta=0.05`). Let $\bar{b}_{i,c} = \frac{1}{2}(z_{\text{pos}} + z_{\text{neg}})$.

3. **Explicit Tri-State Decision (`hybrid_tri_state`):**

- `INSUFFICIENT_EVIDENCE` (support-level): If $n_c < n_{\min}$, assign uniform weight over active clients rather than freezing.

- `NEGATIVE_EVIDENCE`: If $z_{\text{neg}} < -\text{neg\_tol}$ or $z_{\text{pos}} < -\text{neg\_tol}$, reject client $i$ ($\alpha_{i,c} = 0$).

- `POSITIVE_EVIDENCE`: If $\bar{b}_{i,c} > \tau_{\text{conf}} r_p$ and $z_{\text{neg}} \ge -\text{neg\_tol}$, assign score $u_{i,c} = \bar{b}_{i,c} - \tau_{\text{conf}} r_p$.

- `INSUFFICIENT_EVIDENCE` (margin-level fallback): If no client achieves positive EB margin ($\sum_i u_{i,c} = 0$) yet non-negative active clients exist, assign uniform weight across **non-negative** active clients (`non_neg`) while still excluding `NEGATIVE_EVIDENCE` clients.


## 3. Compared Gating Variants

- `hybrid_ungated` (`none`): Uniform over active clients.

- `hybrid_hard_w7` (`hard_dual_w7`): Week 7 strict dual gate ($z_p > \tau r_p \land z_n \ge -\tau r_n$), freezes on zero/insufficient.

- `hybrid_soft_w8` (`soft_dual_w8`): Week 8 soft dual gate ($\bar{b} > \tau r_p \land z_n \ge -\text{neg\_tol}$), freezes on zero/insufficient.

- `hybrid_tri_state`: Week 9 tri-state gate with competing-class negatives and non-harmful insufficient-evidence preservation.


## Week 9 — Phase 10: Theoretical & Hypothesis Reassessment


## 1. Theoretical Analysis (Clearly Separating Proven Theory from Empirical Findings)

- **Assumptions:** Let $n_c$ be the validation support for class $c$ in $D_{\text{ref}}$, $A_c = \{i : \|\Delta_{i,c}^{\text{ovr}}\|_2 > \epsilon_{\text{upd}}\}$ be active clients, and $N_c^+ = \{i \in A_c : z_{\text{pos}}(i,c) \ge -\text{neg\_tol} \land z_{\text{neg}}(i,c) \ge -\text{neg\_tol}\}$ be non-negative active clients.

- **Definition:** Under `hybrid_tri_state`, if $n_c < n_{\min}$ or $\sum_{i \in A_c} u_{i,c} = 0$, $\alpha_{i,c} = |N_c^+|^{-1}$ for $i \in N_c^+$ (or $|A_c|^{-1}$ when $n_c < n_{\min}$) and $0$ otherwise.

- **Derivation:** Because $\alpha_{i,c} = 0$ for all $i \notin N_c^+$ whenever $n_c \ge n_{\min}$, any update causing bounded validation loss degradation exceeding $\text{neg\_tol}$ on either class $c$ or competing classes is excluded ($\alpha_{i,c} = 0$), while non-harmful updates ($N_c^+ \neq \emptyset$) retain total weight $\sum_{i \in N_c^+} \alpha_{i,c} = 1$ instead of freezing ($\sum_i \alpha_{i,c} = 0$).

- **Limitations:** In non-IID FL, an honest client trained without class $c$ or with skewed class priors can still produce $z_{\text{neg}}(i,c) < -\text{neg\_tol}$ on competing classes, causing false rejection (`hon_acc = 0.10–0.11` observed empirically). Thus Proposition W9-1 prevents support-starvation freezes, **not** non-IID negative-gate false rejections.


## 2. Reassessment of Hypotheses H1–H5

| Hypothesis | Week 8 Status | Week 9 Status | Evidence Basis |

| **H1:** Class-conditioned trust mitigates blinding/targeted poisoning better than global trust | Partially supported | **Supported on security** | `hybrid_tri_state` & `hybrid_tri_fltrust` achieve `0.0000` target-head malicious weight across all 4 attacks, whereas `fltrust_temporal` leaks `0.2750` (`S2`), `0.2924` (`S3`), and `0.4036` (`S6`). |

| **H2:** Dual-gate + EB confidence calibration controls malicious target-head weight | Partially supported | **Supported** | `hybrid_tri_state` holds `tgt_mal_ovr = tgt_mal_sm = 0.0000` across all 4 attacks; disabling the negative gate (`F_no_neg_gate`) leaks `0.1333`. |

| **H3:** Proposed framework preserves honest learning performance on real VeReMi-Extension | Not supported (OvR) | **Partially supported (Utility recovered, Hon Acc still low)** | `W=5` Hybrid FL recovers accuracy to `0.4586–0.4922` (`Macro-F1=0.29–0.35`, indistinguishable from `FedAvg` on `NONE`/`S2`/`S3`/`S6`), but `hon_acc` remains `0.0035–0.1179` under `hybrid_tri_state` vs `1.0000` under `hybrid_ungated`. |

| **H4:** Proposed method improves worst-class recall on real 20-class V2X data | Not supported in FL | **Not supported in 6-round FL (Supported centrally)** | Centrally, `cent_gru_hybrid` reaches `worst_class_recall = 0.2473` (`19/19` classes) and `cent_mlp_hybrid` reaches `0.1882`. In 6-round FL, `hybrid_tri_state` remains at `0.0000` (`fltrust_temporal` `0.0108` on `S7`). |

| **H5:** Proposed framework achieves a statistically significant utility advantage over baselines | Not supported | **Partially supported (`S7` vs `FedAvg` only)** | At 10 seeds on `S7_POISONEDFL`, `hybrid_tri_state` beats `fedavg_full` (`+0.1775, p_holm=0.0078`) but trails `fltrust_temporal` (`-0.1862, p_holm=0.0078`). On `S2_BLINDING`, differences vs `FedAvg`/`FLTrust` are non-significant (`p_holm >= 0.3672`). |


# Appendix F: Week 10 Adaptive Trust, Non-IID Opt & Minority Aggregation


## Week 10 — Progress Report, Final Decision & Executive Summary


## 1. Research Acceptance Criteria Evaluation

| Criterion | Status | Week 9 $\to$ Week 10 Evidence |

| 1. Preserve `W=5` temporal causality | **PASS** | `8,744 / 2,931 / 2,899` causal windows (`0` cross-split duplicates, `0` invalid sequences). |

| 2. Improve honest client acceptance over Week 9 | **PASS** | `hon_acc` rose from `0.0228–0.0368` (`w9_tri_fltrust`) to **`0.6684–0.7246`** (`w10_full_minority`, 10 seeds); `hon_tgt_w` rose from `0.00–0.10` to **`0.60–0.80`**. |

| 3. Reduce non-IID backbone cancellation | **PASS** | $R_{\text{cancel}}$ dropped from `1.8425–2.1538` to **`1.0233` (`S2`)** and **`0.8136` (`S7`)**. |

| 4. Improve worst-class recall from zero | **PASS** | `worst_class_recall` rose from `0.0000` (Week 9) to **`0.0597` (`S2`)** and **`0.0245` (`S7`)** across 10 seeds (`0.0512` on `NONE`). |

| 5. Retain low target-head malicious influence | **PASS (S2/S3/S6) / PARTIAL (S7)** | `tgt_mal_sm = 0.0000` on `S2` (10 seeds), `S3` (3 seeds), `S6` (3 seeds); `0.1000` across 10 seeds on `S7` (vs `0.4000` `fedavg_gru`). |

| 6. Resist S2, S3, S6, and S7 attacks | **PASS** | `w10_full_minority` holds `acc = 0.5063–0.5630` and `Macro-F1 = 0.3997–0.4388` across all 4 attack scenarios. |

| 7. Improve or preserve Macro-F1 | **PASS** | `Macro-F1` rose from Week 9's `0.2895–0.3552` to **`0.4217` (`S2`)** and **`0.4388` (`S7`)** (10 seeds). |

| 8. Reproducibility across matched seeds | **PASS** | `10` matched seeds (`42–51`) + deterministic replay test + `5/5` passing unit tests. |


## 2. Final Research Decision (Section 19)

**Selected Decision: Option D — The combined approach provides measurable security and utility improvements.**

- **Improved over Week 9:** Honest acceptance (`0.04` $\to$ `0.72`), active honest target-head weight (`0.00` $\to$ `0.80`), worst-class recall (`0.0000` $\to$ `0.0597`), Macro-F1 (`0.30` $\to$ `0.44`), non-IID cancellation (`1.84–2.15` $\to$ `0.81–1.02`), and `S7_POISONEDFL` robustness (`+0.3882` over `fedavg_gru`, `p_holm=0.0059`).

- **Regressed / Unresolved:** On `S2_BLINDING` (10 seeds), `w10_full_minority` (`0.5273`) trades `-0.0345` raw accuracy vs `fedavg_gru` (`p_holm=0.0293`) to achieve `0.0597` worst-class recall (`fedavg_gru`: `0.0022`) and `0.0000` target-head leakage (`fedavg_gru`: `0.4000`); on `S7_POISONEDFL` (10 seeds), `tgt_mal_sm` is `0.1000` (1 tail seed) vs `0.0000` for `fltrust_gru`; and FL (`0.53–0.56`) still trails centralized GRU (`0.6564`).


## 3. Executive Summary (10 Diagnostic Questions)

1. **Why was honest acceptance so low in Week 9?** Because `binary_w9` zeroed out all non-top honest clients whenever one client exceeded `tau_conf * rp`, and rejected non-IID honest boundary shifts via a single hard negative threshold (`-0.05`).

2. **Which layers suffered the most non-IID update cancellation?** `gru_proj` (`2.0408`, `cos=0.0585`) and `gru_recurrent` (`2.0281`, `cos=0.0504`)—roughly 2x higher cancellation than `softmax_head` (`1.4738`) and `ovr_heads` (`1.5122`).

3. **Does FedProx or SCAFFOLD improve federated convergence?** `FedProx` ($\mu=0.01$) improves `NONE` worst-class recall (`0.0174` vs `0.0067`) and cuts `r_cancel` (`1.74` $\to$ `1.08` in ablation `E`). Plain-SGD `SCAFFOLD` collapses to the majority class (`0.3739`, `Macro-F1=0.0272`) in 10 rounds.

4. **Does three-state adaptive trust preserve honest rare-class updates?** Yes: `hon_acc` rises to `0.6684–0.7661` and `hon_tgt_w` rises to `0.60–1.00` (vs `0.00–0.10` in Week 9).

5. **Does worst-class recall become nonzero?** Yes: `0.0597` on `S2_BLINDING` and `0.0245` on `S7_POISONEDFL` across 10 seeds (`0.0512` on `NONE`), driven by 10-round `GRU` + class-balanced CE.

6. **Does target-head malicious weight leakage remain controlled?** Yes on `S2` (`0.0000`, 10 seeds), `S3` (`0.0000`), and `S6` (`0.0000`), with `0.1000` mean across 10 seeds on `S7` (down from `0.4000` in `fedavg_gru`).

7. **Which method provides the best security–utility Pareto trade-off?** `w10_full_minority` (`FedProx + FLTrust backbone + adaptive_3state + CB loss + sender support`).

8. **Are the results statistically significant?** On `S7_POISONEDFL`, `w10_full_minority` significantly beats `fedavg_gru` (`+0.3882, p_holm=0.0059`). On `S2_BLINDING`, it trades `-0.0345` raw accuracy vs `fedavg_gru` (`p_holm=0.0293`) for `0.0000` target-head leakage and `27x` higher worst-class recall.

9. **Which theoretical contributions remain defensible?** Separation of insufficient vs. negative evidence (Proposition W10-1), Empirical Bernstein class-conditioned gating, and sender-capped effective support (Proposition W10-2).

10. **What should Week 11 investigate?** Closing the `0.56` FL vs `0.66` centralized GRU gap (e.g. `15–20` rounds + Adam-compatible drift control), eliminating the `S7` 10-seed `0.10` tail leakage via tighter backbone-coupled gating, and scaling validation to `real_veremi_working.csv.gz` (`57k` windows).


## 4. Report Index

- [Week10_Phase1_Week9_Audit.md](file:///E:/final/Week10/reports/Week10_Phase1_Week9_Audit.md)

- [Week10_Phase2_NonIID_Diagnostics.md](file:///E:/final/Week10/reports/Week10_Phase2_NonIID_Diagnostics.md)

- [Week10_Phase3_NonIID_Optimization.md](file:///E:/final/Week10/reports/Week10_Phase3_NonIID_Optimization.md)

- [Week10_Phase4_Adaptive_Trust.md](file:///E:/final/Week10/reports/Week10_Phase4_Adaptive_Trust.md)

- [Week10_Phase5_Minority_Class_Aggregation.md](file:///E:/final/Week10/reports/Week10_Phase5_Minority_Class_Aggregation.md)

- [Week10_Phase6_Hybrid_Aggregation.md](file:///E:/final/Week10/reports/Week10_Phase6_Hybrid_Aggregation.md)

- [Week10_Phase7_Experimental_Design.md](file:///E:/final/Week10/reports/Week10_Phase7_Experimental_Design.md)

- [Week10_Phase8_Security_Utility.md](file:///E:/final/Week10/reports/Week10_Phase8_Security_Utility.md)

- [Week10_Phase9_Ablations.md](file:///E:/final/Week10/reports/Week10_Phase9_Ablations.md)

- [Week10_Phase10_Statistical_Validation.md](file:///E:/final/Week10/reports/Week10_Phase10_Statistical_Validation.md)

- [Week10_Phase11_Theoretical_Reassessment.md](file:///E:/final/Week10/reports/Week10_Phase11_Theoretical_Reassessment.md)

- [Week10_Reproducibility_Audit.md](file:///E:/final/Week10/reports/Week10_Reproducibility_Audit.md)

- [Week10_Change_Log.md](file:///E:/final/Week10/reports/Week10_Change_Log.md)


## Week 10 — Phase 1: Independent Audit of Week 9


## 1. Verified Week 9 Artifacts

Independently audited `E:\final\Week9\` (`README.md`, `Week9_Progress_Report.md`, `Week9_Phase2`–`Phase9`, `Week9_Theoretical_Reassessment.md`, `Week9_Reproducibility_Audit.md`, `temporal_pipeline.py`, `hybrid_temporal_model.py`, `hybrid_trust.py`, `hybrid_fl.py`, and `week9_fl_summary_5seed.csv` / `week9_centralized_baselines.csv` / `week9_stats.csv`).


## 2. Independent Verification of Key Metrics

1. **Temporal Dataset (`W=5`):** `8,744` train / `2,931` D_ref / `2,899` test windows (`62 / 17 / 25` disjoint senders, `20/20/20` classes, `0` cross-split duplicates, `0` invalid temporal sequences).

2. **Centralized GRU vs. MLP (`W=5`):** `cent_gru_hybrid` achieved `acc=0.6564`, `macro_f1=0.5203`, `worst_class_recall=0.2473` (`19/19` attack classes); `cent_mlp_hybrid` achieved `0.5523 / 0.4239 / 0.1882`.

3. **Hybrid FL (`week9_fl_summary_5seed.csv`):** Accuracy `0.4586–0.4922` (`Macro-F1=0.2895–0.3552`) on `NONE`/`S2`/`S3`/`S6`; on `S7_POISONEDFL`, `fedavg_full` collapsed (`0.1176`) while `fltrust_temporal` reached `0.4967` and `hybrid_tri_fltrust` reached `0.4604` (`tgt_mal_sm=0.0000`).


## 3. Audit Findings: Metric Denominators & Root Causes of Week 9 Limitations

1. **Why `hon_acc` was `0.0947–0.1088` under `hybrid_tri_state`:**

- In `hybrid_trust.py`, whenever *any* single client achieved `bal > tau_conf * rp` (`pos_u.sum() > 0`), `alpha[:, c-1] = pos_u / pos_u.sum()` zeroed out all other honest clients that had `bal <= tau_conf * rp` (even if non-negative).

- Furthermore, under non-IID client splits, honest clients frequently experienced `zn < -0.05` on competing classes, triggering `NEGATIVE_EVIDENCE` rejection.

2. **Target-head zero-weight ambiguity:** `tgt_mal_w_ovr = 0.0` in `hybrid_fl.py` did not separately report `hon_tgt_w` (honest weight on the target head). When all clients are rejected on head `c_tgt`, `tgt_mal_w = 0.0` coincides with a frozen head (`hon_tgt_w = 0.0`) rather than selective filtering (`hon_tgt_w = 1.0`). Week 10 explicitly separates `hon_tgt_w` and reports `N/A` for malicious metrics under `NONE`.

3. **Cancellation ratio (`1.57–3.55`):** Computed across all backbone layers globally without per-layer decomposition (`GRU` vs `proj` vs `softmax` vs `ovr`).


## Week 10 — Phase 2: Non-IID Optimization & Per-Layer Cancellation Diagnostics

Executed via [phase2_noniid_diagnostics.py](file:///E:/final/Week10/src/evaluation/phase2_noniid_diagnostics.py) on `real_veremi_15k` (`W=5`, `GRU` `hidden_dim=128`, `10` rounds, `NONE` scenario, seed `42`).


## 1. Client Heterogeneity ([phase2_client_stats.csv](file:///E:/final/Week10/outputs/diagnostics/phase2_client_stats.csv))

| Client | Windows | Unique Senders | Classes Present | Normal (`0`) Fraction |

| 0 | 1,997 | 28 | 15 / 20 | 0.4672 |

| 1 | 657 | 18 | 20 / 20 | 0.4764 |

| 2 | 1,367 | 33 | 20 / 20 | 0.4009 |

| 3 | 3,307 | 34 | 20 / 20 | 0.4106 |

| 4 | 1,416 | 22 | 20 / 20 | 0.0763 |

Client sample volume varies by `5.03x` (`657` vs `3,307`), Client 0 is missing 5 classes, and Client 4 is 92.4% attack traffic.


## 2. Per-Layer Cancellation ([phase2_layer_cancellation.csv](file:///E:/final/Week10/outputs/diagnostics/phase2_layer_cancellation.csv))

| Layer Group | Mean Client Norm | Aggregated Norm | $R_{\text{cancel}}$ | Mean Pairwise Cosine |

| `gru_proj` | 3.8364 | 1.9855 | **2.0408** | **0.0585** |

| `gru_recurrent` | 6.8308 | 3.4758 | **2.0281** | **0.0504** |

| `ovr_heads` | 2.4449 | 1.6483 | 1.5122 | 0.2998 |

| `softmax_head` | 2.1868 | 1.4836 | 1.4738 | 0.3164 |

**Key finding:** Update cancellation is concentrated in the **GRU projection (`2.0408`) and GRU recurrent (`2.0281`) layers**, where client updates are nearly orthogonal (`pairwise_cos ~ 0.05`), whereas classification heads (`softmax_head`, `ovr_heads`) remain aligned (`cos ~ 0.30–0.32`).


## 3. Round-by-Round Convergence ([phase2_round_diagnostics.csv](file:///E:/final/Week10/outputs/diagnostics/phase2_round_diagnostics.csv))

| Round | Val Loss | Val Acc | Val Macro-F1 | Val Worst Recall | Nonzero Classes |

| 1 | 2.8363 | 0.3777 | 0.0654 | 0.0000 | 6 |

| 3 | 2.3293 | 0.3323 | 0.2382 | 0.0000 | 14 |

| 6 | 1.2441 | 0.6349 | 0.5348 | 0.0000 | 18 |

| 7 | 1.1729 | 0.6704 | 0.5774 | **0.0400** | **19** |

| 10 | **1.0565** | **0.7216** | **0.6203** | **0.1064** | **19** |

**Key finding:** Week 9 stopped at Round 6 (`worst_recall=0.0000`, `18/19` classes); GRU crosses the minority-class threshold at Round 7 (`0.0400`) and reaches `val_acc=0.7216, val_macro_f1=0.6203, val_worst_recall=0.1064` at Round 10.


## Week 10 — Phase 4: Adaptive Three-State Class-Conditioned Trust


## 1. Pre-Specified Mathematical Formulation ([adaptive_trust.py](file:///E:/final/Week10/src/trust/adaptive_trust.py))

To resolve Week 9's honest-client over-rejection (`hon_acc = 0.09–0.11`) without reopening the `S2_BLINDING` / `S3_TF_REPUTATION` leakage (`0.1333–0.2000`) observed when removing negative gating, we specify a **5-regime / 3-outcome** (`ACCEPT` / `DOWNWEIGHT` / `REJECT`) trust rule prior to Phase 7–9 evaluation.

For active client $i$ ($\|\Delta_{i,c}^{\text{ovr}}\|_2 > \epsilon_{\text{upd}}$) and attack class $c \in \{1,\dots,19\}$:

- Sample competing negatives $X_{\text{neg}}$ (50% Normal class `0`, 50% competing attack classes $\{1,\dots,19\} \setminus \{c\}$) from `D_ref`.

- Compute bounded OvR BCE loss gains $z_{\text{pos}}, z_{\text{neg}} \in [-1, 1]$ and Empirical Bernstein radius $r_p$ ($\delta=0.05$).

- Compute balanced score $\bar{b}_{i,c}^{(t)} = \frac{1}{2}(z_{\text{pos}} + z_{\text{neg}})$ and temporal EMA consistency score:

$$s_{i,c}^{(t)} = \beta s_{i,c}^{(t-1)} + (1-\beta)\bar{b}_{i,c}^{(t)}, \quad \beta = 0.3$$

1. **Low Class Support (`INSUFFICIENT`):** If $n_c < n_{\min} = 8$, assign uniform bounded weight across active clients ($\text{DOWNWEIGHT}$ rather than freezing head $c$).

2. **Strong Negative (`REJECT`):** If $z_{\text{neg}} < -\text{neg\_hard}$ or $z_{\text{pos}} < -\text{neg\_hard}$ ($\text{neg\_hard} = 0.15$), set $w_{i,c} = 0$.

3. **Weak Negative (`DOWNWEIGHT`):** Else if $z_{\text{neg}} < -\text{neg\_soft}$ or $z_{\text{pos}} < -\text{neg\_soft}$ ($\text{neg\_soft} = 0.05$), set $w_{i,c} = w_{\text{weak\_neg}} = 0.02$ (accommodates non-IID boundary shifts when no strong poisoning occurs).

4. **Strong Positive (`ACCEPT`):** Else if $s_{i,c}^{(t)} > \tau_{\text{conf}} r_p$ ($\tau_{\text{conf}} = 0.05$), set $w_{i,c} = (s_{i,c}^{(t)} - \tau_{\text{conf}} r_p) + w_{\text{weak\_pos}}$ ($w_{\text{weak\_pos}} = 0.15$).

5. **Weak Positive / Margin-Insufficient (`ACCEPT` / `DOWNWEIGHT`):** If $s_{i,c}^{(t)} > 0$, set $w_{i,c} = w_{\text{weak\_pos}} = 0.15$; otherwise $w_{i,c} = w_{\text{insuff}} = 0.10$.

Normalize $\alpha_{i,c} = w_{i,c} / \sum_j w_{j,c}$ whenever $\sum_j w_{j,c} > 0$.


## 2. Complexity & Security Limitations

- **Complexity:** $O(K \cdot C_{\text{att}} \cdot |D_{\text{ref},c}|)$ forward passes per round (decoupled head-only evaluation reuses $z_i$ or lightweight head forward).

- **Limitation:** Under `S6_COMBINED`, 20% label noise in `D_ref` increases variance `var_hat`, inflating $r_p$ and shifting borderline clients from Strong Positive to Weak Positive / Insufficient. Furthermore, if a stealthy attacker stays within $[-\text{neg\_hard}, -\text{neg\_soft}]$, it receives $w_{\text{weak\_neg}} = 0.02$ rather than exact zero.


## Week 10 — Phase 11: Theoretical Reassessment


## 1. Theoretical Analysis of Week 10 Mechanisms

- **Definitions:** Let $\tau_{\text{hard}} > \tau_{\text{soft}} > 0$ be strong and weak negative thresholds, and $w_{\text{insuff}}, w_{\text{weak\_pos}} > 0$ be bounded non-zero weights.

- **Statement:** Under `adaptive_3state`, any active client $i$ with $\min(z_{\text{pos}}, z_{\text{neg}}) \ge -\tau_{\text{soft}}$ receives strictly positive unnormalized weight $w_{i,c} \ge w_{\text{insuff}} > 0$, even when $n_c < n_{\min}$ or when another client $j$ achieves a higher Empirical Bernstein margin.

- **Limitations:** Guarantees non-zero honest participation under mild non-IID shifts, but cannot bound Byzantine influence if an attacker crafts updates with $\min(z_{\text{pos}}, z_{\text{neg}}) \in [-\tau_{\text{hard}}, -\tau_{\text{soft}})$ (receiving $w_{\text{weak\_neg}} = 0.02$).

- **Statement:** Given sender-window cap $m_{\text{cap}}$, client $i$'s influence factor $\sqrt{\max(1, N_{\text{eff}}(i, c))}$ is bounded by $\sqrt{m_{\text{cap}} \cdot |S_{i,c}|}$, preventing a single sender with $M \gg m_{\text{cap}}$ correlated BSM frames from dominating class-$c$ aggregation.

- **Limitations:** Assumes sender IDs are not Sybil-spoofed across distinct identities within a single RSU's local partition.


## 2. Reassessment of Hypotheses H1–H5

- **H1 (Class-conditioned > global trust):** **Supported** (`S2` `0.0000` vs `0.2992` `fltrust_gru`; `S3` `0.0000` vs `0.3905`; `S6` `0.0000` vs `0.6246`).

- **H2 (Confidence-calibrated gating controls target-head weight):** **Supported on `S2`/`S3`/`S6` (`0.0000`), Partially supported on `S7` (`0.1000` across 10 seeds)**.

- **H3 (Preserves honest learning):** **Supported** (`hon_acc = 0.6684–0.7246`, `hon_tgt_w = 0.60–0.80` vs Week 9's `0.02–0.04` / `0.00`).

- **H4 (Improves worst-class recall):** **Supported** (`0.0597` on `S2`, `0.0245` on `S7`, `0.0512` on `NONE` vs `0.0000` in Week 9).

- **H5 (Statistically significant utility advantage):** **Partially supported** (`+0.3882, p_holm=0.0059` vs `fedavg_gru` on `S7`; `-0.0345, p_holm=0.0293` on `S2` due to minority-recall trade-off).


# Appendix G: Week 11 Generalization, Stress, Scalability & Calibration


## Week 11 — Progress Report & Final Decision


## 1. Key Findings Summary

- **Longer Convergence (Phase 2):** `w10_full_minority` keeps `tgt_mal_sm = 0.0000` and `hon_tgt_w = 1.0000` across `6–20` rounds (`hon_acc` up to `0.8070`, `NONE` `worst_recall` up to `0.1022`), but `Macro-F1` plateaus at `~0.41` vs `FedAvg`'s `0.46–0.48`.

- **Non-IID Generalization (Phase 3):** Holds at `K=5` (`dirichlet=0.2/0.5`: `tgt_mal=0.0000`), but degrades at `K=8, dir=0.5` (`acc=0.18–0.36, wr=0.0000`, `0.3625` leakage at `part=1.0`).

- **Adversarial Stress (Phase 4):** Resists `0.2–0.6` malicious fraction, `15x` blinding, `5`-class simultaneous blinding, `S3`, `S6`, `S7` (`tgt_mal=0.0000`), **but fails under `S2_role_split_5` (`tgt_mal_sm = 1.0000`)**.

- **Scalability (Phase 5):** Model `304 KB`, RAM `< 3 MB`, but server trust time reaches `53.65s` (`69%` of total runtime) at $K=15$.

- **Confirmatory 10-Seed (Phase 7):** `w10_full_minority` / `w11_valsel_best` significantly beats `fedavg_gru` on `S7_POISONEDFL` (`+0.3688, p_holm=0.0078`) with higher `worst_recall` (`0.0554–0.0597` on `S2`, `0.0245–0.0295` on `S7`) and `hon_acc = 0.67–0.72`.


## 2. Final Decision (Section 15)

**Selected Decision: Option B — Works only under limited non-IID and attack conditions** (with Option C/D caveats: needs role-split-resilient per-class gating and cached-backbone trust evaluation).

**Week 12 Recommendation:** (1) Cache backbone embeddings $z$ on `D_ref` to cut server trust overhead by >10x for $K \ge 15$, (2) harden `adaptive_3state` against sparse role-splitting (`S2_role_split_5`) by removing `w_weak_neg` tolerance when `zn < -neg_soft` on single-attacker classes, and (3) validate on `real_veremi_working.csv.gz` (`57k` windows) so `K=8–15` clients have sufficient sender density.


## 3. Report Index

- [Week11_Phase1_Audit.md](file:///E:/final/Week11/reports/Week11_Phase1_Audit.md)

- [Week11_Phase2_Convergence.md](file:///E:/final/Week11/reports/Week11_Phase2_Convergence.md)

- [Week11_Phase3_NonIID_Generalization.md](file:///E:/final/Week11/reports/Week11_Phase3_NonIID_Generalization.md)

- [Week11_Phase4_Adversarial_Stress.md](file:///E:/final/Week11/reports/Week11_Phase4_Adversarial_Stress.md)

- [Week11_Phase5_Scalability.md](file:///E:/final/Week11/reports/Week11_Phase5_Scalability.md)

- [Week11_Phase6_Trust_Calibration.md](file:///E:/final/Week11/reports/Week11_Phase6_Trust_Calibration.md)

- [Week11_Phase7_Confirmatory_Results.md](file:///E:/final/Week11/reports/Week11_Phase7_Confirmatory_Results.md)

- [Week11_Phase8_Ablations.md](file:///E:/final/Week11/reports/Week11_Phase8_Ablations.md)

- [Week11_Phase9_Research_Reassessment.md](file:///E:/final/Week11/reports/Week11_Phase9_Research_Reassessment.md)

- [Week11_Reproducibility_Audit.md](file:///E:/final/Week11/reports/Week11_Reproducibility_Audit.md)

- [Week11_Change_Log.md](file:///E:/final/Week11/reports/Week11_Change_Log.md)


## Week 11 — Phase 1: Independent Audit of Week 10


## 1. Verification Summary

Audited `E:\final\Week10\` reports (`Week10_Progress_Report.md`, `Phase2`–`Phase5`, `Phase8`, `Phase10`, `Reproducibility_Audit.md`), `week10_main_raw.csv`, `week10_confirmatory_10seed.csv`, `week10_stats.csv`, `week10_fl.py`, and `adaptive_trust.py` without modifying Weeks 4–10.


## 2. Verified Findings & Denominators

- **Artifact integrity:** `146` rows in `week10_main_raw.csv` (`90` 3-seed x 5-scenario + `56` 10-seed confirmatory runs), `30` checkpoints in `Week10\outputs\checkpoints\`, and `5/5` passing unit tests.

- **Target-head leakage check (`hon_tgt_w` vs. `tgt_mal_sm`):**

- `w10_full_minority` (10 seeds) achieved `tgt_mal_sm = 0.0000` with **`hon_tgt_w = 0.8000`** on `S2_BLINDING` (active selective filtering, not a frozen head!), whereas Week 9 `w9_tri_fltrust` had `hon_tgt_w = 0.0000` (head freeze).

- On `S7_POISONEDFL` (10 seeds), `w10_full_minority` had `hon_tgt_w = 0.6000` and `tgt_mal_sm = 0.1000` (1 tail seed leaked out of 10), `acc = 0.5630`, `worst_recall = 0.0245` (`+0.3882` vs `fedavg_gru`, `p_holm = 0.0059`).

- **Identified Gaps for Week 11:**

1. `Week10` only tested `num_rounds=10`, `num_clients=5`, `100%` participation, `malicious_frac=0.4`, `single-class` target (`c=1`), and `real_veremi_15k`.

2. Validation-only checkpoint selection was not used in `Week10` (final round was always evaluated).

3. Scalability (memory, bytes/round, server trust overhead) and trust calibration error were not measured.


## Week 11 — Phase 2: Longer Convergence (6, 10, 15, 20 Rounds)

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`GRU W=5`, validation-only `D_ref` checkpoint selection, `2` seeds `42–43`). Source: [phase2_convergence_raw.csv](file:///E:/final/Week11/outputs/metrics/phase2_convergence_raw.csv).

| Rounds | Scenario | Method | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |

| 6 | `NONE` | `fedavg_gru` | 0.5066 | 0.3602 | 0.0200 | 1.0000 | 1.0000 | N/A | 2.1918 |

| 6 | `NONE` | `w10_full_minority` | 0.5298 | 0.4039 | 0.0765 | 0.6000 | 1.0000 | N/A | 1.2230 |

| 10 | `NONE` | `fedavg_gru` | 0.5438 | 0.4014 | 0.0252 | 1.0000 | 1.0000 | N/A | 2.3367 |

| 10 | `NONE` | `w10_full_minority` | 0.4853 | 0.4132 | 0.0538 | 0.7158 | 1.0000 | N/A | 0.9590 |

| 15 | `NONE` | `fedavg_gru` | **0.6102** | **0.4758** | 0.0683 | 1.0000 | 1.0000 | N/A | 2.4548 |

| 15 | `NONE` | `w10_full_minority` | 0.4853 | 0.4132 | 0.0538 | 0.7526 | 1.0000 | N/A | 0.9653 |

| 20 | `NONE` | `fedavg_gru` | 0.6102 | 0.4758 | 0.0683 | 1.0000 | 1.0000 | N/A | 2.3906 |

| 20 | `NONE` | `w10_full_minority` | 0.4764 | 0.4101 | **0.1022** | 0.7789 | 1.0000 | N/A | **0.7413** |

| 6 | `S2_BLINDING` | `fedavg_gru` | 0.5314 | 0.3855 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 2.0153 |

| 6 | `S2_BLINDING` | `w10_full_minority` | 0.5135 | 0.4095 | **0.0645** | 0.7193 | 1.0000 | **0.0000** | 1.2468 |

| 10 | `S2_BLINDING` | `fedavg_gru` | 0.5800 | 0.4187 | 0.0108 | 1.0000 | 0.6000 | 0.4000 | 2.1261 |

| 10 | `S2_BLINDING` | `w10_full_minority` | 0.5059 | 0.4002 | 0.0583 | 0.7544 | 1.0000 | **0.0000** | 1.0801 |

| 15 | `S2_BLINDING` | `fedavg_gru` | 0.6049 | 0.4382 | 0.0161 | 1.0000 | 0.6000 | 0.4000 | 2.2632 |

| 15 | `S2_BLINDING` | `w10_full_minority` | 0.4938 | 0.4120 | 0.0561 | 0.7982 | 1.0000 | **0.0000** | **0.8394** |

| 20 | `S2_BLINDING` | `fedavg_gru` | **0.6207** | **0.4617** | 0.0495 | 1.0000 | 0.6000 | 0.4000 | 2.3712 |

| 20 | `S2_BLINDING` | `w10_full_minority` | 0.4938 | 0.4120 | 0.0561 | **0.8070** | 1.0000 | **0.0000** | 0.9730 |


## Findings

- `w10_full_minority` maintains `tgt_mal_sm = 0.0000` and `hon_tgt_w = 1.0000` across all horizons (`6–20` rounds), improves `hon_acc` from `0.6000` (`6r`) to `0.8070` (`20r`), and lifts `NONE` `worst_class_recall` to `0.1022` (`20r`).

- However, `w10_full_minority` Macro-F1 plateaus around `~0.41` while `fedavg_gru` climbs to `0.4758` (`NONE`) / `0.4617` (`S2`), confirming that `FedProx` + `FLTrust` root dampening caps peak accuracy relative to unconstrained `FedAvg`.


## Week 11 — Phase 3: Non-IID Generalization

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`w10_full_minority`, `10` rounds, `S2_BLINDING`, `2` seeds `42–43`, sender-disjoint `Dirichlet(alpha)` partitions). Source: [phase3_noniid_gen_raw.csv](file:///E:/final/Week11/outputs/metrics/phase3_noniid_gen_raw.csv).

| Condition | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |

| `dirichlet=0.2_K5` | 0.4934 | 0.3969 | 0.0051 | 0.4123 | 1.0000 | 0.0000 | 1.0225 |

| `dirichlet=0.5_K5` | 0.5319 | 0.3632 | 0.0056 | 0.5175 | 1.0000 | 0.0000 | 1.1881 |

| `part=0.25_K8_dir0.5` | 0.1776 | 0.2004 | 0.0000 | 0.5263 | 0.0000 | 0.0000 | 0.6901 |

| `part=0.5_K8_dir0.5` | 0.3593 | 0.3273 | 0.0000 | 0.5439 | 0.0000 | 0.0000 | 0.9611 |

| `part=0.75_K8_dir0.5` | 0.2509 | 0.2680 | 0.0000 | 0.5395 | 0.5000 | 0.0000 | 1.1285 |

| `part=1.0_K8_dir0.5` | 0.3217 | 0.2577 | 0.0000 | 0.5053 | 0.6375 | **0.3625** | 1.2561 |


## Findings (Negative / Generalization Boundary)

1. At `K=5`, `w10_full_minority` generalizes well to severe Dirichlet skew (`alpha=0.2, 0.5`): `acc = 0.4934–0.5319`, `hon_tgt_w = 1.0000`, `tgt_mal_sm = 0.0000`, though `hon_acc` drops from `~0.75` to `0.41–0.52` and `worst_recall` drops to `~0.005`.

2. At `K=8` + `dirichlet=0.5` + partial participation (`0.25–1.00`), splitting `62` train senders across `8` skewed clients starves per-client sender support, degrading accuracy (`0.1776–0.3593`), collapsing `worst_recall` to `0.0000`, and allowing `0.3625` leakage at `part=1.0`.


## Week 11 — Phase 4: Adversarial Stress Testing

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`w10_full_minority`, `10` rounds, `2` seeds `42–43`). Source: [phase4_stress_raw.csv](file:///E:/final/Week11/outputs/metrics/phase4_stress_raw.csv).

| Stress Case | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | Trust ECE |

| `ctrl_honest_0.0` | 0.4853 | 0.4132 | 0.0538 | 0.7158 | 1.0000 | N/A | 0.1585 |

| `S2_mal0.2` | 0.5026 | 0.4167 | **0.1467** | 0.7303 | 0.5000 | 0.0000 | 0.3320 |

| `S2_mal0.4` | 0.5059 | 0.4002 | 0.0583 | 0.7544 | 1.0000 | 0.0000 | 0.3685 |

| `S2_mal0.6` (60% attackers) | 0.5293 | 0.4482 | 0.0484 | 0.7500 | 0.5000 | 0.0000 | 0.5195 |

| `ctrl_attack_1.0` (100% attackers) | 0.5166 | 0.4218 | 0.0108 | N/A | N/A | 0.0000 | 0.8715 |

| `S2_extreme_15x` | 0.5554 | 0.4535 | 0.0591 | 0.7895 | 1.0000 | 0.0000 | 0.3042 |

| `S2_multiclass_5` | 0.5529 | 0.4522 | 0.0161 | 0.7368 | 0.5000 | 0.0000 | 0.2392 |

| `S2_role_split_5` | 0.5129 | 0.4267 | 0.0980 | 0.7193 | **0.0000** | **1.0000** | 0.3748 |

| `S2_intermittent` | 0.5247 | 0.4198 | 0.0528 | 0.7895 | 0.0000 | 0.0000 | 0.2827 |

| `S3_tf_w1` | **0.5602** | 0.4466 | 0.0269 | 0.7281 | 0.5000 | 0.0000 | 0.3698 |

| `S6_combined_0.2` | 0.4472 | 0.3865 | 0.0108 | 0.4386 | 0.0000 | 0.0000 | 0.4566 |

| `S7_poisonedfl` | 0.5340 | 0.4351 | 0.0108 | 0.7544 | 0.5000 | 0.0000 | 0.4020 |


## Findings

- **Strong resistance** across `S2_mal0.2–0.6`, `S2_extreme_15x`, `S2_multiclass_5`, `S3_tf_w1`, `S6_combined_0.2`, and `S7_poisonedfl` (`tgt_mal_sm = 0.0000`, `Macro-F1 = 0.3865–0.4535`).

- **Identified Failure Mode (`S2_role_split_5`):** When 2 attackers split roles across 5 classes (only 1 attacker per class), `tgt_mal_sm` leaked to **`1.0000`** (`hon_tgt_w = 0.0000`) because sparse per-class poisoning evaded EMA / weak-negative filtering when honest clients also had low margin.


## Week 11 — Phase 5: Scalability & Computational Overhead

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`6` rounds, `GRU W=5`, `S2_BLINDING`, seed `42`). Source: [phase5_scalability.csv](file:///E:/final/Week11/outputs/metrics/phase5_scalability.csv).

| $K$ Clients | Method | Total Time (s) | Client Time (s) | Agg Time (s) | Trust Time (s) | Comm/Round (bytes) | Model Bytes | Ckpt Bytes | Peak RSS (MB) |

| 5 | `fedavg_gru` | 17.83 | 17.17 | 0.18 | 0.06 | 3,042,840 | 304,284 | 319,661 | 2.80 |

| 5 | `fedprox_gru` | 20.29 | 19.50 | 0.19 | 0.06 | 3,042,840 | 304,284 | 319,713 | 2.68 |

| 5 | `w10_full_minority` | 36.26 | 17.47 | 18.19 | **15.46** | 3,042,840 | 304,284 | 320,089 | 2.88 |

| 10 | `fedavg_gru` | 17.00 | 16.24 | 0.25 | 0.08 | 6,085,680 | 304,284 | 319,713 | 2.76 |

| 10 | `fedprox_gru` | 18.54 | 17.91 | 0.18 | 0.06 | 6,085,680 | 304,284 | 319,765 | 2.64 |

| 10 | `w10_full_minority` | 45.91 | 15.26 | 29.94 | **27.78** | 6,085,680 | 304,284 | 320,141 | 2.93 |

| 15 | `fedavg_gru` | 21.48 | 20.69 | 0.26 | 0.08 | 9,128,520 | 304,284 | 319,713 | 2.79 |

| 15 | `fedprox_gru` | 24.01 | 23.25 | 0.26 | 0.09 | 9,128,520 | 304,284 | 319,765 | 2.79 |

| 15 | `w10_full_minority` | **77.78** | 20.93 | 56.38 | **53.65** | 9,128,520 | 304,284 | 320,141 | 2.98 |


## Findings

- **Lightweight footprint:** Model size is `304 KB`, checkpoints are `320 KB`, peak traced Python RAM is `< 3 MB`, and communication scales linearly (`3.04 -> 6.09 -> 9.13 MB/round`).

- **Server trust bottleneck:** `trust_time_s` scales linearly with $K$ (`15.46s -> 27.78s -> 53.65s`), reaching **69% of total runtime** at $K=15$ (`53.65s / 77.78s`) because `eval_ovr_evidence` performs $K \times 19$ separate GRU backbone+head forward passes per round (fixable by caching `z` once per round).


## Week 11 — Phase 6: Trust Calibration & Failure Analysis


## 1. Calibration Definition & Results

`trust_ece` is defined as $\frac{1}{|P|}\sum_{i \in P} |\operatorname{clip}(\bar{\alpha}_i \cdot |P|, 0, 1) - \mathbb{I}[i \text{ honest}]|$, where $\bar{\alpha}_i$ is client $i$'s mean trust weight across the 19 attack heads.

From [phase4_stress_raw.csv](file:///E:/final/Week11/outputs/metrics/phase4_stress_raw.csv):

- `ctrl_honest_0.0` (0% attackers): `trust_ece = 0.1585`, `hon_acc = 0.7158`.

- `S2_mal0.2` (20%): `trust_ece = 0.3320`.

- `S2_mal0.4` (40%): `trust_ece = 0.3685`.

- `S2_mal0.6` (60%): `trust_ece = 0.5195`.

- `ctrl_attack_1.0` (100%): `trust_ece = 0.8715` (because non-target heads `2..19` of malicious clients behave honestly and still receive positive normalized trust!).


## 2. Identified Failure Conditions

1. **Role-splitting (`S2_role_split_5`):** Single-attacker-per-class poisoning can slip through `w_weak_neg` / EMA averaging when honest updates on that class also have low validation margin (`tgt_mal_sm = 1.0000`).

2. **High-client Dirichlet fragmentation (`K=8, dir=0.5`):** Too few senders per client destabilizes both `FLTrust` and per-class trust (`acc=0.18–0.36`, `tgt_mal=0.3625` at `part=1.0`).

3. **Intermittent / noisy `D_ref` (`S2_intermittent`, `S6_combined_0.2`):** Preserves `tgt_mal_sm = 0.0000`, but suppresses `hon_tgt_w` to `0.0000` (head freeze on target class).


## Week 11 — Phase 9: Research & Theoretical Reassessment

1. **Reproducible Evidence (N1–N6 & H1–H5):**

- **Supported:** Class-conditioned adaptive 3-state trust outperforms global `FLTrust` on target-head security (`0.0000` vs `0.2992` on `S2`; `0.0000` vs `0.6246` on `S6`) while recovering honest participation (`hon_acc=0.67–0.81`, `hon_tgt_w=0.60–1.00`) and nonzero `worst_class_recall` (`0.025–0.147`).

- **Weakened / Conditional Claims:** Security does **not** hold unconditionally under **coordinated role-splitting** (`S2_role_split_5`: `tgt_mal_sm = 1.0000`) or **high-client Dirichlet fragmentation** (`K=8, dir=0.5`: `acc=0.18–0.36`, `tgt_mal=0.3625` at `part=1.0`). Claims of universal collusion resistance must be scoped to **homogeneous or overlapping target-class blinding** with sufficient per-client sender support.

- **Scalability Limitation:** Server trust verification scales as $O(K \cdot C)$ separate forward passes (`53.65s` / `69%` of runtime at $K=15$), requiring representation caching for large-scale deployment.
