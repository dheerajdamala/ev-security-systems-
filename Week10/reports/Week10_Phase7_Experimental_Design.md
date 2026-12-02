# Week 10 — Phase 7: Experimental Design

## 1. Compared Methods & Staged Structure
Executed via [run_phase3_to_5_screening.py](file:///E:/final/Week10/src/experiments/run_phase3_to_5_screening.py) (`66` runs) and [run_week10_main_and_ablations.py](file:///E:/final/Week10/src/experiments/run_week10_main_and_ablations.py) (`173` runs) on identical causal `W=5` sender-disjoint `real_veremi_15k` splits (`8,744 / 2,931 / 2,899` windows, `10` FL rounds, `GRU` `hidden_dim=128`):
- **Exploratory Screening (3 seeds `42–44` x 5 scenarios x 6 methods = `90` runs):** `fedavg_gru`, `fltrust_gru`, `w9_tri_fltrust`, `w10_adaptive_trust`, `w10_adaptive_fedprox`, `w10_full_minority` across `NONE`, `S2_BLINDING`, `S3_TF_REPUTATION`, `S6_COMBINED` (`ref_mal_frac=0.2`), and `S7_POISONEDFL`.
- **Confirmatory Evaluation (10 matched seeds `42–51` on `S2_BLINDING` & `S7_POISONEDFL`):** `fedavg_gru`, `fltrust_gru`, `w9_tri_fltrust`, and `w10_full_minority` (`56` additional runs).
- **Controlled Ablations (3 seeds `42–44` under `S2_BLINDING` = `27` runs):** Isolating adaptive trust, binary vs. 3-state trust, negative/positive gates, `FedProx`, class-balanced CE, sender-level support, `W=1` vs. `W=5`, and `FedAvg` vs. `FLTrust` backbone.
