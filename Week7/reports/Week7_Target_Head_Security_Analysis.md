# Week 7 — Phase 4: Target-Head Security Analysis

## 1. Why `candidate_a_ovr` Leaked Target-Head Weight (`0.6097` on `S2`, `0.3221` on `S3`)
1. **Arithmetic Averaging Vulnerability:** `0.5 * (z_pos + z_neg)` allowed a large positive loss drop on $D_c$ (from an inverted "always-class-$c$" update) to outweigh a moderate false-positive loss increase on $D_0$.
2. **Missing Confidence Margin:** Without subtracting $\tau_{\text{conf}} \eta_{\text{emp},c}$, borderline noisy or inverted updates with $\bar{z} \in (0, \eta_{\text{emp}})$ passed with positive weight.

## 2. Dual-Gate Mitigation
The `confidence_calibrated` dual gate (`z_pos > tau_conf * rad_p` AND `z_neg >= -tau_conf * rad_n`) blocks any update that achieves $D_c$ gain at the expense of $D_0$ false positives (verified by `test_week7_confidence_calibrated_dual_gate`). Full multi-seed security verification on real VeReMi-Extension data is **BLOCKED** pending real dataset availability (see `Week7_Real_Dataset_Audit.md`).

