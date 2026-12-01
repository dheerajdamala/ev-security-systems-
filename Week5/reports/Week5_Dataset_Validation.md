# Week 5 — Experimental Dataset Validation

**Date:** 30 November 2026  
**Snapshot Config:** `E:\final\Week5\configs\week5_main.yaml` (`seed=42`, `num_vehicles=600`, `samples_per_vehicle=25`)  
**Provenance:** `SYNTHETIC_VEREMI_SCHEMA` + `SIMULATED_RSU` (real VeReMi-Extension CSVs are not yet mounted on `E:\`).

---

## 1. Fixed Snapshot Counts & Leakage Verification

- **Total BSM Rows:** `15,000` (`0` missing/NaN values)
- **Leakage Check (`assert_no_leakage`):** **PASSED** (0 overlapping `sender` IDs across Train, $D_{\text{ref}}$, and Test; normalization computed strictly on `train_df`).

| Partition | Total Rows | Class 0 (Normal) | Class 1 | Class 2 | Class 3 | Class 4 | Class 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (60% senders)** | `9,000` | `4,800` | `850` | `850` | `750` | `850` | `900` |
| **$D_{\text{ref}}$ Pool (20% senders)** | `3,000` | `1,400` | `325` | `325` | `350` | `350` | `250` |
| **Test (20% senders)** | `3,000` | `1,300` | `325` | `325` | `400` | `300` | `350` |

## 2. Physical Evidence Telemetry (Module A)
- **Measured Physical FPR (`phys_fpr`):** `0.0000` (0% of normal BSMs falsely flagged by kinematic/temporal rules).
- **Measured Physical FNR (`phys_fnr`):** `0.2319` (23.19% of attack BSMs evade kinematic thresholds, reflecting subtle velocity/offset attacks).
- **Provenance Separation:** All simulated RSU coordinates, coverage counts (`sim_rsu_in_range_count`), and RF localization noise (`sim_phys_x`, `sim_phys_y`) are explicitly tagged and never presented as real measured RSU hardware logs.

