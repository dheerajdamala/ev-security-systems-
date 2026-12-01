# Week 7 — Real VeReMi-Extension Dataset Acquisition Report

**Date:** 1 December 2026  
**Final Decision:** **DATASET BLOCKED — Manual acquisition required.**

---

## 1. Dataset Identity & Authoritative Source (Steps 1–2)

- **Dataset Name:** **VeReMi-Extension** (Extended Vehicular Reference Misbehavior Dataset; distinct from the 2018 original VeReMi which only covers 5 position-falsification attacks)
- **Authors & Publication:** Joseph Kamel, Michael Wolf, Rens W. van der Heijden, Arnaud Kaiser, Pascal Urien, and Frank Kargl (2020), *"VeReMi Extension: A Dataset for Comparable Evaluation of Misbehavior Detection in VANETs"*, IEEE International Conference on Communications (ICC 2020).
- **Official Portal & Generator:** `https://veremi-dataset.github.io/` | `https://github.com/josephkamel/VeReMi-Dataset` | F2MD Generator: `https://github.com/josephkamel/f2md`
- **Official Data Hosting:** **Zenodo** (linked from `veremi-dataset.github.io`), ~**19.9 GB** total compressed across multiple scenario/attack archives (~160 MB to ~690 MB per archive), expanding to **> 63 GB** uncompressed (`paper3.pdf`, L853).
- **File Format:** Raw per-vehicle JSON trace logs (`traceJSON-<id>.json` and `traceGroundTruthJSON-<id>.json`), requiring JSON-to-tabular parsing before feeding `veremi_pipeline.py` (`veremi_csv`).
- **Expected Attack Classes (20 total):** Class `0` (Normal) + Attack Types `1–19` (Constant Position, Constant Position Offset, Random Position, Random Position Offset, Constant Speed, Constant Speed Offset, Random Speed, Random Speed Offset, Eventual Stop, Disruptive, Data Replay, Delayed Messages, DoS, DoS Random, DoS Disruptive, Grid Sybil, Data Replay Sybil, DoS Random Sybil, DoS Disruptive Sybil).

---

## 2. Acquisition & Disk-Space Blockers (Step 3)

1. **Multi-Gigabyte External Archive:** The dataset is ~**19.9 GB** compressed on Zenodo (**> 63 GB** extracted) and is not present locally.
2. **Insufficient Local Disk Space on `E:\`:** `Get-PSDrive E` reports **`29.06 GB` free** (`0.05 GB` used), which cannot hold the full extracted dataset (`> 63 GB`).
3. **Manual Acquisition Instructions:**
   - Visit the official dataset portal `https://veremi-dataset.github.io/` and follow the Zenodo links for **VeReMi-Extension**.
   - Download either the full archive onto a drive with $\ge 90\text{ GB}$ free space, **or** download a representative subset of scenario archives (e.g., 1–2 density/attack-mix archives, ~160–690 MB each, covering all 19 attack types) into `E:\final\Week7\data\`.
   - Preserve original `.zip`/`.tar.gz` archives, record their SHA-256 checksums (`Get-FileHash -Algorithm SHA256`), and convert the JSON trace logs to CSV for `veremi_pipeline.py` (`data.source: "veremi_csv"`).

---

## 3. Provenance & Compatibility (Steps 4–7)

- **Schema Validation:** **BLOCKED** (cannot inspect real row counts, missing values, or duplicates until archives are acquired).
- **Expected Provenance Separation (Once Acquired):**
  1. *Original recorded BSM observations:* `sendTime`, `rcvTime`, `sender`, `senderPseudo`, `pos`, `spd`, `acl`, `hed`, `attackType` (from VeReMi-Extension JSON/CSV).
  2. *Derived kinematic features:* `e_pv`, `e_va`, `dt`, `sudden_app`.
  3. *Simulated RSU observations:* Fixed RSU coordinates, `sim_rsu_in_range_count`, and RF localization noise (`sim_phys_x`, `sim_phys_y`) — **must be simulated** because VeReMi-Extension contains V2V receiver logs rather than fixed RSU hardware logs.
  4. *Synthetic poisoning annotations:* FL-layer Byzantine attacks (`S1–S7`) and $D_{\text{ref}}$ label-noise injection.
- **Blocked Phases:** Week 7 Phases 2 and 6–10 remain **BLOCKED** until real VeReMi-Extension files are acquired and validated.

