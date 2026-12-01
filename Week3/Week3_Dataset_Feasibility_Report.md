# Week 3 — Dataset and Data Pipeline Validation

**Primary Dataset:** VeReMi & VeReMi-Extension (`paper3.pdf`, `Demir et al.`)  
**Secondary Datasets (Theory Validation Only):** CICIDS-2017 & NSL-KDD (`paper1.pdf`)

---

## 1. VeReMi-Extension Suitability Audit

| Property | Assessment | Details & Implications |
| :--- | :--- | :--- |
| **Attack-Class Availability** | **Strong (19 Attack Classes + Normal)** | VeReMi-Extension provides 19 distinct V2X misbehavior types (types 1–19: position/speed falsification, offsets, eventual stop, disruptive, data replay, delayed messages, DoS, and 4 Sybil variants) plus class 0 (normal). Directly supports $|S| \ge 2$ multi-class blinding. |
| **Label Quality** | **Clean Ground Truth** | Simulated in SUMO/Veins (LuST scenario), so ground-truth `attackType` labels are exact. *However*, RSU physical-rule pseudo-labels ($\tilde{y}$) have non-zero error ($\text{FPR}_{\text{phys}}, \text{FNR}_{\text{phys}}$), which we model explicitly. |
| **Class Imbalance** | **High (Realistic Long-Tail)** | Normal BSMs dominate; specific attacks (e.g., Eventual Stop, Sybil variants) have smaller support. Directly motivates worst-class recall and `TF-support` testing, while flagging UD-2 ($n_{\min}$ tightness for rare classes). |
| **Temporal Structure** | **Present** | BSMs carry `sendTime` and `rcvTime` timestamps per vehicle trajectory, enabling 2-BSM kinematic consistency checks ($e_{\text{pv}}, e_{\text{va}}$) and sliding-window sequences. |
| **Vehicle Identity Info** | **Present** | Includes `sender` (true vehicle ID) and `senderPseudo` (pseudonym). **Leakage risk:** Splitting randomly by BSM row leaks the same vehicle trajectory across train, $D_{\text{ref}}$, and test! |
| **RSU Observation Availability** | **NOT Natively Present** | VeReMi logs are **vehicle-to-vehicle (V2V) receiver logs**, not fixed RSU logs. **RSU positions, communication radii, and cross-RSU ToA/RSSI localization must be simulated** over the LuST road coordinates. |
| **Missing Physical Features** | **Partial** | Raw logs contain `pos`, `spd`, `acl`, `hed` + noise vectors, but lack RF-layer RSSI/ToA/AoA measurements needed for physical-layer cross-RSU localization. |

---

## 2. Strict Provenance Separation (Real vs. Derived vs. Simulated vs. Synthetic)

1. **Real Dataset Observations (VeReMi-Extension):**
   - Raw BSM fields: `sendTime`, `rcvTime`, `sender`, `senderPseudo`, `pos` $(x,y)$, `spd` $(v_x, v_y)$, `acl` $(a_x, a_y)$, `hed` $(h_x, h_y)$, and ground-truth `attackType` $\in \{0..19\}$.
2. **Derived Features (Deterministic Kinematics):**
   - Two-BSM residuals computed from consecutive messages of the same `senderPseudo`: $e_{\text{pv}}$, $e_{\text{va}}$, inter-beacon interval $\Delta t$, and sudden-appearance indicator (following `paper 10.pdf`).
3. **Simulated RSU Observations (Explicitly Labeled):**
   - Place $K$ fixed RSUs $\{\mathbf{p}_r\}_{r=1}^K$ across the LuST road map with radius $R_{\text{comm}}$ (creating overlapping coverage zones for $q \ge 2$ quorum).
   - Assign each BSM to all RSUs $r$ with $\|\mathbf{p}_v^{\text{true}}(t) - \mathbf{p}_r\|_2 \le R_{\text{comm}}$.
   - Simulate RSU physical-layer position estimate $\hat{\mathbf{p}}_v^{(r)}(t) = \mathbf{p}_v^{\text{true}}(t) + \mathcal{N}(0, \sigma_{\text{phys}}^2 I)$ to enable cross-RSU agreement checks.
4. **Synthetic Attack Labels & Poisoning (FL-Layer):**
   - RSU-level Byzantine poisoning (`TF-reputation`, `TF-support`, multi-class blinding) and $D_{\text{ref}}$ label-noise injection ($\epsilon_c$) are synthetically applied at the FL client/RSU level—never confused with VeReMi's native vehicle-level BSM labels.

---

## 3. Leakage Prevention Protocol (Train / $D_{\text{ref}}$ / Test)

1. **Disjoint Scenario / Time-Window + Vehicle-ID Split:**
   - Partition VeReMi-Extension **by disjoint simulation runs / non-overlapping time windows AND disjoint `sender` vehicle IDs**:
     - **60% RSU Training Pool** (partitioned across $K$ RSUs via geographic road segments + Dirichlet $\alpha_{\text{Dir}}$).
     - **20% $D_{\text{ref}}$ Candidate Pool** (observed only by RSUs for constructing/refreshing $D_{\text{ref}}^t$; never used in local RSU SGD).
     - **20% Held-Out Test Set** (strictly isolated; **never** used for trust calibration, $n_{\min}$ tuning, or rollback checks).

---

## 4. Secondary Datasets (CICIDS-2017 & NSL-KDD)

- Following `paper1.pdf` (Ma et al., 2025), **CICIDS-2017** (multi-class network intrusion) and **NSL-KDD** are used **strictly** as secondary non-V2X benchmarks to validate domain-agnostic theoretical claims (**H1, H2, H4**).
- They lack vehicular kinematics (`pos`, `spd`, `acl`) and RSU topology, so **Module A (physical evidence)** is disabled on these datasets (replaced by controlled synthetic noise $\epsilon_c$ on a server reference split) and they are **never** presented as V2X validation.

