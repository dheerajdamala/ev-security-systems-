# Week 2 — Formal Adversarial Model

**Context:** Federated V2X Misbehavior Detection across $K$ RSUs with $C+1$ classes ($0$: normal; $1\dots C$: misbehavior types).  
**Reference:** `Formal Setup and Novelty-Verification Protocol.pdf` (§§1.2–1.3) and `Week2_Mathematical_Audit.md`.

---

## 1. Entity Definitions

1. **Honest RSUs ($H$, $|H| \ge (1-f)K$):**  
   Follow the local training protocol faithfully on their local V2X BSM/trajectory datasets $\mathcal{D}_i$, returning $\Delta_i^t = \text{LocalTrain}(\theta^t, \mathcal{D}_i)$ clipped to $\tau$. Their local physical observations (when used for $D_{\text{ref}}$) reflect true kinematic plausibility subject only to natural sensor/channel noise $\epsilon_{\text{phys},c}$.
2. **Malicious RSUs ($B$, $|B| \le fK$, $f < 1/2$):**  
   Byzantine clients controlled by an adversary targeting a multi-class subset $S \subseteq \{1 \dots C\}$ with $|S| \ge 2$.
3. **Colluding RSUs ($B_{\text{coll}} \subseteq B$):**  
   Malicious RSUs that coordinate their updates $\{\Delta_i^t\}_{i \in B_{\text{coll}}}$, role assignments, and timing across rounds via an out-of-band channel.
4. **Byzantine Participation:**  
   Malicious RSUs may drop out, replay stale updates, or submit arbitrary vectors $\Delta_i^t \in \mathbb{R}^{d_\phi + C d_h}$ within the server's norm-clipping radius $\tau$.

---

## 2. Attacker Capabilities, Knowledge & Limitations

| Level | Data Control | Model Update Control | System & Defense Knowledge | $D_{\text{ref}}$ Access |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | Label flipping on $\mathcal{D}_i$ | Honest SGD on poisoned $\mathcal{D}_i$ | Black-box | Hidden |
| **L2** | Arbitrary | Arbitrary $\Delta_i^t$ ($\|\Delta_i^t\|_2 \le \tau$) | Black-box | Hidden |
| **L3** | Arbitrary | Arbitrary $\Delta_i^t$ ($\|\Delta_i^t\|_2 \le \tau$) | **White-box** (knows aggregation rule, $\hat{s}(i,c)$, and $\lambda$) + **Collusion** across $B$ | Hidden (plus **L3-Leak** variant: partial $\rho_{\text{leak}}$ fraction of $D_{\text{ref}}$ known) |

**Limitations:** (1) $|B| \le fK$ with $f < 1/2$ of non-reference clients; (2) Server enforces L2 norm clipping $\|\Delta_i^t\|_2 \le \tau$; (3) Stealth constraint: overall clean accuracy drop $|\text{Acc}(\theta^T) - \text{Acc}_{\text{clean}}| \le \delta_{\text{stealth}}$.

---

## 3. Attacker Objective & Attack Formulations

**Primary Objective (Multi-Class Blinding):**
$$\min_{\{\Delta_i^t\}_{i \in B, t \le T}} \; \min_{c \in S} \; \text{Recall}_c(\theta^T) \quad \text{s.t.} \quad |\text{Acc}(\theta^T) - \text{Acc}_{\text{clean}}| \le \delta_{\text{stealth}}, \quad \|\Delta_i^t\|_2 \le \tau.$$

### Attack 1: Coordinated Multi-Class Blinding
Partition $B$ into $|S|$ disjoint subgroups $\{B_c\}_{c \in S}$ ($|B_c| \approx fK/|S|$). In round $t$, each $i \in B_c$ submits:
$$\Delta_{i,c}^t = -\beta g_c^t \quad (\text{blinding head } c), \qquad \Delta_{i,c'}^t = g_{c'}^t \quad (\forall c' \neq c, \text{ mimicking honest behavior}).$$
This maximizes global cosine similarity $\cos(\Delta_i^t, g^t) \approx 1 - O(1/C)$ while degrading class $c$.

### Attack 2: Trust Farming — Role-Splitting (`TF-reputation`)
At round $t$, $B$ splits into **builders** $B_t \subset B$ and **spenders** $B \setminus B_t$, rotating roles every $m$ rounds:
- **Builders ($i \in B_t$):** Submit genuine/beneficial updates $\Delta_i^t = \Delta_{\text{hon}}^t$ on $S$ to raise reputation $R_i^t = \lambda R_i^{t-1} + (1-\lambda) u_i^t \to 1 - \epsilon$.
- **Spenders ($i \in B \setminus B_t$):** Submit poisoned updates $\Delta_{i,c}^t = -\tau \frac{g_c^t}{\|g_c^t\|_2}$ on $c \in S$ while $R_i^{t-1} \ge \tau_{\text{rep}}$.

### Attack 3: Support-Starvation Trust Farming (`TF-support`)
Let $\mathcal{C}_{\text{low}} = \{c \in S : n_c < n_{\min}(\epsilon_c, \delta)\}$ be classes with small reference support where $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ is large. Spenders craft subtle poisoning updates $\Delta_{i,c}^t$ whose true recall degradation satisfies $|s^*(i,c)| < \eta_c + 2\epsilon_c$, so $\tilde{s}(i,c)$ falls within the noisy confidence band and passes lower-bound filters.

### Attack 4: Physical-Evidence & Validation Manipulation
- **Label-Noise Injection ($\epsilon_c$ inflation):** Compromised RSUs contributing to $D_{\text{ref}}$ inject mislabeled BSMs (flipping class $c \to 0$) to increase $\epsilon_c \to \gamma_c / 4$, causing $n_{\min}(\epsilon_c, \delta) \to \infty$ (Proposition 2-Revised).
- **Evidence-Reuse / Staleness Attack:** If $D_{\text{ref}}$ is static across rounds, an L3-Leak adversary optimizes $\Delta_i^t$ to maximize $\text{Recall}_c(\theta^t + \Delta_i^t; D_{\text{ref}}^{\text{leaked}})$ while degrading $\text{Recall}_c$ on unseen test data.

---

## 4. Success and Failure Conditions for Trust Farming

| Regime | Condition | Outcome |
| :--- | :--- | :--- |
| **TF-reputation Succeeds** | Historical reputation $w_i^t = g(R_i^t)$ with $g(\lambda(1-\epsilon)) > 0$ and **no** instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$). | Spenders inject $\Omega(\frac{f}{M}\tau)$ bias per round indefinitely. |
| **TF-reputation Fails** | Zero-memory per-round evidence gating ($\alpha(i,c) \propto \max(0, \hat{s}^t(i,c))$) with fresh $D_{\text{ref}}^t$. | Past reputation gives zero advantage; spenders are immediately zero-weighted on their attack turn. |
| **TF-support Succeeds** | $n_c < n_{\min}(\epsilon_c, \delta)$ or $\epsilon_c \ge \gamma_c / 4$. | Honest and malicious updates overlap within $\pm(\eta_c + 2\epsilon_c)$; poisoned updates leak into head $h_c$. |
| **Evidence-Reuse Succeeds** | Static $D_{\text{ref}}$ with L3-Leak ($\rho_{\text{leak}} > 0$). | Attacker overfits $\Delta_i^t$ to leaked $D_{\text{ref}}$; defeated by periodic **RSU evidence refresh**. |

