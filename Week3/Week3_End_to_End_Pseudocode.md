# Week 3 — End-to-End Algorithm & Execution Flowchart

**Scope:** Complete round-by-round pseudocode distinguishing **Local RSU Operations** from **Central Server Operations**, covering all 11 required stages.

---

## 1. End-to-End Execution Flowchart

```mermaid
flowchart TD
    Init["1. RSU & Server Initialization (theta^0, D_ref^0, theta_best)"] --> RoundStart["Start Round t = 1..T"]
    RoundStart --> LocalTrain["2. [RSU] Local Model Training on D_i"]
    LocalTrain --> LocalVal["3. [RSU] Local Validation & Physical Logging"]
    LocalVal --> PhysVerify["4. [Server] Physical Evidence Verification & Quorum (q>=2)"]
    PhysVerify --> Refresh{"t mod W_ref == 0?"}
    Refresh -- Yes --> DoRefresh["10. [Server] Sliding-Window D_ref Refresh"]
    Refresh -- No --> EvQual
    DoRefresh --> EvQual["6. [Server] Evidence-Quality Estimation (n_min, eps_c)"]
    EvQual --> ClassTrust["5. [Server] Class-Conditioned Trust Computation (s_hat, alpha)"]
    ClassTrust --> ClipAgg["7. [Server] Norm Clipping & Per-Head/Backbone Aggregation"]
    ClipAgg --> CandUpdate["8. [Server] Candidate Global Model theta_cand"]
    CandUpdate --> CkptVal["9. [Server] Anchored Checkpoint Validation (theta_best)"]
    CkptVal -- "Degradation > zeta" --> Rollback["11. [Server] Rollback to theta_best + Trigger Refresh + Log Attack"]
    CkptVal -- "Pass" --> Accept["Accept theta^{t+1}, Update theta_best"]
    Rollback --> RoundEnd["End Round t"]
    Accept --> RoundEnd
    RoundEnd --> RoundStart
```

---

## 2. Complete Pseudocode (Stages 1–11)

```text
ALGORITHM: Class-Conditioned RSU Trust Aggregation
INPUT:  K RSUs, C misbehavior classes, T rounds, norm clip tau, confidence delta,
        target margin gamma_c, rollback tolerance zeta, quorum q, refresh (W_ref, rho_ref)
OUTPUT: Final global model theta^T, security & trust logs

// === 1. RSU & SERVER INITIALIZATION ===
Server initializes theta^0 = (phi^0, {h_c^0}_{c=1}^C), theta_best <- theta^0
Server initializes D_ref^0 = {D_c^0}_{c=1}^C from initial quorum-verified RSU logs
For each RSU i = 1..K in parallel:
    Initialize local dataset D_i (BSM windows) and physical buffer B_phys_i <- empty

// === ROUND-BY-ROUND EXECUTION ===
For t = 1 to T do:
    Server broadcasts theta^t = (phi^t, {h_c^t}_{c=1}^C) to all RSUs

    // --- LOCAL RSU OPERATIONS (Stages 2 & 3) ---
    For each RSU i = 1..K in parallel:
        // 2. Local Model Training
        theta_i <- LocalSGD(theta^t, D_i, epochs=E, lr=eta)
        Delta_i^t <- theta_i - theta^t   // decomposed as (Delta_i^phi, {Delta_{i,c}})

        // 3. Local Validation & Physical Observation Logging
        local_metrics_i <- EvaluateLocal(theta_i, D_i_val)
        obs_i <- ExtractBSMWindowsAndKinematics(B_phys_i)  // (pos, vel, acc, rule_flag)
        Send (Delta_i^t, obs_i) to Server

    // --- CENTRAL SERVER OPERATIONS (Stages 4–11) ---

    // 4. Physical Evidence Verification (Module A)
    verified_obs <- {}
    For each candidate vehicle event e in Union_{i=1}^K obs_i:
        If CheckPlausibility(e) AND CheckTemporalConsistency(e):
            If CountAgreeingRSUs(e, tau_cross) >= q:
                verified_obs.append((x_e, pseudo_label_e))

    // 10. Evidence Refresh (Periodic or Triggered)
    If (t mod W_ref == 0) or rollback_triggered:
        For c = 1..C:
            k_rep <- floor(rho_ref * |D_c^{t-1}|)
            D_c^t <- ReplaceOldestStratified(D_c^{t-1}, verified_obs[c], k_rep)
    Else:
        D_ref^t <- D_ref^{t-1}

    // 6. Evidence-Quality Estimation (Module B/C)
    For c = 1..C:
        n_c^t <- |D_c^t|
        eps_c <- p_phys_c + f_ref_c
        If eps_c < gamma_c / 4:
            n_min_c <- ceil(32 * ln(2 * K / delta) / (gamma_c - 4 * eps_c)^2)
            status_c <- (n_c^t >= n_min_c) ? VALID : INSUFFICIENT
        Else:
            n_min_c <- +inf; status_c <- INSUFFICIENT

    // 5. Class-Conditioned Trust Computation (Module B/C)
    For c = 1..C:
        R_curr_c <- Recall_c(theta^t, D_c^t)
        eta_c <- sqrt(2 * ln(2 * K / delta) / max(1, n_c^t))
        retention_mode_c <- (R_curr_c >= 1 - gamma_c)

        For i = 1..K:
            R_cand <- Recall_c(theta^t + Delta_i^t, D_c^t)
            If retention_mode_c:
                s_ic <- R_cand - (R_curr_c - tau_ret)
            Else:
                s_ic <- R_cand - R_curr_c
            s_hat[i, c] <- s_ic - eta_c

        If status_c == VALID and Sum_i max(0, s_hat[i, c]) > 0:
            For i = 1..K:
                alpha[i, c] <- max(0, s_hat[i, c]) / Sum_j max(0, s_hat[j, c])
        Else:
            alpha[:, c] <- 0  // Freeze head c (or median fallback)

    // 7. Norm Clipping & Trust Aggregation (Module D/E)
    For i = 1..K:
        Delta_i^phi <- ClipL2(Delta_i^phi, tau)
    Delta_agg^phi <- (1 / K) * Sum_{i=1}^K Delta_i^phi   // or coordinate-wise median
    For c = 1..C:
        Delta_agg_c <- Sum_{i=1}^K alpha[i, c] * Delta_{i,c}^t

    // 8. Global Model Update (Candidate)
    theta_cand <- (phi^t + Delta_agg^phi, {h_c^t + Delta_agg_c}_{c=1}^C)

    // 9. Anchored Checkpoint Validation (Module E)
    R_min_cand <- min_{c : status_c == VALID} Recall_c(theta_cand, D_c^t)
    R_min_best <- min_{c : status_c == VALID} Recall_c(theta_best, D_c^t)

    // 11. Attack Detection & Recovery
    DetectRoleSwitching(s_hat, alpha_history, t)  // Log TF-reputation / TF-support alerts
    If R_min_cand < R_min_best - zeta:
        theta^{t+1} <- theta_best                 // Anchored rollback
        rollback_triggered <- True
        LogEvent(t, "ROLLBACK_TRIGGERED", R_min_cand, R_min_best)
    Else:
        theta^{t+1} <- theta_cand
        rollback_triggered <- False
        If R_min_cand > R_min_best:
            theta_best <- theta^{t+1}
```

