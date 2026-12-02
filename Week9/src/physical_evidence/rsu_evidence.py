"""Module A: RSU Physical Evidence Collection, Quorum, and Sliding-Window Refresh."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.veremi_pipeline import FEATURE_COLS


class RSUPhysicalEvidenceManager:
    """Constructs, verifies, and refreshes D_ref = {D_c}_{c=1}^C from RSU observations."""

    def __init__(self, cfg: Dict, num_classes: int, feature_mean: np.ndarray, feature_std: np.ndarray):
        self.cfg = cfg["physical_evidence"]
        self.num_classes = num_classes
        self.mean = feature_mean
        self.std = feature_std
        self.rng = np.random.default_rng(cfg["experiment"]["seed"] + 100)
        self.d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def check_kinematic_plausibility(self, row: pd.Series) -> bool:
        """Single-BSM plausibility check: speed & acceleration physical bounds."""
        spd = np.hypot(row["spd_x"], row["spd_y"])
        acl = np.hypot(row["acl_x"], row["acl_y"])
        return bool((spd <= self.cfg["v_max"]) and (acl <= self.cfg["a_max"]))

    def check_temporal_consistency(self, row: pd.Series) -> bool:
        """Two-BSM kinematic consistency check (e_pv, e_va, dt_min)."""
        if row["dt"] < self.cfg["dt_min"]:
            return False
        pv_ok = row["e_pv"] <= (self.cfg["tau_pv"] + self.cfg["sigma_gps"])
        va_ok = row["e_va"] <= self.cfg["tau_va"]
        return bool(pv_ok and va_ok)

    def check_cross_rsu_quorum(self, row: pd.Series, ref_malicious_fraction: float = 0.0) -> bool:
        """Verify >= q independent RSUs agree within tau_cross."""
        q = self.cfg["quorum_q"]
        in_range = int(row.get("sim_rsu_in_range_count", 1))
        if in_range < q:
            return False
        if q == 1 and ref_malicious_fraction > 0.0:
            # Uncorroborated single-RSU observations are vulnerable to f_ref corruption
            return bool(self.rng.random() >= ref_malicious_fraction)
        return True

    def estimate_evidence_noise(self, class_c: int, injected_eps: float = 0.0) -> float:
        """Upper bound eps_c <= p_phys_c + f_ref_c (+ any S5/S6 injected noise)."""
        return float(self.cfg["p_phys"] + self.cfg["f_ref"] + injected_eps)

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def build_initial_d_ref(
        self,
        dref_df: pd.DataFrame,
        label_noise_eps: float = 0.0,
        ref_malicious_fraction: float = 0.0,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Construct initial D_ref = {D_c}_{c=1}^C from quorum-verified RSU pool.

        Implements the (1 - eps_c) P_c + eps_c Q_c mixture model when label_noise_eps > 0
        by injecting non-c samples into D_c with probability eps_c.
        """
        self.d_ref = {}
        quorum_ok = dref_df.apply(
            lambda r: self.check_cross_rsu_quorum(r, ref_malicious_fraction), axis=1
        )
        # Compute physical kinematic check flags on D_ref pool for FPR/FNR telemetry
        phys_flagged = dref_df.apply(
            lambda r: not (self.check_kinematic_plausibility(r) and self.check_temporal_consistency(r)), axis=1
        )
        is_normal = (dref_df["attackType"] == 0)
        is_attack = (dref_df["attackType"] > 0)
        self.last_phys_fpr = float((phys_flagged & is_normal).sum() / max(1, is_normal.sum()))
        self.last_phys_fnr = float(((~phys_flagged) & is_attack).sum() / max(1, is_attack.sum()))

        df_verified = dref_df[quorum_ok] if quorum_ok.sum() > 0 else dref_df

        for c in range(0, self.num_classes + 1):
            sub_c = df_verified[df_verified["attackType"] == c]
            sub_other = df_verified[df_verified["attackType"] != c]
            x_c = self._normalize(sub_c[FEATURE_COLS].to_numpy(dtype=np.float32))

            if c > 0 and label_noise_eps > 0.0 and len(x_c) > 0 and len(sub_other) > 0:
                corrupt_mask = self.rng.random(len(x_c)) < label_noise_eps
                n_corrupt = int(corrupt_mask.sum())
                if n_corrupt > 0:
                    rep_idx = self.rng.choice(len(sub_other), size=n_corrupt, replace=True)
                    x_noise = self._normalize(sub_other.iloc[rep_idx][FEATURE_COLS].to_numpy(dtype=np.float32))
                    x_c[corrupt_mask] = x_noise

            y_c = np.full(len(x_c), c, dtype=np.int64)
            self.d_ref[c] = (x_c, y_c)
        return self.d_ref

    def refresh_evidence(
        self,
        dref_df: pd.DataFrame,
        round_t: int,
        force: bool = False,
        label_noise_eps: float = 0.0,
    ) -> bool:
        """Sliding-window refresh of rho_ref fraction every W_ref rounds (or on rollback)."""
        if not force and (round_t % self.cfg["refresh_period_W"] != 0):
            return False

        rho = self.cfg["refresh_fraction_rho"]
        for c in range(1, self.num_classes + 1):
            if c not in self.d_ref or len(self.d_ref[c][0]) == 0:
                continue
            x_old, y_old = self.d_ref[c]
            n_c = len(x_old)
            k_rep = max(1, int(np.floor(rho * n_c)))

            sub = dref_df[dref_df["attackType"] == c]
            if len(sub) == 0:
                continue
            idx = self.rng.choice(len(sub), size=min(k_rep, len(sub)), replace=False)
            x_new = self._normalize(sub.iloc[idx][FEATURE_COLS].to_numpy(dtype=np.float32))
            y_new = np.full(len(x_new), c, dtype=np.int64)
            if label_noise_eps > 0.0:
                flip = self.rng.random(len(y_new)) < label_noise_eps
                y_new[flip] = 0

            x_updated = np.concatenate([x_old[len(x_new):], x_new], axis=0)
            y_updated = np.concatenate([y_old[len(y_new):], y_new], axis=0)
            self.d_ref[c] = (x_updated, y_updated)
        return True

