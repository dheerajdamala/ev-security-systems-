# Week 11 — Phase 9: Research & Theoretical Reassessment

1. **Reproducible Evidence (N1–N6 & H1–H5):**
   - **Supported:** Class-conditioned adaptive 3-state trust outperforms global `FLTrust` on target-head security (`0.0000` vs `0.2992` on `S2`; `0.0000` vs `0.6246` on `S6`) while recovering honest participation (`hon_acc=0.67–0.81`, `hon_tgt_w=0.60–1.00`) and nonzero `worst_class_recall` (`0.025–0.147`).
   - **Weakened / Conditional Claims:** Security does **not** hold unconditionally under **coordinated role-splitting** (`S2_role_split_5`: `tgt_mal_sm = 1.0000`) or **high-client Dirichlet fragmentation** (`K=8, dir=0.5`: `acc=0.18–0.36`, `tgt_mal=0.3625` at `part=1.0`). Claims of universal collusion resistance must be scoped to **homogeneous or overlapping target-class blinding** with sufficient per-client sender support.
   - **Scalability Limitation:** Server trust verification scales as $O(K \cdot C)$ separate forward passes (`53.65s` / `69%` of runtime at $K=15$), requiring representation caching for large-scale deployment.
