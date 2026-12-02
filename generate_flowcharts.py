"""Generate clean, high-DPI flowcharts for the 60-page EV Security Systems documentation."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(r"E:\final\docs_assets")
OUT.mkdir(parents=True, exist_ok=True)


def _box(ax, x, y, w, h, text, fc="#EEF4FF", ec="#2B5B84", fs=8.5, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                       facecolor=fc, edgecolor=ec, linewidth=1.4)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color="#111827", wrap=True)


def _arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.4))
    if label:
        ax.text((x1 + x2) / 2 + 0.015, (y1 + y2) / 2, label, fontsize=7.5, color="#374151", va="center")


def make_evolution_flowchart():
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("End-to-End Research Evolution (Weeks 2-11)", fontsize=12, fontweight="bold", pad=10)
    nodes = [
        (0.03, 0.78, 0.28, 0.14, "Weeks 2-3: Theory & Design\nFactor-32 n_min, Anchored Rollback,\nS1-S7 Attacks, 13-Module Spec", "#EFF6FF"),
        (0.36, 0.78, 0.28, 0.14, "Weeks 4-5: Prototype & Audit\n15/15 Tests, 105 Stage-C Runs,\nHoeffding eta_c Starvation Found", "#FEF3C7"),
        (0.69, 0.78, 0.28, 0.14, "Week 6: Recovery & EB Gate\nDecoupled OvR BCE Loss,\nFLTrust Root Fix, EB Dual Gate", "#ECFDF5"),
        (0.69, 0.44, 0.28, 0.14, "Week 7: Real VeReMi-Ext\n82.26M Rows, 38/38 Archives,\n0.05 Acc Collapse Under W=1 MLP", "#FEE2E2"),
        (0.36, 0.44, 0.28, 0.14, "Week 8: Diagnostics & Pareto\nlog1p+clip Outliers, W=5 Temporal,\n3.03x FedAvg Cancel, Soft Gate", "#FEF3C7"),
        (0.03, 0.44, 0.28, 0.14, "Week 9: Hybrid Temporal FL\nW=5 Backbone + Softmax + 19 OvR,\nAcc 0.49, hon_acc Still ~0.10", "#EFF6FF"),
        (0.03, 0.10, 0.42, 0.16, "Week 10: Adaptive 3-State + Minority Agg\nGRU W=5 (10r) + FedProx + CB Loss + Sender Cap\nhon_acc 0.72, wr 0.06, S2 tgt_mal=0.0, S7 +0.39", "#D1FAE5"),
        (0.55, 0.10, 0.42, 0.16, "Week 11: Generalization & Stress Audit\n6-20r, K=5 vs K=8 Dirichlet, 12 Stress Cases\nRole-Split Failure (1.0) & K=15 Trust Cost (69%)", "#E0E7FF"),
    ]
    for x, y, w, h, t, c in nodes:
        _box(ax, x, y, w, h, t, fc=c, fs=8)
    _arrow(ax, 0.31, 0.85, 0.36, 0.85)
    _arrow(ax, 0.64, 0.85, 0.69, 0.85)
    _arrow(ax, 0.83, 0.78, 0.83, 0.58)
    _arrow(ax, 0.69, 0.51, 0.64, 0.51)
    _arrow(ax, 0.36, 0.51, 0.31, 0.51)
    _arrow(ax, 0.17, 0.44, 0.17, 0.26)
    _arrow(ax, 0.45, 0.18, 0.55, 0.18)
    fig.tight_layout(); fig.savefig(OUT / "flow_evolution.png", dpi=180); plt.close(fig)


def make_data_pipeline_flowchart():
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Causal Sender-Disjoint W=5 Temporal Data & Leakage-Prevention Pipeline", fontsize=11, fontweight="bold", pad=8)
    _box(ax, 0.03, 0.68, 0.26, 0.20, "1. Raw VeReMi-Extension\n38/38 CSV.GZ (82.26M rows)\n2,480 exact BSM dups removed\nWorking/15k Stratified Splits", "#EFF6FF", fs=8)
    _box(ax, 0.37, 0.68, 0.26, 0.20, "2. Kinematic Residuals\nSort by (sender, sendTime)\nCompute e_pv, e_va, dt, sudden\nlog1p(clip) on outliers", "#FEF3C7", fs=8)
    _box(ax, 0.71, 0.68, 0.26, 0.20, "3. Sender-Disjoint Split\nTrain (62) / D_ref (17) / Test (25)\nassert_sender_disjoint()\nTrain-only mean/std & RSU", "#ECFDF5", fs=8)
    _box(ax, 0.18, 0.18, 0.28, 0.22, "4. Causal W=5 Windows\n[t-4..t] from same sender\nTarget = label at frame t\n0 invalid timestamps", "#E0E7FF", fs=8)
    _box(ax, 0.54, 0.18, 0.28, 0.22, "5. Hash & Manifest Audit\nSHA-1 cross-split check: 0 dups\n8,744 / 2,931 / 2,899 windows\n20/20/20 classes covered", "#D1FAE5", fs=8)
    _arrow(ax, 0.29, 0.78, 0.37, 0.78)
    _arrow(ax, 0.63, 0.78, 0.71, 0.78)
    _arrow(ax, 0.84, 0.68, 0.32, 0.40)
    _arrow(ax, 0.46, 0.29, 0.54, 0.29)
    fig.tight_layout(); fig.savefig(OUT / "flow_data_pipeline.png", dpi=180); plt.close(fig)


def make_hybrid_arch_flowchart():
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Hybrid Temporal Model & Three-Level Federated Aggregation (Weeks 9-11)", fontsize=11, fontweight="bold", pad=8)
    _box(ax, 0.03, 0.36, 0.18, 0.28, "Input X_i\n(B, W=5, F=12)\nCausal BSM Seq", "#EFF6FF", fs=8.5)
    _box(ax, 0.26, 0.36, 0.22, 0.28, "Temporal Backbone f_theta\nGRU / MLP / 1D-CNN\nShared z_i in R^128\n(FLTrust + FedProx)", "#E0E7FF", fs=8)
    _box(ax, 0.56, 0.58, 0.38, 0.28, "20-Class Softmax Head\np_i = softmax(W_s z_i + b_s)\nClass-Balanced CE Loss\nRow-wise gated by alpha[i, c]", "#ECFDF5", fs=8)
    _box(ax, 0.56, 0.14, 0.38, 0.28, "19 OvR Trust Heads (c=1..19)\nh_c(z_i) = sigmoid(W_c z_i + b_c)\nEvaluated on D_ref -> alpha[i, c]\nCombined w/ Sender Support N_eff", "#FEF3C7", fs=8)
    _arrow(ax, 0.21, 0.50, 0.26, 0.50)
    _arrow(ax, 0.48, 0.55, 0.56, 0.70)
    _arrow(ax, 0.48, 0.45, 0.56, 0.28)
    _arrow(ax, 0.75, 0.42, 0.75, 0.58, "alpha[i, c]")
    fig.tight_layout(); fig.savefig(OUT / "flow_hybrid_arch.png", dpi=180); plt.close(fig)


def make_adaptive_trust_flowchart():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Adaptive Five-Regime / Three-Outcome Trust Gate (Week 10-11)", fontsize=11, fontweight="bold", pad=8)
    _box(ax, 0.03, 0.74, 0.24, 0.18, "Active Client i on Head c\nEval on D_ref(c) & Competing Neg\nCompute z_pos, z_neg, r_p, EMA s", "#EFF6FF", fs=8)
    _box(ax, 0.34, 0.74, 0.22, 0.18, "Support Check\nn_c < min_support (8)?", "#FEF3C7", fs=8)
    _box(ax, 0.64, 0.74, 0.30, 0.18, "DOWNWEIGHT (Insufficient)\nUniform over active clients\n(Prevents Week 9 head freeze)", "#E0E7FF", fs=8)
    _box(ax, 0.34, 0.44, 0.22, 0.18, "Strong Negative Check\nz_pos < -0.15 or z_neg < -0.15?", "#FEE2E2", fs=8)
    _box(ax, 0.64, 0.44, 0.30, 0.18, "REJECT (w = 0.0)\nBlocks blinding & poisoning\nalpha[i, c] = 0", "#FCA5A5", fs=8)
    _box(ax, 0.03, 0.12, 0.26, 0.20, "Weak Negative Check\n-0.15 <= min(z_p,z_n) < -0.05\n-> DOWNWEIGHT (w = 0.02)", "#FEF3C7", fs=8)
    _box(ax, 0.36, 0.12, 0.26, 0.20, "Strong / Weak Positive\ns > 0 -> ACCEPT\nw = max(0, s - tau*r_p) + 0.15", "#D1FAE5", fs=8)
    _box(ax, 0.69, 0.12, 0.26, 0.20, "Normalize & Support Weight\nalpha[i,c] * sqrt(N_eff(i,c))\nApplied to OvR + Softmax Row c", "#ECFDF5", fs=8)
    _arrow(ax, 0.27, 0.83, 0.34, 0.83)
    _arrow(ax, 0.56, 0.83, 0.64, 0.83, "Yes")
    _arrow(ax, 0.45, 0.74, 0.45, 0.62, "No")
    _arrow(ax, 0.56, 0.53, 0.64, 0.53, "Yes")
    _arrow(ax, 0.45, 0.44, 0.16, 0.32, "No")
    _arrow(ax, 0.45, 0.44, 0.49, 0.32, "No")
    _arrow(ax, 0.29, 0.22, 0.36, 0.22)
    _arrow(ax, 0.62, 0.22, 0.69, 0.22)
    fig.tight_layout(); fig.savefig(OUT / "flow_adaptive_trust.png", dpi=180); plt.close(fig)


def make_fl_round_flowchart():
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Single Federated Round Execution & Validation Selection (Week 11)", fontsize=11, fontweight="bold", pad=8)
    _box(ax, 0.03, 0.58, 0.20, 0.26, "1. Broadcast Model\nSelect part_ids\n(25%-100% clients)", "#EFF6FF", fs=8)
    _box(ax, 0.27, 0.58, 0.22, 0.26, "2. Local Training\nCB-CE + 0.5*L_OvR\n+ FedProx (mu=0.01)", "#FEF3C7", fs=8)
    _box(ax, 0.53, 0.58, 0.20, 0.26, "3. Attack Sim\nS2 / S3 / S6 / S7\nRole-Split / Scale", "#FEE2E2", fs=8)
    _box(ax, 0.77, 0.58, 0.20, 0.26, "4. FLTrust Backbone\nRoot grad on D_ref\nCosine ReLU + Norm", "#E0E7FF", fs=8)
    _box(ax, 0.53, 0.14, 0.22, 0.26, "5. Adaptive 3-State\nPer-head alpha[i,c]\n+ N_eff(i,c) cap=10", "#D1FAE5", fs=8)
    _box(ax, 0.23, 0.14, 0.24, 0.26, "6. D_ref Val Checkpoint\nSave best val_macro_f1\nLog ECE, R_cancel, ASR", "#ECFDF5", fs=8)
    _arrow(ax, 0.23, 0.71, 0.27, 0.71)
    _arrow(ax, 0.49, 0.71, 0.53, 0.71)
    _arrow(ax, 0.73, 0.71, 0.77, 0.71)
    _arrow(ax, 0.87, 0.58, 0.64, 0.40)
    _arrow(ax, 0.53, 0.27, 0.47, 0.27)
    _arrow(ax, 0.23, 0.27, 0.13, 0.58, "Next Rnd")
    fig.tight_layout(); fig.savefig(OUT / "flow_fl_round.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    make_evolution_flowchart()
    make_data_pipeline_flowchart()
    make_hybrid_arch_flowchart()
    make_adaptive_trust_flowchart()
    make_fl_round_flowchart()
    print("Generated 5 flowcharts in", OUT)
