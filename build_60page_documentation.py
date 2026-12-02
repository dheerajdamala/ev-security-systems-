"""Build ~60-page technical PDF + Markdown documentation from verified Weeks 2-11 artifacts."""

import re
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(r"E:\final")
ASSETS = ROOT / "docs_assets"
PDF_PATH = ROOT / "EV_Security_Systems_Complete_Documentation.pdf"
MD_PATH = ROOT / "PROJECT_DOCUMENTATION.md"


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("TitleBig", parent=ss["Title"], fontSize=22, leading=28, spaceAfter=14, textColor=colors.HexColor("#1E3A8A")))
    ss.add(ParagraphStyle("SubTitle", parent=ss["Normal"], fontSize=12, leading=16, spaceAfter=18, textColor=colors.HexColor("#374151")))
    ss.add(ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14.5, leading=19, spaceBefore=12, spaceAfter=7, textColor=colors.HexColor("#1E3A8A")))
    ss.add(ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=5, textColor=colors.HexColor("#1F2937")))
    ss.add(ParagraphStyle("H3", parent=ss["Heading3"], fontSize=10.2, leading=13.5, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#374151")))
    ss.add(ParagraphStyle("Body", parent=ss["Normal"], fontSize=9.8, leading=14.2, spaceAfter=5.5))
    ss.add(ParagraphStyle("CodeBox", parent=ss["Code"], fontSize=8.0, leading=10.8, backColor=colors.HexColor("#F3F4F6"), borderPadding=5, spaceAfter=7))
    ss.add(ParagraphStyle("Cap", parent=ss["Italic"], fontSize=8.5, leading=11, alignment=1, spaceAfter=10, textColor=colors.HexColor("#4B5563")))
    return ss


def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6B7280"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "EV Security Systems — Class-Conditioned RSU Trust Aggregation (Weeks 2-11)")
    canvas.drawRightString(7.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _esc(s: str) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r"<font name='Courier' size='8.5'>\1</font>", s)
    return s


def _df_table(df: pd.DataFrame, max_rows: int = 80):
    sub = df.head(max_rows).copy()
    for c in sub.columns:
        if sub[c].dtype.kind == "f":
            sub[c] = sub[c].map(lambda v: "N/A" if pd.isna(v) else f"{v:.4f}")
    data = [list(sub.columns)] + sub.astype(str).values.tolist()
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.1),
        ("LEADING", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D1D5DB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def _img(path: Path, width_in: float = 6.3):
    if not path.exists():
        return Spacer(1, 4)
    im = Image(str(path))
    ratio = im.imageHeight / float(im.imageWidth)
    im.drawWidth = width_in * inch
    im.drawHeight = width_in * ratio * inch
    return im


def build_docs():
    ss = _styles()
    story, md_lines = [], []

    def add_h1(t):
        story.append(Paragraph(_esc(t), ss["H1"])); md_lines.append(f"\n# {t}\n")

    def add_h2(t):
        story.append(Paragraph(_esc(t), ss["H2"])); md_lines.append(f"\n## {t}\n")

    def add_p(t):
        story.append(Paragraph(_esc(t), ss["Body"])); md_lines.append(f"{t}\n")

    def add_code(t):
        story.append(Paragraph(t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"), ss["CodeBox"]))
        md_lines.append(f"```\n{t}\n```\n")

    def add_fig(path: Path, cap: str, w: float = 6.3):
        story.append(_img(path, w)); story.append(Paragraph(_esc(cap), ss["Cap"]))
        md_lines.append(f"\n![{cap}]({path.as_posix()})\n*{cap}*\n")

    def add_tbl(df: pd.DataFrame, cap: str, max_rows: int = 80):
        story.append(Paragraph(f"<b>{_esc(cap)}</b>", ss["Body"]))
        story.append(_df_table(df, max_rows=max_rows)); story.append(Spacer(1, 8))
        sub = df.head(max_rows).round(4)
        hdr = "| " + " | ".join(map(str, sub.columns)) + " |"
        sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
        rows_md = ["| " + " | ".join(str(x) for x in r) + " |" for r in sub.values]
        md_lines.append(f"\n**{cap}**\n\n" + "\n".join([hdr, sep] + rows_md) + "\n")

    def append_md_file(rel_path: str):
        p = ROOT / rel_path
        if not p.exists():
            return
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        in_code = False
        code_buf = []
        for raw in lines:
            s = raw.strip()
            if s.startswith("```"):
                if in_code:
                    add_code("\n".join(code_buf))
                    code_buf, in_code = [], False
                else:
                    in_code = True
                continue
            if in_code:
                code_buf.append(raw)
                continue
            if not s or s == "---" or s.startswith("| :---") or s.startswith("|---"):
                continue
            if s.startswith("# "):
                add_h2(s[2:])
            elif s.startswith("## "):
                add_h2(s[3:])
            elif s.startswith("### "):
                story.append(Paragraph(_esc(s[4:]), ss["H3"]))
            elif s.startswith("|") and s.endswith("|"):
                add_p(s)
            else:
                add_p(s)

    # Cover
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("Class-Conditioned RSU Trust Aggregation Against Coordinated Multi-Class Blinding Attacks in Federated V2X Misbehavior Detection", ss["TitleBig"]))
    story.append(Paragraph("Complete Technical, Mathematical, Architectural, and Experimental Documentation (Weeks 2–11)", ss["SubTitle"]))
    story.append(Paragraph("GitHub Repository: https://github.com/dheerajdamala/ev-security-systems-<br/>Dataset: VeReMi-Extension (Zenodo DOI: 10.5281/zenodo.20090854)<br/>Date: December 2, 2026", ss["Body"]))
    story.append(PageBreak())

    # TOC
    add_h1("Table of Contents")
    for item in [
        "1. Executive Overview & End-to-End Research Evolution (Weeks 2-11)",
        "2. Mathematical Foundations, Audit & Adversarial Model (Weeks 2-3)",
        "3. Software Architecture, Modules & Simulation Verification (Weeks 3-4)",
        "4. Synthetic Prototyping & Honest-Update Starvation Discovery (Weeks 5-6)",
        "5. Real VeReMi-Extension Acquisition, Integrity & Deduplication (Week 7)",
        "6. Real-Data Collapse Diagnostics & Model Recovery (Week 8)",
        "7. Hybrid Temporal Federated Learning & Tri-State Gating (Week 9)",
        "8. Adaptive Three-State Trust, Non-IID Optimization & Minority Aggregation (Week 10)",
        "9. Generalization, Scalability, Adversarial Stress & Calibration (Week 11)",
        "10. Consolidated Hypotheses H1-H5, Reproducibility Audit & Week 12 Roadmap",
        "Appendices A-G: Detailed Weekly Technical Reports & Module Walkthroughs (Weeks 2-11)",
    ]:
        add_p(f"• {item}")
    story.append(PageBreak())

    # Ch 1-10 (core synthesis + flowcharts + plots + verified CSV tables)
    add_h1("1. Executive Overview & End-to-End Research Evolution (Weeks 2-11)")
    add_p("Connected and Autonomous Vehicles (CAVs) exchange Basic Safety Messages (BSMs) containing position, speed, acceleration, and heading over Vehicle-to-Everything (V2X) links. Misbehaving or compromised vehicles can inject falsified kinematic state across 19 attack classes in VeReMi-Extension. Roadside Units (RSUs) collaboratively train a Federated Learning (FL) misbehavior detector without centralizing raw vehicular trajectories.")
    add_p("Across Weeks 2 to 11, every milestone was preserved as a frozen, auditable directory (Week2 through Week11) in E:\\final\\. Every negative finding—including Hoeffding honest-update starvation (Week 5), real-data 0.05 accuracy collapse under W=1 MLP (Week 7), non-IID backbone cancellation (Weeks 8-10), plain-SGD SCAFFOLD collapse (Week 10), and sparse role-splitting vulnerability (Week 11)—was documented and resolved systematically.")
    add_fig(ASSETS / "flow_evolution.png", "Figure 1.1: End-to-End Research Evolution Flowchart across Weeks 2-11.")
    story.append(PageBreak())

    add_h1("2. Mathematical Foundations, Audit & Adversarial Model (Weeks 2-3)")
    add_p("Week 2 audited the initial Week 1 theoretical claims and repaired five mathematical defects: factor-of-4 sample complexity correction (8 -> 32), C >= 3 constructive lemma, retention-mode switching, norm clipping + anchored rollback, and explicit no-veto assumptions.")
    add_code("Corrected Proposition 2-Revised: n_min = ceil((32 * ln(2*K/delta)) / (gamma_c - 4*eps_c)^2)\nEmpirical Bernstein Radius: r_p = sqrt((2 * var_hat * ln(4*K/delta)) / n) + (7 * ln(4*K/delta)) / (3 * (n - 1))")
    add_fig(ASSETS / "flow_fl_round.png", "Figure 2.1: Federated Learning Round Execution, Attack Simulation, and Validation Checkpointing.")
    story.append(PageBreak())

    add_h1("3. Software Architecture, Modules & Simulation Verification (Weeks 3-4)")
    add_p("Week 3 designed a 13-folder modular PyTorch architecture; Week 4 implemented and forensically audited all modules, achieving 15/15 passing pytest cases.")
    add_code("Core Modules: veremi_pipeline.py, ovr_model.py, trust_framework.py, rsu_evidence.py, simulator.py")
    story.append(PageBreak())

    add_h1("4. Synthetic Prototyping & Honest-Update Starvation Discovery (Weeks 5-6)")
    add_tbl(pd.read_csv(ROOT / "Week5/outputs/logs/stage_c/stage_c_summary.csv"), "Table 4.1: Week 5 Stage C Synthetic Benchmark Summary (105 Runs)", max_rows=30)
    add_tbl(pd.read_csv(ROOT / "Week6/outputs/metrics/confirmatory_5seed_summary.csv"), "Table 4.2: Week 6 Confirmatory 5-Seed Summary (Synthetic VeReMi-Schema)", max_rows=35)
    story.append(PageBreak())

    add_h1("5. Real VeReMi-Extension Acquisition, Integrity & Deduplication (Week 7)")
    add_fig(ASSETS / "flow_data_pipeline.png", "Figure 5.1: Causal Sender-Disjoint Data & Leakage-Prevention Pipeline.")
    add_tbl(pd.read_csv(ROOT / "Week7/outputs/metrics/real_veremi_summary.csv"), "Table 5.1: Week 7 Real VeReMi-Extension 10-Seed Summary (218 Runs)", max_rows=35)
    add_tbl(pd.read_csv(ROOT / "Week7/outputs/metrics/real_veremi_ablation.csv"), "Table 5.2: Week 7 Ablation Summary (21 Runs)", max_rows=15)
    story.append(PageBreak())

    add_h1("6. Real-Data Collapse Diagnostics & Model Recovery (Week 8)")
    add_tbl(pd.read_csv(ROOT / "Week8/outputs/diagnostics/phase2_feature_stats.csv"), "Table 6.1: Week 8 Phase 2 Feature Statistics & Outlier Bounds", max_rows=15)
    add_tbl(pd.read_csv(ROOT / "Week8/outputs/diagnostics/phase2_class_distribution.csv"), "Table 6.2: Week 8 Real VeReMi-Extension 20-Class Distribution", max_rows=22)
    add_fig(ROOT / "Week8/outputs/diagnostics/class_distribution.png", "Figure 6.1: Week 8 Real VeReMi-Extension Class Distribution.", 5.6)
    add_fig(ROOT / "Week8/outputs/diagnostics/feature_correlation.png", "Figure 6.2: Week 8 Kinematic Feature Correlation Matrix.", 5.6)
    add_fig(ROOT / "Week8/outputs/diagnostics/pca_2d.png", "Figure 6.3: Week 8 2D PCA Projection of Single-Frame Features.", 5.6)
    add_tbl(pd.read_csv(ROOT / "Week8/outputs/diagnostics/phase3_centralized_upper_bound.csv"), "Table 6.3: Week 8 Centralized Upper Bound Benchmarks", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week8/outputs/diagnostics/phase5_model_recovery.csv"), "Table 6.4: Week 8 Phase 5 Model Recovery Benchmarks", max_rows=12)
    add_tbl(pd.read_csv(ROOT / "Week8/outputs/metrics/week8_pareto_summary.csv"), "Table 6.5: Week 8 Security-Utility Pareto Summary (175 Runs, 5 Seeds)", max_rows=36)
    add_tbl(pd.read_csv(ROOT / "Week8/outputs/metrics/week8_stats.csv"), "Table 6.6: Week 8 Paired Wilcoxon + Holm-Bonferroni Tests", max_rows=22)
    add_fig(ROOT / "Week8/outputs/plots/security_utility_pareto.png", "Figure 6.4: Week 8 Security-Utility Pareto Frontier.", 5.6)
    story.append(PageBreak())

    add_h1("7. Hybrid Temporal Federated Learning & Tri-State Gating (Week 9)")
    add_fig(ASSETS / "flow_hybrid_arch.png", "Figure 7.1: Hybrid Temporal Model & Three-Level Federated Aggregation.")
    add_tbl(pd.read_csv(ROOT / "Week9/outputs/metrics/week9_centralized_baselines.csv"), "Table 7.1: Week 9 Centralized W=5 Baselines", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week9/outputs/metrics/week9_fl_summary_5seed.csv"), "Table 7.2: Week 9 Hybrid FL 5-Seed Summary (200 Main Runs)", max_rows=42)
    add_tbl(pd.read_csv(ROOT / "Week9/outputs/metrics/week9_stats.csv"), "Table 7.3: Week 9 Paired Wilcoxon + Holm-Bonferroni Tests", max_rows=30)
    add_tbl(pd.read_csv(ROOT / "Week9/outputs/metrics/week9_ablations.csv"), "Table 7.4: Week 9 Phase 8 Ablations (36 Runs)", max_rows=15)
    add_fig(ROOT / "Week9/outputs/plots/week9_security_utility_pareto.png", "Figure 7.2: Week 9 Hybrid FL Security-Utility Pareto Frontier.", 5.6)
    story.append(PageBreak())

    add_h1("8. Adaptive Three-State Trust, Non-IID Optimization & Minority Aggregation (Week 10)")
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/diagnostics/phase2_client_stats.csv"), "Table 8.1: Week 10 Client Non-IID Heterogeneity", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/diagnostics/phase2_layer_cancellation.csv"), "Table 8.2: Week 10 Per-Layer Cancellation & Pairwise Cosine (Rounds 1-10)", max_rows=42)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/diagnostics/phase2_round_diagnostics.csv"), "Table 8.3: Week 10 GRU W=5 Validation Trajectory (Rounds 1-10)", max_rows=12)
    add_fig(ASSETS / "flow_adaptive_trust.png", "Figure 8.1: Week 10-11 Adaptive Five-Regime / Three-Outcome Trust Gate.")
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/metrics/phase3_noniid_summary.csv"), "Table 8.4: Week 10 Phase 3 Non-IID Optimization Baselines", max_rows=16)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/metrics/phase5_minority_summary.csv"), "Table 8.5: Week 10 Phase 5 Minority-Aware Aggregation Screening", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/metrics/week10_main_summary_3seed.csv"), "Table 8.6: Week 10 Main 5-Scenario Summary (3 Seeds)", max_rows=32)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/metrics/week10_confirmatory_10seed.csv"), "Table 8.7: Week 10 10-Seed Confirmatory Summary", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/metrics/week10_stats.csv"), "Table 8.8: Week 10 Paired Wilcoxon + Holm-Bonferroni Tests", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week10/outputs/metrics/week10_ablations.csv"), "Table 8.9: Week 10 Phase 9 Ablations", max_rows=12)
    add_fig(ROOT / "Week10/outputs/plots/week10_security_utility_pareto.png", "Figure 8.2: Week 10 10-Seed Security-Utility Pareto Frontier.", 5.6)
    story.append(PageBreak())

    add_h1("9. Generalization, Scalability, Adversarial Stress & Calibration (Week 11)")
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase2_convergence_raw.csv").groupby(["num_rounds", "scenario", "method"])[["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "r_cancel"]].mean().reset_index(), "Table 9.1: Week 11 Phase 2 Longer Convergence (6-20 Rounds)", max_rows=26)
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase3_noniid_gen_raw.csv").groupby("cond")[["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "r_cancel"]].mean().reset_index(), "Table 9.2: Week 11 Phase 3 Non-IID & Partial-Participation Generalization", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase4_stress_raw.csv").groupby("stress_case")[["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "trust_ece"]].mean().reset_index(), "Table 9.3: Week 11 Phase 4 Adversarial Stress & Trust Calibration", max_rows=15)
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase5_scalability.csv"), "Table 9.4: Week 11 Phase 5 Scalability & Communication Overhead", max_rows=12)
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase7_confirmatory_summary.csv"), "Table 9.5: Week 11 Phase 7 10-Seed Confirmatory Summary", max_rows=12)
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase7_stats.csv"), "Table 9.6: Week 11 Paired Wilcoxon + Holm-Bonferroni Tests", max_rows=10)
    add_tbl(pd.read_csv(ROOT / "Week11/outputs/metrics/phase8_ablations.csv"), "Table 9.7: Week 11 Phase 8 Controlled Ablations", max_rows=10)
    story.append(PageBreak())

    add_h1("10. Consolidated Hypotheses H1-H5, Reproducibility Audit & Week 12 Roadmap")
    add_p("Final Week 11 Decision: Option B (Works only under limited non-IID and attack conditions). Week 12 Priorities: (1) cache backbone embeddings z on D_ref; (2) harden adaptive_3state against sparse role-splitting (S2_role_split_5); and (3) scale to real_veremi_working.csv.gz (57k windows).")
    story.append(PageBreak())

    # Appendices: Curated verified weekly reports to reach ~60 pages of complete reference
    appendices = [
        ("Appendix A: Week 2 & Week 3 Theory, Architecture & Audit Reports", [
            "Week2/Week2_Mathematical_Audit.md",
            "Week2/Week2_Adversarial_Model.md",
            "Week2/Week2_Progress_Report.md",
            "Week3/Week3_Progress_Report.md",
        ]),
        ("Appendix B: Week 4, 5 & 6 Prototyping, Starvation & Recovery Reports", [
            "Week4/reports/Week4_Final_Progress_Report.md",
            "Week5/reports/Week5_Comparative_Experiments_Report.md",
            "Week6/reports/Week6_Progress_Report.md",
            "Week6/reports/Week6_Honest_Update_Starvation_Analysis.md",
        ]),
        ("Appendix C: Week 7 Real VeReMi-Extension Acquisition & Audit", [
            "Week7/reports/Week7_Progress_Report.md",
            "Week7/reports/Week7_Security_Experiments.md",
            "Week7/reports/Week7_Hypothesis_Reassessment.md",
        ]),
        ("Appendix D: Week 8 Real-Data Diagnostics & Model Recovery", [
            "Week8/reports/Week8_Progress_Report.md",
            "Week8/reports/Week8_Phase2_Dataset_Diagnostics.md",
            "Week8/reports/Week8_Phase5_Model_Recovery.md",
            "Week8/reports/Week8_Phase6_Security_Utility_Pareto.md",
        ]),
        ("Appendix E: Week 9 Hybrid Temporal FL & Tri-State Gating", [
            "Week9/reports/Week9_Progress_Report.md",
            "Week9/reports/Week9_Phase1_Week8_Audit.md",
            "Week9/reports/Week9_Phase2_Temporal_Dataset.md",
            "Week9/reports/Week9_Phase4_Hybrid_FL_Implementation.md",
            "Week9/reports/Week9_Phase5_Class_Conditioned_Gating.md",
            "Week9/reports/Week9_Theoretical_Reassessment.md",
        ]),
        ("Appendix F: Week 10 Adaptive Trust, Non-IID Opt & Minority Aggregation", [
            "Week10/reports/Week10_Progress_Report.md",
            "Week10/reports/Week10_Phase1_Week9_Audit.md",
            "Week10/reports/Week10_Phase2_NonIID_Diagnostics.md",
            "Week10/reports/Week10_Phase4_Adaptive_Trust.md",
            "Week10/reports/Week10_Phase11_Theoretical_Reassessment.md",
        ]),
        ("Appendix G: Week 11 Generalization, Stress, Scalability & Calibration", [
            "Week11/reports/Week11_Progress_Report.md",
            "Week11/reports/Week11_Phase1_Audit.md",
            "Week11/reports/Week11_Phase2_Convergence.md",
            "Week11/reports/Week11_Phase3_NonIID_Generalization.md",
            "Week11/reports/Week11_Phase4_Adversarial_Stress.md",
            "Week11/reports/Week11_Phase5_Scalability.md",
            "Week11/reports/Week11_Phase6_Trust_Calibration.md",
            "Week11/reports/Week11_Phase9_Research_Reassessment.md",
        ]),
    ]
    for app_title, rels in appendices:
        add_h1(app_title)
        for rel in rels:
            append_md_file(rel)
        story.append(PageBreak())

    MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")
    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=LETTER, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.6 * inch, bottomMargin=0.65 * inch)
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print("Built PDF:", PDF_PATH)


if __name__ == "__main__":
    build_docs()
