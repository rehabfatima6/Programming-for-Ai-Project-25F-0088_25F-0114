"""
report_generator.py
-------------------
Generates the pure-white, soft pastel PDF project report
(reports/PAI_Project_Report.pdf) using ReportLab, pulling all theme colors
directly from src/visualizer.py so color edits propagate automatically.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    HRFlowable,
)

from src.visualizer import (
    BACKGROUND_COLOR,
    CARD_ALT_COLOR,
    GRID_COLOR,
    BORDER_COLOR,
    TEXT_COLOR,
    SECONDARY_TEXT_COLOR,
    PINK,
    LAVENDER,
    BABY_BLUE,
    MINT,
    YELLOW,
    PEACH,
    MODEL_COLORS,
)


class PastelReportGenerator:
    """Builds an academic pastel-themed PDF report on a pure white background."""

    BG_MAIN = colors.HexColor(BACKGROUND_COLOR)
    ROW_ALT = colors.HexColor(CARD_ALT_COLOR)
    GRID = colors.HexColor(GRID_COLOR)
    BORDER = colors.HexColor(BORDER_COLOR)
    TEXT_MAIN = colors.HexColor(TEXT_COLOR)
    TEXT_MUTED = colors.HexColor(SECONDARY_TEXT_COLOR)

    PINK = colors.HexColor(PINK)
    LAVENDER = colors.HexColor(LAVENDER)
    BABY_BLUE = colors.HexColor(BABY_BLUE)
    MINT = colors.HexColor(MINT)
    YELLOW = colors.HexColor(YELLOW)
    PEACH = colors.HexColor(PEACH)

    def __init__(self, project_dir, eda_summaries, all_df, core_df, analyzer):
        """Initialize report paths, data tables, and pastel styles."""
        self.project_dir = project_dir
        self.outputs_dir = os.path.join(project_dir, "outputs")
        self.report_path = os.path.join(project_dir, "reports", "PAI_Project_Report.pdf")
        self.eda_summaries = eda_summaries
        self.all_df = all_df
        self.core_df = core_df
        self.analyzer = analyzer
        self.styles = self._build_styles()

    def _build_styles(self):
        """Create ReportLab paragraph styles using the centralized pastel palette."""
        return {
            "cover_tag": ParagraphStyle(
                "cover_tag",
                fontName="Helvetica-Bold",
                fontSize=10.5,
                textColor=self.TEXT_MUTED,
                alignment=TA_CENTER,
                spaceAfter=10,
            ),
            "cover_title": ParagraphStyle(
                "cover_title",
                fontName="Helvetica-Bold",
                fontSize=24,
                leading=30,
                textColor=self.TEXT_MAIN,
                alignment=TA_CENTER,
                spaceAfter=12,
            ),
            "cover_sub": ParagraphStyle(
                "cover_sub",
                fontName="Helvetica",
                fontSize=11.5,
                leading=17,
                textColor=self.TEXT_MUTED,
                alignment=TA_CENTER,
                spaceAfter=18,
            ),
            "h1": ParagraphStyle(
                "h1",
                fontName="Helvetica-Bold",
                fontSize=14.5,
                leading=19,
                textColor=self.TEXT_MAIN,
                spaceBefore=10,
                spaceAfter=4,
            ),
            "h2": ParagraphStyle(
                "h2",
                fontName="Helvetica-Bold",
                fontSize=11.5,
                leading=15,
                textColor=self.TEXT_MAIN,
                spaceBefore=8,
                spaceAfter=4,
            ),
            "body": ParagraphStyle(
                "body",
                fontName="Helvetica",
                fontSize=9.4,
                leading=14,
                textColor=self.TEXT_MAIN,
                alignment=TA_LEFT,
                spaceAfter=6,
            ),
            "bullet": ParagraphStyle(
                "bullet",
                fontName="Helvetica",
                fontSize=9.2,
                leading=13.5,
                leftIndent=14,
                textColor=self.TEXT_MAIN,
                spaceAfter=4,
            ),
            "caption": ParagraphStyle(
                "caption",
                fontName="Helvetica-Oblique",
                fontSize=8.5,
                leading=11,
                textColor=self.TEXT_MUTED,
                alignment=TA_CENTER,
                spaceAfter=10,
            ),
            "tbl_hdr": ParagraphStyle(
                "tbl_hdr",
                fontName="Helvetica-Bold",
                fontSize=8.0,
                leading=10,
                textColor=self.TEXT_MAIN,
                alignment=TA_LEFT,
            ),
            "tbl_hdr_c": ParagraphStyle(
                "tbl_hdr_c",
                fontName="Helvetica-Bold",
                fontSize=8.0,
                leading=10,
                textColor=self.TEXT_MAIN,
                alignment=TA_CENTER,
            ),
            "tbl_cell": ParagraphStyle(
                "tbl_cell",
                fontName="Helvetica",
                fontSize=7.8,
                leading=10,
                textColor=self.TEXT_MAIN,
                alignment=TA_LEFT,
            ),
            "tbl_cell_c": ParagraphStyle(
                "tbl_cell_c",
                fontName="Helvetica",
                fontSize=7.8,
                leading=10,
                textColor=self.TEXT_MAIN,
                alignment=TA_CENTER,
            ),
        }

    def _draw_pastel_page(self, canvas, doc):
        """Paint a pure white page with a soft pastel top ribbon and clean footer."""
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(self.BG_MAIN)
        canvas.rect(0, 0, width, height, stroke=0, fill=1)

        # Subtle 4-color pastel top ribbon (matches the 4 model colors)
        ribbon_colors = [self.PINK, self.LAVENDER, self.BABY_BLUE, self.MINT]
        seg_w = width / 4.0
        for idx, col in enumerate(ribbon_colors):
            canvas.setFillColor(col)
            canvas.rect(idx * seg_w, height - 5, seg_w, 5, stroke=0, fill=1)

        if doc.page > 1:
            canvas.setStrokeColor(self.GRID)
            canvas.setLineWidth(0.6)
            canvas.line(0.6 * inch, 0.55 * inch, width - 0.6 * inch, 0.55 * inch)
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(self.TEXT_MUTED)
            canvas.drawString(
                0.6 * inch,
                0.38 * inch,
                "PAI Semester Project — Multi-Model Classification & Comparative Analysis",
            )
            canvas.drawRightString(width - 0.6 * inch, 0.38 * inch, f"Page {doc.page}")
        canvas.restoreState()

    def _section_divider(self, color=None):
        """Return a soft pastel horizontal rule for section separation."""
        return HRFlowable(
            width="100%",
            thickness=1.6,
            color=color if color is not None else self.LAVENDER,
            spaceBefore=2,
            spaceAfter=8,
        )

    def _styled_table(self, data, col_widths=None, header_color=None):
        """Build a pastel-styled ReportLab Table with alternating soft rows."""
        hdr_bg = header_color if header_color is not None else self.BABY_BLUE
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), hdr_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), self.TEXT_MAIN),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.2),
            ("TEXTCOLOR", (0, 1), (-1, -1), self.TEXT_MAIN),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 7.8),
            ("GRID", (0, 0), (-1, -1), 0.5, self.BORDER),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]
        # Subtle alternating white / ultra-soft pastel tint rows
        for row_idx in range(1, len(data)):
            bg = self.BG_MAIN if row_idx % 2 == 1 else self.ROW_ALT
            style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), bg))

        t = Table(data, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle(style_cmds))
        return t

    def _add_image(self, story, rel_path, caption, max_w=6.7 * inch, max_h=3.35 * inch):
        """Embed an existing 300-DPI chart centered while preserving aspect ratio."""
        full_path = os.path.join(self.outputs_dir, rel_path)
        if not os.path.exists(full_path):
            return
        from PIL import Image as PILImage
        with PILImage.open(full_path) as im:
            w, h = im.size
        aspect = h / float(w)
        disp_w = max_w
        disp_h = disp_w * aspect
        if disp_h > max_h:
            disp_h = max_h
            disp_w = disp_h / aspect
        img = Image(full_path, width=disp_w, height=disp_h)
        img.hAlign = "CENTER"
        story.append(img)
        story.append(Paragraph(caption, self.styles["caption"]))

    def _format_dataset_table(self, df_sub, header_color):
        """Format per-dataset model evaluation table with wrapped cells."""
        headers = [
            Paragraph("Model", self.styles["tbl_hdr"]),
            Paragraph("Train%", self.styles["tbl_hdr_c"]),
            Paragraph("Test%", self.styles["tbl_hdr_c"]),
            Paragraph("Gap%", self.styles["tbl_hdr_c"]),
            Paragraph("Prec%", self.styles["tbl_hdr_c"]),
            Paragraph("Rec%", self.styles["tbl_hdr_c"]),
            Paragraph("F1%", self.styles["tbl_hdr_c"]),
            Paragraph("FN", self.styles["tbl_hdr_c"]),
            Paragraph("FP", self.styles["tbl_hdr_c"]),
        ]
        rows = [headers]
        for _, r in df_sub.iterrows():
            rows.append([
                Paragraph(str(r["Model"]), self.styles["tbl_cell"]),
                Paragraph(f"{r['Train_Accuracy']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Test_Accuracy']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Overfit_Gap']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Precision']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Recall']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['F1_Score']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{int(r['FN'])}", self.styles["tbl_cell_c"]),
                Paragraph(f"{int(r['FP'])}", self.styles["tbl_cell_c"]),
            ])
        widths = [1.85 * inch, 0.56 * inch, 0.56 * inch, 0.56 * inch, 0.56 * inch, 0.56 * inch, 0.56 * inch, 0.5 * inch, 0.5 * inch]
        return self._styled_table(rows, col_widths=widths, header_color=header_color)

    def build_pdf(self):
        """Assemble all required sections and write the pure-white pastel PDF report."""
        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
        doc = SimpleDocTemplate(
            self.report_path,
            pagesize=A4,
            leftMargin=0.6 * inch,
            rightMargin=0.6 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
        )

        story = []

        # ------------------------------------------------------------------
        # COVER PAGE
        # ------------------------------------------------------------------
        story.append(Spacer(1, 0.9 * inch))
        cover_banner = Table(
            [[Paragraph("PRINCIPLES OF ARTIFICIAL INTELLIGENCE — SEMESTER PROJECT", self.styles["cover_tag"])]],
            colWidths=[6.8 * inch],
        )
        cover_banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), self.ROW_ALT),
            ("BOX", (0, 0), (-1, -1), 1.0, self.LAVENDER),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(cover_banner)
        story.append(Spacer(1, 0.3 * inch))
        story.append(Paragraph("Multi-Model Classification &amp; Comparative Analysis", self.styles["cover_title"]))
        story.append(Paragraph(
            "Evaluating Logistic Regression, K-Nearest Neighbors, Decision Trees, and Random Forests "
            "across Network Intrusion Detection, Web Phishing Detection, and Android Malware Detection",
            self.styles["cover_sub"],
        ))
        story.append(self._section_divider(self.PINK))
        story.append(Spacer(1, 0.25 * inch))

        cover_summary = [
            [Paragraph("Project Dimension", self.styles["tbl_hdr"]), Paragraph("Specification", self.styles["tbl_hdr"])],
            [Paragraph("Core Algorithms (4)", self.styles["tbl_cell"]), Paragraph("Logistic Regression (Pastel Pink), K-Nearest Neighbors (Lavender), Decision Tree (Baby Blue), Random Forest (Mint Green)", self.styles["tbl_cell"])],
            [Paragraph("Cybersecurity Datasets (3)", self.styles["tbl_cell"]), Paragraph("CSE-CIC-IDS2018 (Network Intrusion), Web Phishing (87 features), Drebin Android Malware (215 features)", self.styles["tbl_cell"])],
            [Paragraph("Total Core Experiments", self.styles["tbl_cell"]), Paragraph("12 (4 Model Families x 3 Datasets) + Scaling, k-value, and Depth Ablations", self.styles["tbl_cell"])],
            [Paragraph("OOP Architecture", self.styles["tbl_cell"]), Paragraph("DataSetManager, Visualizer, ModelBenchmark, ComparativeAnalyzer, PastelReportGenerator", self.styles["tbl_cell"])],
            [Paragraph("Evaluation Protocol", self.styles["tbl_cell"]), Paragraph("Stratified 80/20 Train/Test Split (random_state=42), Zero Data Leakage", self.styles["tbl_cell"])],
        ]
        story.append(self._styled_table(cover_summary, col_widths=[1.85 * inch, 4.95 * inch], header_color=self.LAVENDER))
        story.append(Spacer(1, 0.35 * inch))

        # Model Color Legend Card on Cover
        legend_rows = [[
            Paragraph("Logistic Regression", self.styles["tbl_cell_c"]),
            Paragraph("K-Nearest Neighbors", self.styles["tbl_cell_c"]),
            Paragraph("Decision Tree", self.styles["tbl_cell_c"]),
            Paragraph("Random Forest", self.styles["tbl_cell_c"]),
        ]]
        legend_tbl = Table(legend_rows, colWidths=[1.7 * inch] * 4)
        legend_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), self.PINK),
            ("BACKGROUND", (1, 0), (1, 0), self.LAVENDER),
            ("BACKGROUND", (2, 0), (2, 0), self.BABY_BLUE),
            ("BACKGROUND", (3, 0), (3, 0), self.MINT),
            ("BOX", (0, 0), (-1, -1), 0.7, self.BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.7, self.BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(legend_tbl)
        story.append(PageBreak())

        # ------------------------------------------------------------------
        # TABLE OF CONTENTS
        # ------------------------------------------------------------------
        story.append(Paragraph("Table of Contents", self.styles["h1"]))
        story.append(self._section_divider(self.LAVENDER))
        toc_rows = [
            [Paragraph("Section", self.styles["tbl_hdr"]), Paragraph("Topic Covered", self.styles["tbl_hdr"])],
            [Paragraph("1", self.styles["tbl_cell_c"]), Paragraph("Introduction & Problem Statement", self.styles["tbl_cell"])],
            [Paragraph("2", self.styles["tbl_cell_c"]), Paragraph("Project Objectives", self.styles["tbl_cell"])],
            [Paragraph("3", self.styles["tbl_cell_c"]), Paragraph("Dataset Descriptions & Security Risk of False Negatives", self.styles["tbl_cell"])],
            [Paragraph("4", self.styles["tbl_cell_c"]), Paragraph("Exploratory Data Analysis (EDA) & Leakage-Free Preprocessing", self.styles["tbl_cell"])],
            [Paragraph("5", self.styles["tbl_cell_c"]), Paragraph("Object-Oriented Architecture & Model Descriptions", self.styles["tbl_cell"])],
            [Paragraph("6", self.styles["tbl_cell_c"]), Paragraph("Evaluation Metrics & Confusion Matrix Foundations", self.styles["tbl_cell"])],
            [Paragraph("7", self.styles["tbl_cell_c"]), Paragraph("Exploratory Data Analysis Visualizations", self.styles["tbl_cell"])],
            [Paragraph("8", self.styles["tbl_cell_c"]), Paragraph("Experimental Results & Model Comparison Tables (All 3 Datasets)", self.styles["tbl_cell"])],
            [Paragraph("9", self.styles["tbl_cell_c"]), Paragraph("Confusion Matrices & Feature Importance Visualizations", self.styles["tbl_cell"])],
            [Paragraph("10", self.styles["tbl_cell_c"]), Paragraph("Overall 12-Experiment Benchmark Table & Visual Summary", self.styles["tbl_cell"])],
            [Paragraph("11", self.styles["tbl_cell_c"]), Paragraph("Comparative Analysis & Discussion", self.styles["tbl_cell"])],
            [Paragraph("12", self.styles["tbl_cell_c"]), Paragraph("Limitations, Conclusion & References", self.styles["tbl_cell"])],
        ]
        story.append(self._styled_table(toc_rows, col_widths=[0.9 * inch, 5.9 * inch], header_color=self.MINT))
        story.append(Spacer(1, 0.25 * inch))

        # ------------------------------------------------------------------
        # 1. INTRODUCTION & 2. OBJECTIVES
        # ------------------------------------------------------------------
        story.append(Paragraph("1. Introduction &amp; Problem Statement", self.styles["h1"]))
        story.append(self._section_divider(self.PINK))
        story.append(Paragraph(
            "Supervised classification is a core Machine Learning task in which an algorithm learns a mapping from labeled "
            "input feature vectors to discrete class labels. In cybersecurity, automated classifiers assist analysts by "
            "flagging malicious network traffic flows, deceptive phishing URLs, and suspicious Android applications before "
            "harm occurs. This project implements a modular, Object-Oriented Python pipeline across three real-world "
            "cybersecurity datasets to compare four foundational classification algorithms.",
            self.styles["body"],
        ))

        story.append(Paragraph("2. Project Objectives", self.styles["h1"]))
        story.append(self._section_divider(self.BABY_BLUE))
        for obj in [
            "Build clean Object-Oriented Python modules (DataSetManager, Visualizer, ModelBenchmark, ComparativeAnalyzer).",
            "Conduct Exploratory Data Analysis (EDA) and strictly leakage-free preprocessing on three diverse tabular datasets.",
            "Train and evaluate four classification models (12 core experiments plus scaling, k-value, and depth ablations).",
            "Analyze Accuracy, Precision, Recall, F1-Score, Specificity, and Confusion Matrices with focus on False Negatives.",
            "Present reproducible, data-driven comparative conclusions with unified pastel-themed 300-DPI visualizations.",
        ]:
            story.append(Paragraph(f"• {obj}", self.styles["bullet"]))

        story.append(PageBreak())

        # ------------------------------------------------------------------
        # 3. DATASETS & 4. EDA + PREPROCESSING
        # ------------------------------------------------------------------
        story.append(Paragraph("3. Dataset Descriptions &amp; Classification Problems", self.styles["h1"]))
        story.append(self._section_divider(self.MINT))
        ds_table = [[
            Paragraph("Dataset", self.styles["tbl_hdr"]),
            Paragraph("Raw Shape", self.styles["tbl_hdr_c"]),
            Paragraph("Active Shape", self.styles["tbl_hdr_c"]),
            Paragraph("Features", self.styles["tbl_hdr_c"]),
            Paragraph("Threat Class", self.styles["tbl_hdr_c"]),
            Paragraph("Class Balance", self.styles["tbl_hdr"]),
        ]]
        for name, eda in self.eda_summaries.items():
            raw_s = f"{eda['raw_shape'][0]:,} x {eda['raw_shape'][1]}"
            act_s = f"{eda['active_shape'][0]:,} x {eda['active_shape'][1]}"
            pos = eda["class_names"][1]
            pcts = ", ".join([f"{k}: {v:.1f}%" for k, v in eda["class_pct"].items()])
            ds_table.append([
                Paragraph(name, self.styles["tbl_cell"]),
                Paragraph(raw_s, self.styles["tbl_cell_c"]),
                Paragraph(act_s, self.styles["tbl_cell_c"]),
                Paragraph(str(eda["n_features"]), self.styles["tbl_cell_c"]),
                Paragraph(pos, self.styles["tbl_cell_c"]),
                Paragraph(pcts, self.styles["tbl_cell"]),
            ])
        story.append(self._styled_table(ds_table, col_widths=[1.25 * inch, 1.0 * inch, 1.0 * inch, 0.65 * inch, 1.05 * inch, 1.85 * inch], header_color=self.BABY_BLUE))
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph(
            "<b>Security Risk of False Negatives:</b> In every dataset, the Positive class (1) represents the security threat "
            "(Infilteration traffic, Phishing URL, or Malware APK). A False Negative (FN) means an actual threat was "
            "incorrectly classified as safe—allowing network intrusion, credential theft, or malware installation.",
            self.styles["body"],
        ))

        story.append(Paragraph("4. Exploratory Data Analysis &amp; Data Preprocessing", self.styles["h1"]))
        story.append(self._section_divider(self.YELLOW))
        eda_rows = [[
            Paragraph("Dataset", self.styles["tbl_hdr"]),
            Paragraph("Missing", self.styles["tbl_hdr_c"]),
            Paragraph("Infinite", self.styles["tbl_hdr_c"]),
            Paragraph("Duplicates", self.styles["tbl_hdr_c"]),
            Paragraph("Constant", self.styles["tbl_hdr_c"]),
            Paragraph("Special Cleaning", self.styles["tbl_hdr"]),
        ]]
        notes = {
            "Network Intrusion": "25 repeated header rows removed; stratified 60k sample; Timestamp dropped",
            "Web Phishing": "url identifier dropped; zero NaNs or duplicates",
            "Android Malware": "5 '?' entries converted to NaN and median-imputed",
        }
        for name, eda in self.eda_summaries.items():
            eda_rows.append([
                Paragraph(name, self.styles["tbl_cell"]),
                Paragraph(str(eda["missing_total"]), self.styles["tbl_cell_c"]),
                Paragraph(str(eda["inf_total"]), self.styles["tbl_cell_c"]),
                Paragraph(f"{eda['duplicate_count']:,}", self.styles["tbl_cell_c"]),
                Paragraph(str(len(eda["constant_cols"])), self.styles["tbl_cell_c"]),
                Paragraph(notes.get(name, "-"), self.styles["tbl_cell"]),
            ])
        story.append(self._styled_table(eda_rows, col_widths=[1.15 * inch, 0.65 * inch, 0.65 * inch, 0.78 * inch, 0.68 * inch, 2.89 * inch], header_color=self.PEACH))
        story.append(Spacer(1, 0.08 * inch))
        story.append(Paragraph(
            "<b>Zero-Leakage Preprocessing Pipeline:</b> (1) Drop identifier columns (Timestamp, url) and separate X and y. "
            "(2) Perform a stratified 80/20 train/test split (random_state=42). (3) Convert +/-inf to NaN and impute missing "
            "values using medians computed strictly on X_train. (4) Fit StandardScaler strictly on X_train and transform X_test "
            "for Logistic Regression and KNN. Tree-based models use clean unscaled features.",
            self.styles["body"],
        ))

        # ------------------------------------------------------------------
        # 5. OOP ARCHITECTURE & MODEL DESCRIPTIONS & 6. EVALUATION METRICS
        # ------------------------------------------------------------------
        story.append(Paragraph("5. Object-Oriented Architecture &amp; Model Descriptions", self.styles["h1"]))
        story.append(self._section_divider(self.LAVENDER))
        for line in [
            "<b>DataSetManager (src/dataset_manager.py):</b> Encapsulates CSV loading, header/placeholder cleanup, stratified sampling, EDA inspection, leakage-free median imputation, and StandardScaler transformation.",
            "<b>Visualizer (src/visualizer.py):</b> Stores the centralized editable pastel palette on a pure white background (#FFFFFF) and exports all 300-DPI charts.",
            "<b>ModelBenchmark (src/model_benchmark.py):</b> Trains and evaluates all four required model families plus scaling, k-value, and tree-depth ablations on the exact same split.",
            "<b>ComparativeAnalyzer (src/analysis.py):</b> Computes data-driven comparative findings across models and datasets.",
        ]:
            story.append(Paragraph(f"• {line}", self.styles["bullet"]))

        story.append(Paragraph("Model Families", self.styles["h2"]))
        for line in [
            "<b>Logistic Regression (Pastel Pink):</b> Linear classifier combining weighted features through a sigmoid function into probabilities; requires StandardScaler for convergence and fair weights.",
            "<b>K-Nearest Neighbors (Soft Lavender):</b> Lazy instance-based classifier assigning the majority label of the k closest training neighbors via Euclidean distance; requires feature scaling.",
            "<b>Decision Tree (Baby Blue):</b> Axis-parallel rule learner maximizing Information Gain (reducing entropy/impurity). Deep unconstrained trees can overfit training noise.",
            "<b>Random Forest (Mint Green):</b> Bagging ensemble of 100 Decision Trees trained on bootstrap samples and random feature subsets, reducing single-tree variance.",
        ]:
            story.append(Paragraph(f"• {line}", self.styles["bullet"]))

        story.append(PageBreak())
        story.append(Paragraph("6. Evaluation Metrics &amp; Confusion Matrix Foundations", self.styles["h1"]))
        story.append(self._section_divider(self.MINT))
        story.append(Paragraph(
            "Using the binary Confusion Matrix (TP, TN, FP, FN), we measure <b>Accuracy</b> = (TP+TN)/Total, "
            "<b>Precision</b> = TP/(TP+FP) (alarm exactness), <b>Recall</b> = TP/(TP+FN) (threat completeness), "
            "<b>F1-Score</b> = 2*(Precision*Recall)/(Precision+Recall), and <b>Specificity</b> = TN/(TN+FP). "
            "On imbalanced data, Accuracy alone can mislead (the <i>Accuracy Trap</i>), making Recall, F1, and FN critical.",
            self.styles["body"],
        ))

        # ------------------------------------------------------------------
        # 7. EDA VISUALIZATIONS
        # ------------------------------------------------------------------
        story.append(Paragraph("7. Exploratory Data Analysis Visualizations", self.styles["h1"]))
        story.append(self._section_divider(self.PINK))
        self._add_image(story, "network_intrusion/network_intrusion_class_distribution.png", "Figure 1: Network Intrusion Class Distribution (71.9% Benign vs. 28.1% Infilteration).", max_h=2.6 * inch)
        self._add_image(story, "phishing/phishing_correlation_heatmap.png", "Figure 2: Web Phishing Correlation Heatmap (Top 10 Meaningful Features).", max_h=3.0 * inch)
        story.append(PageBreak())
        self._add_image(story, "android_malware/android_malware_feature_distributions.png", "Figure 3: Android Malware — Key Static Feature Presence Rates by Class.", max_h=3.2 * inch)
        self._add_image(story, "network_intrusion/network_intrusion_feature_distributions.png", "Figure 4: Network Intrusion — Key Flow Feature Distributions by Class.", max_h=3.2 * inch)
        story.append(PageBreak())

        # ------------------------------------------------------------------
        # 8. EXPERIMENTAL RESULTS PER DATASET
        # ------------------------------------------------------------------
        ds_keys = [
            ("Network Intrusion", "network_intrusion", self.PINK),
            ("Web Phishing", "phishing", self.BABY_BLUE),
            ("Android Malware", "android_malware", self.MINT),
        ]
        story.append(Paragraph("8. Experimental Results Across All Three Datasets", self.styles["h1"]))
        story.append(self._section_divider(self.BABY_BLUE))
        for idx, (ds_name, ds_key, hdr_col) in enumerate(ds_keys, start=1):
            story.append(Paragraph(f"8.{idx} {ds_name}", self.styles["h2"]))
            sub_df = self.all_df[self.all_df["Dataset"] == ds_name]
            story.append(self._format_dataset_table(sub_df, header_color=hdr_col))
            story.append(Spacer(1, 0.08 * inch))
            self._add_image(story, f"{ds_key}/{ds_key}_model_comparison.png", f"{ds_name} — Model Performance Comparison (%).", max_h=2.7 * inch)
            self._add_image(story, f"{ds_key}/{ds_key}_train_vs_test_accuracy.png", f"{ds_name} — Train vs. Test Accuracy (Overfitting Analysis).", max_h=2.45 * inch)
            story.append(PageBreak())

        # ------------------------------------------------------------------
        # 9. CONFUSION MATRICES & FEATURE IMPORTANCE
        # ------------------------------------------------------------------
        story.append(Paragraph("9. Key Confusion Matrices &amp; Feature Importances", self.styles["h1"]))
        story.append(self._section_divider(self.LAVENDER))
        self._add_image(story, "network_intrusion/network_intrusion_cm_random_forest_100_trees.png", "Network Intrusion — Random Forest Confusion Matrix (FN=2,071, FP=1,022).", max_h=2.7 * inch)
        self._add_image(story, "phishing/phishing_cm_random_forest_100_trees.png", "Web Phishing — Random Forest Confusion Matrix (FN=41, FP=52).", max_h=2.7 * inch)
        self._add_image(story, "android_malware/android_malware_cm_random_forest_100_trees.png", "Android Malware — Random Forest Confusion Matrix (FN=26, FP=10).", max_h=2.7 * inch)
        story.append(PageBreak())
        self._add_image(story, "phishing/phishing_rf_feature_importance.png", "Web Phishing — Top 12 Features by Random Forest Importance.", max_h=2.9 * inch)
        self._add_image(story, "android_malware/android_malware_rf_feature_importance.png", "Android Malware — Top 12 Static Features by Random Forest Importance.", max_h=2.9 * inch)
        story.append(PageBreak())

        # ------------------------------------------------------------------
        # 10. OVERALL 12-EXPERIMENT BENCHMARK TABLE & VISUALS
        # ------------------------------------------------------------------
        story.append(Paragraph("10. Overall 12-Experiment Benchmark Table", self.styles["h1"]))
        story.append(self._section_divider(self.MINT))
        core_rows = [[
            Paragraph("Dataset", self.styles["tbl_hdr"]),
            Paragraph("Model", self.styles["tbl_hdr"]),
            Paragraph("Train%", self.styles["tbl_hdr_c"]),
            Paragraph("Test%", self.styles["tbl_hdr_c"]),
            Paragraph("Prec%", self.styles["tbl_hdr_c"]),
            Paragraph("Rec%", self.styles["tbl_hdr_c"]),
            Paragraph("F1%", self.styles["tbl_hdr_c"]),
            Paragraph("FN", self.styles["tbl_hdr_c"]),
        ]]
        for _, r in self.core_df.iterrows():
            core_rows.append([
                Paragraph(str(r["Dataset"]), self.styles["tbl_cell"]),
                Paragraph(str(r["Model"]), self.styles["tbl_cell"]),
                Paragraph(f"{r['Train_Accuracy']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Test_Accuracy']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Precision']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['Recall']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{r['F1_Score']*100:.2f}", self.styles["tbl_cell_c"]),
                Paragraph(f"{int(r['FN'])}", self.styles["tbl_cell_c"]),
            ])
        story.append(self._styled_table(core_rows, col_widths=[1.25 * inch, 1.85 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 0.55 * inch], header_color=self.LAVENDER))
        story.append(Spacer(1, 0.1 * inch))
        self._add_image(story, "overall_comparison/overall_12_experiments_comparison.png", "Overall 12-Experiment Accuracy & F1-Score Comparison.", max_h=2.7 * inch)
        self._add_image(story, "overall_comparison/overall_12_experiments_heatmap.png", "12-Experiment Summary Heatmap Matrix.", max_h=2.45 * inch)
        story.append(PageBreak())

        # ------------------------------------------------------------------
        # 11. COMPARATIVE ANALYSIS & 12. CONCLUSION & REFERENCES
        # ------------------------------------------------------------------
        story.append(Paragraph("11. Comparative Analysis &amp; Discussion", self.styles["h1"]))
        story.append(self._section_divider(self.PEACH))
        for ds_name, _, _ in ds_keys:
            ans = self.analyzer.analyze_dataset(ds_name)
            story.append(Paragraph(f"{ds_name} Findings", self.styles["h2"]))
            for bullet in [
                f"<b>Highest Accuracy:</b> {ans['highest_accuracy']} | <b>Highest F1:</b> {ans['highest_f1']}",
                f"<b>Highest Recall (Lowest FN):</b> {ans['highest_recall']} | <b>Highest Precision:</b> {ans['highest_precision']}",
                f"<b>Overfitting vs. Underfitting:</b> {ans['overfitting']} {ans['underfitting']}",
                f"<b>Scaling &amp; KNN k:</b> {ans['scaling_impact']}",
                f"<b>Decision Tree vs. Random Forest:</b> {ans['dt_vs_rf']}",
            ]:
                story.append(Paragraph(f"• {bullet}", self.styles["bullet"]))

        overall = self.analyzer.analyze_overall()
        story.append(Paragraph("Cross-Dataset Synthesis", self.styles["h2"]))
        for bullet in [
            f"<b>Easiest Dataset:</b> {overall['easiest_dataset']}",
            f"<b>Most Challenging Dataset:</b> {overall['hardest_dataset']}",
            f"<b>Best Overall Model:</b> {overall['best_overall_model']}",
            f"<b>Most Consistent Across Datasets:</b> {overall['most_consistent_model']}",
            "<b>Class Imbalance Impact:</b> In Network Intrusion (71.9% Benign / 28.1% Infilteration), unscaled Logistic Regression achieved 72.20% Accuracy but only 4.41% F1 (FN=3,296) — demonstrating the Accuracy Trap.",
            "<b>Dimensionality Impact:</b> Android Malware (215 binary features) caused unconstrained Decision Trees to reach 99.89% Train Accuracy, whereas Random Forest achieved 98.80% Test Accuracy and 98.37% F1.",
        ]:
            story.append(Paragraph(f"• {bullet}", self.styles["bullet"]))

        story.append(Paragraph("12. Limitations, Conclusion &amp; References", self.styles["h1"]))
        story.append(self._section_divider(self.MINT))
        story.append(Paragraph(
            "<b>Limitations:</b> (1) CSE-CIC-IDS2018 was stratified-sampled to 60,000 rows so KNN distance computations remain "
            "feasible on a student laptop while preserving exact class proportions. (2) Infilteration flows in the 01/03/2018 "
            "capture closely overlap benign traffic statistically. (3) Drebin Android Malware uses static manifest/API features only.",
            self.styles["body"],
        ))
        story.append(Paragraph(
            "<b>Conclusion:</b> Across 12 core experiments and ablation variants, Random Forest delivered the strongest overall "
            "generalization (95.93% Accuracy / 95.95% F1 on Web Phishing; 98.80% Accuracy / 98.37% F1 on Android Malware), "
            "StandardScaler dramatically improved Logistic Regression convergence and F1 (+32.54% F1 on Network Intrusion and "
            "+11.46% F1 on Web Phishing), and depth-limiting Decision Trees curbed overfitting.",
            self.styles["body"],
        ))
        story.append(Paragraph("References", self.styles["h2"]))
        for ref in [
            "1. Canadian Institute for Cybersecurity (CSE-CIC-IDS2018) — Kaggle: https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv",
            "2. Web Page Phishing Detection Dataset — Kaggle: https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset",
            "3. Android Malware Dataset for Machine Learning (Drebin) — Kaggle: https://www.kaggle.com/datasets/shashwatwork/android-malware-dataset-for-machine-learning",
            "4. Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12, pp. 2825-2830, 2011.",
            "5. Principles of Artificial Intelligence (PAI) Course Lecture Slides: Introduction, Evaluation Metrics, Decision Trees, KNN, and Python Classes.",
        ]:
            story.append(Paragraph(ref, self.styles["bullet"]))

        doc.build(story, onFirstPage=self._draw_pastel_page, onLaterPages=self._draw_pastel_page)
        print(f"PDF report generated: {self.report_path}")
        return self.report_path


# Backwards-compatible alias if imported by older scripts
DarkTechReportGenerator = PastelReportGenerator
