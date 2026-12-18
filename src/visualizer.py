"""
visualizer.py
-------------
Defines the centralized editable Pastel Color Configuration and the
Visualizer class for generating EDA charts, confusion matrices, training vs.
testing comparisons, feature importance plots, and multi-dataset summaries
on a pure white background at 300 DPI.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


# ==============================================================================
# CENTRALIZED PASTEL COLOR CONFIGURATION (EDIT HEX CODES HERE)
# Change any hex code below and re-run main.py / the notebook to update the
# color palette across ALL charts, heatmaps, and the PDF report.
# ==============================================================================
BACKGROUND_COLOR = "#FFFFFF"       # Pure white figure & axes background
CARD_ALT_COLOR = "#F8F7FC"         # Soft pastel-tinted white for table alternation
GRID_COLOR = "#EAEAEA"             # Very light grey for subtle gridlines
BORDER_COLOR = "#D6D6D6"           # Soft grey for bar edges & table borders
TEXT_COLOR = "#454545"             # Dark charcoal for main titles & labels
SECONDARY_TEXT_COLOR = "#777777"   # Muted charcoal for tick labels & captions

PINK = "#F4B8C5"                   # Pastel Pink
LAVENDER = "#CDBCF6"               # Soft Lavender
BABY_BLUE = "#B8DDF2"              # Baby Blue
MINT = "#BCE5D0"                   # Mint Green
YELLOW = "#F7E6A6"                 # Butter Yellow
PEACH = "#F6C6AD"                  # Peach

# Consistent model colors across ALL graphs, datasets, notebook, and report
MODEL_COLORS = {
    "Logistic Regression": PINK,
    "KNN": LAVENDER,
    "Decision Tree": BABY_BLUE,
    "Random Forest": MINT,
}

# Semantic chart roles linked directly to the pastel palette above
CLASS_SAFE_COLOR = BABY_BLUE
CLASS_THREAT_COLOR = PINK
TRAIN_BAR_COLOR = YELLOW
TEST_BAR_COLOR = BABY_BLUE
METRIC_COLORS = [PINK, LAVENDER, BABY_BLUE, MINT]
HEATMAP_LOW_COLOR = BACKGROUND_COLOR
HEATMAP_MID_COLOR = "#E7F3FB"
HEATMAP_HIGH_COLOR = BABY_BLUE
CORR_NEG_COLOR = PINK
CORR_MID_COLOR = BACKGROUND_COLOR
CORR_POS_COLOR = BABY_BLUE


class Visualizer:
    """
    Generates clean, soft pastel visualizations on a pure white background
    at 300 DPI using the centralized color constants above.
    """

    def __init__(self, dpi=300):
        """Initialize color attributes from centralized config and apply theme."""
        self.dpi = dpi

        # Expose centralized palette on the instance for convenience
        self.BG_MAIN = BACKGROUND_COLOR
        self.BG_AXES = BACKGROUND_COLOR
        self.GRID_COLOR = GRID_COLOR
        self.BORDER_COLOR = BORDER_COLOR
        self.TEXT_MAIN = TEXT_COLOR
        self.TEXT_MUTED = SECONDARY_TEXT_COLOR

        self.PINK = PINK
        self.LAVENDER = LAVENDER
        self.BABY_BLUE = BABY_BLUE
        self.MINT = MINT
        self.YELLOW = YELLOW
        self.PEACH = PEACH
        self.MODEL_COLORS = MODEL_COLORS

        self.cm_cmap = LinearSegmentedColormap.from_list(
            "pastel_cm", [HEATMAP_LOW_COLOR, HEATMAP_MID_COLOR, HEATMAP_HIGH_COLOR]
        )
        self.corr_cmap = LinearSegmentedColormap.from_list(
            "pastel_corr", [CORR_NEG_COLOR, CORR_MID_COLOR, CORR_POS_COLOR]
        )
        self.summary_cmap = LinearSegmentedColormap.from_list(
            "pastel_summary", [BACKGROUND_COLOR, BABY_BLUE, MINT]
        )
        self.apply_pastel_theme()

    def apply_pastel_theme(self):
        """Configure Matplotlib and Seaborn defaults for the white-background pastel theme."""
        plt.rcParams.update({
            "figure.facecolor": self.BG_MAIN,
            "axes.facecolor": self.BG_AXES,
            "savefig.facecolor": self.BG_MAIN,
            "savefig.edgecolor": self.BG_MAIN,
            "savefig.dpi": self.dpi,
            "text.color": self.TEXT_MAIN,
            "axes.labelcolor": self.TEXT_MAIN,
            "axes.titlecolor": self.TEXT_MAIN,
            "axes.edgecolor": self.BORDER_COLOR,
            "xtick.color": self.TEXT_MUTED,
            "ytick.color": self.TEXT_MUTED,
            "grid.color": self.GRID_COLOR,
            "grid.linestyle": "--",
            "grid.alpha": 0.85,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.facecolor": self.BG_MAIN,
            "legend.edgecolor": self.GRID_COLOR,
            "legend.labelcolor": self.TEXT_MAIN,
        })

    def style_axis(self, ax, title, xlabel="", ylabel="", grid_axis="y"):
        """Apply consistent white-background pastel styling to a Matplotlib axis."""
        ax.set_facecolor(self.BG_AXES)
        ax.set_title(title, color=self.TEXT_MAIN, fontweight="bold", pad=12)
        if xlabel:
            ax.set_xlabel(xlabel, color=self.TEXT_MAIN, labelpad=8)
        if ylabel:
            ax.set_ylabel(ylabel, color=self.TEXT_MAIN, labelpad=8)
        ax.tick_params(colors=self.TEXT_MUTED)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["bottom", "left"]:
            ax.spines[spine].set_color(self.BORDER_COLOR)
        if grid_axis:
            ax.grid(True, axis=grid_axis, color=self.GRID_COLOR, linestyle="--", alpha=0.85)
        ax.set_axisbelow(True)

    def _get_model_color(self, model_name):
        """Return the consistent pastel color assigned to a model family."""
        for family, color in self.MODEL_COLORS.items():
            if family.lower() in model_name.lower():
                return color
        return self.PEACH

    def _save_fig(self, fig, save_path):
        """Save figure at 300 DPI with pure white background and close it."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(
            save_path,
            dpi=self.dpi,
            bbox_inches="tight",
            facecolor=self.BG_MAIN,
            edgecolor=self.BG_MAIN,
        )
        plt.close(fig)

    def plot_class_distribution(self, y, class_names, dataset_title, save_path):
        """Plot target class counts and percentages."""
        series = pd.Series(y).value_counts().sort_index()
        labels = [class_names[i] if i < len(class_names) else str(i) for i in series.index]
        counts = series.values
        total = counts.sum()
        colors = (
            [CLASS_SAFE_COLOR, CLASS_THREAT_COLOR]
            if len(counts) == 2
            else [CLASS_SAFE_COLOR, self.LAVENDER, CLASS_THREAT_COLOR]
        )

        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        bars = ax.bar(
            labels,
            counts,
            color=colors[:len(labels)],
            width=0.52,
            edgecolor=self.BORDER_COLOR,
            linewidth=1.0,
        )
        self.style_axis(
            ax,
            title=f"{dataset_title} — Target Class Distribution",
            xlabel="Class Label",
            ylabel="Number of Samples",
            grid_axis="y",
        )
        ax.set_ylim(0, max(counts) * 1.18)

        for bar, count in zip(bars, counts):
            pct = (count / total) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(counts) * 0.02,
                f"{count:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                color=self.TEXT_MAIN,
                fontweight="bold",
                fontsize=10,
            )

        self._save_fig(fig, save_path)

    def plot_feature_distributions(self, df_features, y, feature_names, class_names, dataset_title, save_path):
        """
        Plot class-separated distributions for 4 representative features
        in a clean 2x2 pastel grid on a white background.
        """
        selected = feature_names[:4]
        n_plots = len(selected)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.patch.set_facecolor(self.BG_MAIN)
        axes = axes.flatten()

        y_arr = np.asarray(y)
        neg_label = class_names[0]
        pos_label = class_names[1]

        for idx, feat in enumerate(selected):
            ax = axes[idx]
            vals_neg = pd.to_numeric(df_features[feat], errors="coerce").replace([np.inf, -np.inf], np.nan)
            vals_0 = vals_neg[y_arr == 0].dropna()
            vals_1 = vals_neg[y_arr == 1].dropna()

            unique_vals = set(vals_neg.dropna().unique())
            if unique_vals.issubset({0, 1, 0.0, 1.0}):
                rates = [vals_0.mean() * 100, vals_1.mean() * 100]
                bars = ax.bar(
                    [neg_label, pos_label],
                    rates,
                    color=[CLASS_SAFE_COLOR, CLASS_THREAT_COLOR],
                    edgecolor=self.BORDER_COLOR,
                    linewidth=0.9,
                    width=0.5,
                )
                self.style_axis(ax, title=feat, xlabel="Class", ylabel="Presence Rate (%)", grid_axis="y")
                ax.set_ylim(0, 115)
                for b, r in zip(bars, rates):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        b.get_height() + 2.5,
                        f"{r:.1f}%",
                        ha="center",
                        va="bottom",
                        color=self.TEXT_MAIN,
                        fontweight="bold",
                        fontsize=9,
                    )
            else:
                combined = pd.concat([vals_0, vals_1])
                low, high = combined.quantile(0.01), combined.quantile(0.99)
                v0_clip = vals_0.clip(low, high)
                v1_clip = vals_1.clip(low, high)

                ax.hist(
                    v0_clip,
                    bins=25,
                    density=True,
                    alpha=0.72,
                    color=CLASS_SAFE_COLOR,
                    label=neg_label,
                    edgecolor=self.BORDER_COLOR,
                )
                ax.hist(
                    v1_clip,
                    bins=25,
                    density=True,
                    alpha=0.68,
                    color=CLASS_THREAT_COLOR,
                    label=pos_label,
                    edgecolor=self.BORDER_COLOR,
                )
                self.style_axis(ax, title=feat, xlabel="Value (1st-99th pct)", ylabel="Density", grid_axis="y")
                ax.legend(framealpha=0.95, fontsize=8.5)

        for j in range(n_plots, 4):
            axes[j].set_visible(False)

        fig.suptitle(
            f"{dataset_title} — Key Feature Distributions by Class",
            color=self.TEXT_MAIN,
            fontsize=14,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        self._save_fig(fig, save_path)

    def plot_correlation_heatmap(self, df_features, selected_features, dataset_title, save_path):
        """Plot correlation heatmap for selected meaningful numerical features."""
        clean_df = (
            df_features[selected_features]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        corr = clean_df.corr()

        fig, ax = plt.subplots(figsize=(10.5, 8.5))
        sns.heatmap(
            corr,
            ax=ax,
            cmap=self.corr_cmap,
            vmin=-1,
            vmax=1,
            center=0,
            annot=True,
            fmt=".2f",
            annot_kws={"size": 8, "color": self.TEXT_MAIN},
            linewidths=0.8,
            linecolor=self.BG_MAIN,
            cbar_kws={"shrink": 0.85},
        )
        ax.set_title(
            f"{dataset_title} — Feature Correlation Heatmap (Top {len(selected_features)} Features)",
            color=self.TEXT_MAIN,
            fontweight="bold",
            pad=14,
        )
        ax.tick_params(axis="x", rotation=35, colors=self.TEXT_MUTED, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, colors=self.TEXT_MUTED, labelsize=8.5)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(colors=self.TEXT_MUTED)
        cbar.outline.set_edgecolor(self.BORDER_COLOR)
        self._save_fig(fig, save_path)

    def plot_confusion_matrix(self, cm, class_names, model_name, dataset_title, save_path):
        """Plot a styled 2x2 confusion matrix with counts, percentages, and TN/FP/FN/TP tags."""
        cm_arr = np.asarray(cm)
        total = cm_arr.sum()
        cell_tags = [["TN", "FP"], ["FN", "TP"]]
        annot = np.empty_like(cm_arr, dtype=object)
        for i in range(cm_arr.shape[0]):
            for j in range(cm_arr.shape[1]):
                pct = (cm_arr[i, j] / total) * 100 if total > 0 else 0
                tag = cell_tags[i][j] if cm_arr.shape == (2, 2) else ""
                annot[i, j] = f"{tag}\n{cm_arr[i, j]:,}\n({pct:.1f}%)"

        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        sns.heatmap(
            cm_arr,
            ax=ax,
            annot=annot,
            fmt="",
            cmap=self.cm_cmap,
            cbar=True,
            linewidths=1.5,
            linecolor=self.BORDER_COLOR,
            xticklabels=[f"Pred: {c}" for c in class_names],
            yticklabels=[f"Actual: {c}" for c in class_names],
            annot_kws={"size": 11, "weight": "bold", "color": self.TEXT_MAIN},
        )
        ax.set_title(
            f"{dataset_title}\nConfusion Matrix — {model_name}",
            color=self.TEXT_MAIN,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Predicted Label", color=self.TEXT_MAIN, labelpad=8)
        ax.set_ylabel("True Label", color=self.TEXT_MAIN, labelpad=8)
        ax.tick_params(colors=self.TEXT_MAIN, labelsize=9.5)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(colors=self.TEXT_MUTED)
        cbar.outline.set_edgecolor(self.BORDER_COLOR)
        self._save_fig(fig, save_path)

    def plot_model_comparison(self, results_df, dataset_title, save_path):
        """Plot grouped bar chart of Accuracy, Precision, Recall, and F1-score for a dataset."""
        metrics = ["Test_Accuracy", "Precision", "Recall", "F1_Score"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
        models = results_df["Model"].tolist()

        x = np.arange(len(models))
        width = 0.19

        fig, ax = plt.subplots(figsize=(12, 6))
        for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, METRIC_COLORS)):
            offset = (i - 1.5) * width
            vals = results_df[metric].values * 100
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=label,
                color=color,
                edgecolor=self.BORDER_COLOR,
                linewidth=0.8,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    color=self.TEXT_MAIN,
                    fontsize=7.5,
                    rotation=90,
                )

        self.style_axis(
            ax,
            title=f"{dataset_title} — Model Performance Comparison (%)",
            xlabel="Model Variant",
            ylabel="Score (%)",
            grid_axis="y",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=22, ha="right", color=self.TEXT_MAIN, fontsize=9)
        ax.set_ylim(0, 122)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=4,
            framealpha=0.95,
            fontsize=9,
        )
        self._save_fig(fig, save_path)

    def plot_train_vs_test_accuracy(self, results_df, dataset_title, save_path):
        """Compare Training vs. Testing accuracy to highlight overfitting."""
        models = results_df["Model"].tolist()
        train_acc = results_df["Train_Accuracy"].values * 100
        test_acc = results_df["Test_Accuracy"].values * 100
        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(11.5, 5.5))
        b1 = ax.bar(
            x - width / 2,
            train_acc,
            width,
            label="Train Accuracy (%)",
            color=TRAIN_BAR_COLOR,
            edgecolor=self.BORDER_COLOR,
            linewidth=0.8,
        )
        b2 = ax.bar(
            x + width / 2,
            test_acc,
            width,
            label="Test Accuracy (%)",
            color=TEST_BAR_COLOR,
            edgecolor=self.BORDER_COLOR,
            linewidth=0.8,
        )

        for bars in [b1, b2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.6,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    color=self.TEXT_MAIN,
                    fontsize=8,
                )

        self.style_axis(
            ax,
            title=f"{dataset_title} — Training vs. Testing Accuracy (Overfitting Check)",
            xlabel="Model Variant",
            ylabel="Accuracy (%)",
            grid_axis="y",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=22, ha="right", color=self.TEXT_MAIN, fontsize=9)
        ax.set_ylim(0, 118)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, framealpha=0.95)
        self._save_fig(fig, save_path)

    def plot_feature_importance(self, feature_names, importances, model_name, dataset_title, save_path, top_n=12):
        """Plot top_n most important features for tree-based models."""
        imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(top_n)
        imp_sorted = imp_series.sort_values(ascending=True)
        bar_color = self._get_model_color(model_name)

        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        bars = ax.barh(
            imp_sorted.index,
            imp_sorted.values,
            color=bar_color,
            edgecolor=self.BORDER_COLOR,
            linewidth=0.8,
            height=0.65,
        )
        self.style_axis(
            ax,
            title=f"{dataset_title} — Top {len(imp_sorted)} Features ({model_name})",
            xlabel="Importance Score",
            ylabel="Feature",
            grid_axis="x",
        )
        ax.tick_params(axis="y", colors=self.TEXT_MAIN, labelsize=9)
        max_val = imp_sorted.max() if len(imp_sorted) > 0 else 1.0
        ax.set_xlim(0, max_val * 1.18)

        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + max_val * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}",
                va="center",
                ha="left",
                color=self.TEXT_MAIN,
                fontsize=8.5,
            )

        self._save_fig(fig, save_path)

    def plot_overall_comparison(self, core_df, save_path):
        """Plot 12-experiment comparison across the 3 datasets and 4 primary models."""
        datasets = core_df["Dataset"].unique().tolist()
        model_families = ["Logistic Regression", "KNN", "Decision Tree", "Random Forest"]

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
        x = np.arange(len(datasets))
        width = 0.19

        for ax, metric, title in [
            (axes[0], "Test_Accuracy", "Test Accuracy (%) Across Datasets"),
            (axes[1], "F1_Score", "Threat-Class F1-Score (%) Across Datasets"),
        ]:
            for idx, family in enumerate(model_families):
                vals = []
                for ds in datasets:
                    sub = core_df[(core_df["Dataset"] == ds) & (core_df["Model_Family"] == family)]
                    vals.append(float(sub[metric].iloc[0]) * 100 if len(sub) > 0 else 0.0)
                offset = (idx - 1.5) * width
                bars = ax.bar(
                    x + offset,
                    vals,
                    width,
                    label=family,
                    color=self.MODEL_COLORS[family],
                    edgecolor=self.BORDER_COLOR,
                    linewidth=0.8,
                )
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.8,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        color=self.TEXT_MAIN,
                        fontsize=8,
                        rotation=90,
                    )

            self.style_axis(ax, title=title, xlabel="Dataset", ylabel="Score (%)", grid_axis="y")
            ax.set_xticks(x)
            ax.set_xticklabels(datasets, color=self.TEXT_MAIN, fontsize=9.5)
            ax.set_ylim(0, 124)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.5, framealpha=0.95)

        fig.suptitle(
            "Overall Comparative Benchmark — 4 Models x 3 Cybersecurity Datasets (12 Experiments)",
            color=self.TEXT_MAIN,
            fontsize=14,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        self._save_fig(fig, save_path)

    def plot_overall_heatmap(self, core_df, save_path):
        """Plot side-by-side heatmaps of Test Accuracy and F1-Score across the 12 core experiments."""
        pivot_acc = core_df.pivot(index="Dataset", columns="Model_Family", values="Test_Accuracy") * 100
        pivot_f1 = core_df.pivot(index="Dataset", columns="Model_Family", values="F1_Score") * 100
        cols_order = ["Logistic Regression", "KNN", "Decision Tree", "Random Forest"]
        pivot_acc = pivot_acc[cols_order]
        pivot_f1 = pivot_f1[cols_order]

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        for ax, df_piv, title in [
            (axes[0], pivot_acc, "Test Accuracy (%) Matrix"),
            (axes[1], pivot_f1, "Threat-Class F1-Score (%) Matrix"),
        ]:
            sns.heatmap(
                df_piv,
                ax=ax,
                annot=True,
                fmt=".2f",
                cmap=self.summary_cmap,
                vmin=35,
                vmax=100,
                linewidths=1.2,
                linecolor=self.BG_MAIN,
                annot_kws={"size": 10.5, "weight": "bold", "color": self.TEXT_MAIN},
            )
            ax.set_title(title, color=self.TEXT_MAIN, fontweight="bold", pad=12)
            ax.set_xlabel("Model Family", color=self.TEXT_MAIN)
            ax.set_ylabel("Dataset", color=self.TEXT_MAIN)
            ax.tick_params(axis="x", rotation=18, colors=self.TEXT_MAIN, labelsize=9)
            ax.tick_params(axis="y", rotation=0, colors=self.TEXT_MAIN, labelsize=9.5)
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(colors=self.TEXT_MUTED)
            cbar.outline.set_edgecolor(self.BORDER_COLOR)

        fig.suptitle(
            "12-Experiment Summary Heatmap (Accuracy & F1-Score)",
            color=self.TEXT_MAIN,
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        self._save_fig(fig, save_path)
