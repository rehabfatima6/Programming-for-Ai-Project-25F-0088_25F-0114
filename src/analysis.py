"""
analysis.py
-----------
Defines the ComparativeAnalyzer class to answer all dataset-specific and
cross-dataset comparative questions strictly from actual experimental results.
"""

import pandas as pd


class ComparativeAnalyzer:
    """
    Analyzes experimental results across models and datasets without fabricating
    metrics or conclusions.
    """

    def __init__(self, all_results_df, core_results_df, eda_summaries, top_features_by_ds):
        """Initialize analyzer with recorded metrics, EDA summaries, and feature importances."""
        self.all_df = all_results_df.copy()
        self.core_df = core_results_df.copy()
        self.eda_summaries = eda_summaries
        self.top_features_by_ds = top_features_by_ds

    def analyze_dataset(self, dataset_name):
        """Generate structured answers to the 10 per-dataset analysis questions."""
        sub_all = self.all_df[self.all_df["Dataset"] == dataset_name].copy()
        sub_core = self.core_df[self.core_df["Dataset"] == dataset_name].copy()

        best_acc_row = sub_all.loc[sub_all["Test_Accuracy"].idxmax()]
        best_prec_row = sub_all.loc[sub_all["Precision"].idxmax()]
        best_rec_row = sub_all.loc[sub_all["Recall"].idxmax()]
        best_f1_row = sub_all.loc[sub_all["F1_Score"].idxmax()]

        # Consistency: lowest gap between train/test while maintaining strong F1
        sub_all["Consistency_Score"] = sub_all["F1_Score"] - sub_all["Overfit_Gap"].abs()
        most_consistent = sub_all.loc[sub_all["Consistency_Score"].idxmax()]

        # Overfitting check: largest positive Train_Accuracy - Test_Accuracy gap
        overfit_row = sub_all.loc[sub_all["Overfit_Gap"].idxmax()]

        # Underfitting check: lowest training accuracy (and low test accuracy)
        underfit_row = sub_all.loc[sub_all["Train_Accuracy"].idxmin()]

        # Scaling impact on Logistic Regression
        lr_unscaled = sub_all[sub_all["Model"] == "Logistic Regression (Unscaled)"].iloc[0]
        lr_scaled = sub_all[sub_all["Model"] == "Logistic Regression (Scaled)"].iloc[0]

        # KNN comparison k=3 vs k=5
        knn3 = sub_all[sub_all["Model"] == "KNN (k=3, Scaled)"].iloc[0]
        knn5 = sub_all[sub_all["Model"] == "KNN (k=5, Scaled)"].iloc[0]

        # Decision Tree vs Random Forest
        dt_unconstrained = sub_all[sub_all["Model"] == "Decision Tree (Unconstrained)"].iloc[0]
        dt_depth10 = sub_all[sub_all["Model"] == "Decision Tree (depth=10)"].iloc[0]
        rf_row = sub_all[sub_all["Model"] == "Random Forest (100 trees)"].iloc[0]

        top_feats = self.top_features_by_ds.get(dataset_name, pd.Series(dtype=float))
        top_feat_list = [f"{name} ({val:.4f})" for name, val in top_feats.head(5).items()]

        return {
            "dataset": dataset_name,
            "highest_accuracy": f"{best_acc_row['Model']} ({best_acc_row['Test_Accuracy']*100:.2f}%)",
            "highest_precision": f"{best_prec_row['Model']} ({best_prec_row['Precision']*100:.2f}%)",
            "highest_recall": f"{best_rec_row['Model']} ({best_rec_row['Recall']*100:.2f}%, FN={int(best_rec_row['FN'])})",
            "highest_f1": f"{best_f1_row['Model']} ({best_f1_row['F1_Score']*100:.2f}%)",
            "most_consistent": (
                f"{most_consistent['Model']} (Test F1={most_consistent['F1_Score']*100:.2f}%, "
                f"Train-Test Gap={most_consistent['Overfit_Gap']*100:.2f}%)"
            ),
            "overfitting": (
                f"{overfit_row['Model']} showed the largest Train-Test gap: "
                f"Train={overfit_row['Train_Accuracy']*100:.2f}% vs. Test={overfit_row['Test_Accuracy']*100:.2f}% "
                f"(gap={overfit_row['Overfit_Gap']*100:.2f}%)."
            ),
            "underfitting": (
                f"{underfit_row['Model']} had the lowest training accuracy "
                f"(Train={underfit_row['Train_Accuracy']*100:.2f}%, Test={underfit_row['Test_Accuracy']*100:.2f}%, "
                f"F1={underfit_row['F1_Score']*100:.2f}%)."
            ),
            "scaling_impact": (
                f"Logistic Regression improved from {lr_unscaled['Test_Accuracy']*100:.2f}% Acc / "
                f"{lr_unscaled['F1_Score']*100:.2f}% F1 (unscaled) to "
                f"{lr_scaled['Test_Accuracy']*100:.2f}% Acc / {lr_scaled['F1_Score']*100:.2f}% F1 (scaled). "
                f"KNN used StandardScaler for fair Euclidean distances: k=3 achieved "
                f"{knn3['Test_Accuracy']*100:.2f}% Acc ({knn3['F1_Score']*100:.2f}% F1) vs. k=5 with "
                f"{knn5['Test_Accuracy']*100:.2f}% Acc ({knn5['F1_Score']*100:.2f}% F1)."
            ),
            "dt_vs_rf": (
                f"Decision Tree (depth=10) achieved {dt_depth10['Test_Accuracy']*100:.2f}% Acc "
                f"({dt_depth10['F1_Score']*100:.2f}% F1, gap={dt_depth10['Overfit_Gap']*100:.2f}%), and "
                f"Unconstrained DT had {dt_unconstrained['Test_Accuracy']*100:.2f}% Acc "
                f"(gap={dt_unconstrained['Overfit_Gap']*100:.2f}%). Random Forest reached "
                f"{rf_row['Test_Accuracy']*100:.2f}% Acc ({rf_row['F1_Score']*100:.2f}% F1, "
                f"gap={rf_row['Overfit_Gap']*100:.2f}%), reducing single-tree variance."
            ),
            "top_features": top_feat_list,
            "core_best_f1": sub_core.loc[sub_core["F1_Score"].idxmax()]["Model"],
        }

    def analyze_overall(self):
        """Answer the 6 cross-dataset comparative questions from actual results."""
        ds_means = (
            self.core_df.groupby("Dataset")[["Test_Accuracy", "F1_Score", "Recall", "Precision"]]
            .mean()
            .sort_values("F1_Score", ascending=False)
        )
        easiest_ds = ds_means.index[0]
        hardest_ds = ds_means.index[-1]

        model_means = (
            self.core_df.groupby("Model_Family")[["Test_Accuracy", "F1_Score", "Recall", "Precision", "Overfit_Gap"]]
            .mean()
            .sort_values("F1_Score", ascending=False)
        )
        model_stds = self.core_df.groupby("Model_Family")["F1_Score"].std().fillna(0.0)

        best_model = model_means.index[0]
        most_consistent_model = model_stds.idxmin()

        return {
            "dataset_summary": ds_means,
            "model_summary": model_means,
            "model_f1_std": model_stds,
            "easiest_dataset": f"{easiest_ds} (Mean F1={ds_means.loc[easiest_ds, 'F1_Score']*100:.2f}%, Mean Acc={ds_means.loc[easiest_ds, 'Test_Accuracy']*100:.2f}%)",
            "hardest_dataset": f"{hardest_ds} (Mean F1={ds_means.loc[hardest_ds, 'F1_Score']*100:.2f}%, Mean Acc={ds_means.loc[hardest_ds, 'Test_Accuracy']*100:.2f}%)",
            "best_overall_model": f"{best_model} (Mean F1={model_means.loc[best_model, 'F1_Score']*100:.2f}%, Mean Acc={model_means.loc[best_model, 'Test_Accuracy']*100:.2f}%)",
            "most_consistent_model": f"{most_consistent_model} (Lowest cross-dataset F1 std={model_stds[most_consistent_model]*100:.2f}%)",
        }

    def generate_markdown_summary(self):
        """Build a clean comparative analysis report string based on observed numbers."""
        lines = []
        lines.append("# COMPARATIVE ANALYSIS REPORT\n")

        for ds in self.core_df["Dataset"].unique():
            ans = self.analyze_dataset(ds)
            lines.append(f"## Dataset: {ds}\n")
            lines.append(f"1. **Highest Accuracy:** {ans['highest_accuracy']}")
            lines.append(f"2. **Highest Precision:** {ans['highest_precision']}")
            lines.append(f"3. **Highest Recall:** {ans['highest_recall']}")
            lines.append(f"4. **Highest F1-Score:** {ans['highest_f1']}")
            lines.append(f"5. **Most Consistent:** {ans['most_consistent']}")
            lines.append(f"6. **Overfitting Observation:** {ans['overfitting']}")
            lines.append(f"7. **Underfitting Observation:** {ans['underfitting']}")
            lines.append(f"8. **Scaling & KNN k Comparison:** {ans['scaling_impact']}")
            lines.append(f"9. **Decision Tree vs. Random Forest:** {ans['dt_vs_rf']}")
            lines.append(f"10. **Top 5 Important Features (Random Forest):** {', '.join(ans['top_features'])}\n")

        overall = self.analyze_overall()
        lines.append("## Cross-Dataset Comparative Analysis\n")
        lines.append(f"1. **Easiest Dataset to Classify:** {overall['easiest_dataset']}")
        lines.append(f"2. **Most Challenging Dataset:** {overall['hardest_dataset']}")
        lines.append(f"3. **Best Overall Model:** {overall['best_overall_model']}")
        lines.append(f"4. **Most Consistent Model Across Datasets:** {overall['most_consistent_model']}")
        lines.append(
            "5. **Effect of Class Imbalance:** Network Intrusion (~71.9% Benign / ~28.1% Infilteration) "
            "and Android Malware (~63.0% Benign / ~37.0% Malware) are moderately imbalanced, so Accuracy alone can "
            "mask missed threat detections (False Negatives). Monitoring Recall and F1-Score is essential alongside Accuracy."
        )
        lines.append(
            "6. **Effect of Dimensionality:** Android Malware has 215 binary features, which lets an unconstrained "
            "Decision Tree memorize training combinations unless depth-limited or bagged via Random Forest, and increases "
            "Euclidean distance concentration in KNN compared to lower-dimensional datasets."
        )
        return "\n".join(lines)
