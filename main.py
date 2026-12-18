"""
main.py
-------
Main execution script for the PAI Semester Project:
Multi-Model Classification & Comparative Analysis across three real-world
cybersecurity datasets (Network Intrusion, Web Phishing, Android Malware).
"""

import os
import json
import numpy as np
import pandas as pd

from src.dataset_manager import DataSetManager
from src.visualizer import Visualizer
from src.model_benchmark import ModelBenchmark
from src.analysis import ComparativeAnalyzer
from src.report_generator import PastelReportGenerator


def select_meaningful_features(df_features, y, top_n=10):
    """
    Select top_n non-constant numerical features that correlate most strongly
    with the binary target y for readable EDA visualizations.
    """
    y_series = pd.Series(y, index=df_features.index)
    scores = {}
    for col in df_features.columns:
        series = pd.to_numeric(df_features[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if series.nunique(dropna=True) <= 1:
            continue
        valid = series.notna()
        if valid.sum() < 10:
            continue
        vals = series[valid].astype(float)
        if vals.std() == 0 or not np.isfinite(vals.std()):
            continue
        corr = abs(vals.corr(y_series[valid].astype(float)))
        if pd.notna(corr):
            scores[col] = corr

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [name for name, _ in ranked[:top_n]]


def run_project():
    """Run the complete end-to-end ML pipeline across all three datasets."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    outputs_dir = os.path.join(base_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    dataset_configs = [
        {
            "key": "network_intrusion",
            "name": "Network Intrusion",
            "file_path": os.path.join(base_dir, "datasets", "network_intrusion", "network_intrusion.csv"),
            "target_column": "Label",
            "drop_columns": ["Timestamp"],
            "positive_label": "Infilteration",
            "sample_size": 60000,  # Stratified sample of 331,100 rows for laptop KNN tractability
        },
        {
            "key": "phishing",
            "name": "Web Phishing",
            "file_path": os.path.join(base_dir, "datasets", "phishing", "dataset_phishing.csv"),
            "target_column": "status",
            "drop_columns": ["url"],
            "positive_label": "phishing",
            "sample_size": None,
        },
        {
            "key": "android_malware",
            "name": "Android Malware",
            "file_path": os.path.join(base_dir, "datasets", "android_malware", "android_malware.csv"),
            "target_column": "class",
            "drop_columns": [],
            "positive_label": "S",
            "sample_size": None,
        },
    ]

    visualizer = Visualizer(dpi=300)
    all_results_list = []
    core_results_list = []
    eda_summaries = {}
    top_features_by_ds = {}

    for cfg in dataset_configs:
        ds_out = os.path.join(outputs_dir, cfg["key"])
        os.makedirs(ds_out, exist_ok=True)

        # 1. Load, Inspect, Split, and Preprocess (no data leakage)
        manager = DataSetManager(
            dataset_name=cfg["name"],
            file_path=cfg["file_path"],
            target_column=cfg["target_column"],
            drop_columns=cfg["drop_columns"],
            positive_label=cfg["positive_label"],
            sample_size=cfg["sample_size"],
            test_size=0.2,
            random_state=42,
        )
        eda_summary = manager.run_full_pipeline()
        eda_summaries[cfg["name"]] = eda_summary

        # 2. Generate EDA Visualizations (at least 3 per dataset)
        meaningful_10 = select_meaningful_features(manager.X, manager.y, top_n=10)
        meaningful_4 = meaningful_10[:4]

        visualizer.plot_class_distribution(
            manager.y,
            manager.class_names,
            cfg["name"],
            os.path.join(ds_out, f"{cfg['key']}_class_distribution.png"),
        )
        visualizer.plot_feature_distributions(
            manager.X,
            manager.y,
            meaningful_4,
            manager.class_names,
            cfg["name"],
            os.path.join(ds_out, f"{cfg['key']}_feature_distributions.png"),
        )
        visualizer.plot_correlation_heatmap(
            manager.X,
            meaningful_10,
            cfg["name"],
            os.path.join(ds_out, f"{cfg['key']}_correlation_heatmap.png"),
        )

        # 3. Train & Evaluate All Required Models & Variants
        benchmark = ModelBenchmark(
            dataset_name=cfg["name"],
            feature_names=manager.feature_names,
            class_names=manager.class_names,
            random_state=42,
        )
        full_df = benchmark.run_all(manager)
        core_df = benchmark.get_primary_results_dataframe()

        all_results_list.append(full_df)
        core_results_list.append(core_df)

        # Save per-dataset CSV tables
        full_df.to_csv(os.path.join(ds_out, f"{cfg['key']}_all_models_results.csv"), index=False)
        core_df.to_csv(os.path.join(ds_out, f"{cfg['key']}_core_4_models_results.csv"), index=False)

        # 4. Generate Diagnostic Plots (Confusion Matrices, Comparisons, Feature Importance)
        for model_name, cm in benchmark.confusion_matrices.items():
            safe_name = (
                model_name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("=", "")
                .replace(",", "")
            )
            visualizer.plot_confusion_matrix(
                cm,
                manager.class_names,
                model_name,
                cfg["name"],
                os.path.join(ds_out, f"{cfg['key']}_cm_{safe_name}.png"),
            )

        visualizer.plot_model_comparison(
            full_df,
            cfg["name"],
            os.path.join(ds_out, f"{cfg['key']}_model_comparison.png"),
        )
        visualizer.plot_train_vs_test_accuracy(
            full_df,
            cfg["name"],
            os.path.join(ds_out, f"{cfg['key']}_train_vs_test_accuracy.png"),
        )

        # Feature importances from Random Forest and Decision Tree (depth=10)
        rf_name = "Random Forest (100 trees)"
        dt_name = "Decision Tree (depth=10)"
        rf_top = benchmark.get_top_features(rf_name, top_n=12)
        dt_top = benchmark.get_top_features(dt_name, top_n=12)
        top_features_by_ds[cfg["name"]] = rf_top

        if not rf_top.empty:
            visualizer.plot_feature_importance(
                manager.feature_names,
                benchmark.feature_importances[rf_name],
                rf_name,
                cfg["name"],
                os.path.join(ds_out, f"{cfg['key']}_rf_feature_importance.png"),
                top_n=12,
            )
        if not dt_top.empty:
            visualizer.plot_feature_importance(
                manager.feature_names,
                benchmark.feature_importances[dt_name],
                dt_name,
                cfg["name"],
                os.path.join(ds_out, f"{cfg['key']}_dt_feature_importance.png"),
                top_n=12,
            )

    # 5. Overall Cross-Dataset Aggregation & Comparison (12 Core Experiments)
    overall_out = os.path.join(outputs_dir, "overall_comparison")
    os.makedirs(overall_out, exist_ok=True)

    all_results_df = pd.concat(all_results_list, ignore_index=True)
    core_results_df = pd.concat(core_results_list, ignore_index=True)

    all_results_df.to_csv(os.path.join(overall_out, "overall_all_variants_results.csv"), index=False)
    core_results_df.to_csv(os.path.join(overall_out, "overall_12_experiments_results.csv"), index=False)

    visualizer.plot_overall_comparison(
        core_results_df,
        os.path.join(overall_out, "overall_12_experiments_comparison.png"),
    )
    visualizer.plot_overall_heatmap(
        core_results_df,
        os.path.join(overall_out, "overall_12_experiments_heatmap.png"),
    )

    # 6. Comparative Analysis
    analyzer = ComparativeAnalyzer(
        all_results_df,
        core_results_df,
        eda_summaries,
        top_features_by_ds,
    )
    analysis_md = analyzer.generate_markdown_summary()
    with open(os.path.join(overall_out, "comparative_analysis.md"), "w", encoding="utf-8") as f:
        f.write(analysis_md)

    # Save structured JSON metadata (for report builder & verification)
    serializable_eda = {}
    for ds_name, summary in eda_summaries.items():
        serializable_eda[ds_name] = {
            "raw_shape": list(summary["raw_shape"]),
            "active_shape": list(summary["active_shape"]),
            "repeated_header_rows_removed": summary["repeated_header_rows_removed"],
            "question_marks_replaced": summary["question_marks_replaced"],
            "sampled": summary["sampled"],
            "missing_total": summary["missing_total"],
            "inf_total": summary["inf_total"],
            "duplicate_count": summary["duplicate_count"],
            "constant_cols_count": len(summary["constant_cols"]),
            "n_features": summary["n_features"],
            "class_counts": summary["class_counts"],
            "class_pct": summary["class_pct"],
            "class_names": summary["class_names"],
        }
    with open(os.path.join(overall_out, "eda_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(serializable_eda, f, indent=2)

    # 7. Generate Pastel Pure-White PDF Project Report
    report_gen = PastelReportGenerator(
        project_dir=base_dir,
        eda_summaries=eda_summaries,
        all_df=all_results_df,
        core_df=core_results_df,
        analyzer=analyzer,
    )
    report_gen.build_pdf()

    print("\n" + "=" * 72)
    print("ALL 12 CORE EXPERIMENTS + SUB-VARIANTS COMPLETED SUCCESSFULLY")
    print("=" * 72)
    print(core_results_df[["Dataset", "Model", "Train_Accuracy", "Test_Accuracy", "Precision", "Recall", "F1_Score", "FN"]])


if __name__ == "__main__":
    run_project()
