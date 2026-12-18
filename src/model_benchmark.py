"""
model_benchmark.py
------------------
Defines the ModelBenchmark class to initialize, train, predict, and evaluate
all four required classification algorithms (plus required comparisons:
scaled vs. unscaled Logistic Regression, k=3 vs. k=5 KNN, and multiple
Decision Tree depths) in a unified OOP workflow.
"""

import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


class ModelBenchmark:
    """
    Trains and evaluates Logistic Regression, KNN, Decision Tree, and
    Random Forest classifiers on a single preprocessed dataset.
    """

    def __init__(self, dataset_name, feature_names, class_names, random_state=42):
        """Initialize model specifications and storage containers."""
        self.dataset_name = dataset_name
        self.feature_names = feature_names
        self.class_names = class_names
        self.random_state = random_state

        self.models = {}
        self.results = []
        self.confusion_matrices = {}
        self.feature_importances = {}

    def build_model_suite(self):
        """
        Create the dictionary of model configurations to evaluate.
        Each entry defines: model object, model family, whether scaled data
        is required, and whether it represents the primary variant for that family.
        """
        suite = {
            "Logistic Regression (Unscaled)": {
                "estimator": LogisticRegression(max_iter=1000, random_state=self.random_state),
                "family": "Logistic Regression",
                "use_scaled": False,
                "is_primary": False,
            },
            "Logistic Regression (Scaled)": {
                "estimator": LogisticRegression(max_iter=1000, random_state=self.random_state),
                "family": "Logistic Regression",
                "use_scaled": True,
                "is_primary": True,
            },
            "KNN (k=3, Scaled)": {
                "estimator": KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
                "family": "KNN",
                "use_scaled": True,
                "is_primary": False,
            },
            "KNN (k=5, Scaled)": {
                "estimator": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
                "family": "KNN",
                "use_scaled": True,
                "is_primary": True,
            },
            "Decision Tree (depth=5)": {
                "estimator": DecisionTreeClassifier(max_depth=5, random_state=self.random_state),
                "family": "Decision Tree",
                "use_scaled": False,
                "is_primary": False,
            },
            "Decision Tree (depth=10)": {
                "estimator": DecisionTreeClassifier(max_depth=10, random_state=self.random_state),
                "family": "Decision Tree",
                "use_scaled": False,
                "is_primary": True,
            },
            "Decision Tree (Unconstrained)": {
                "estimator": DecisionTreeClassifier(max_depth=None, random_state=self.random_state),
                "family": "Decision Tree",
                "use_scaled": False,
                "is_primary": False,
            },
            "Random Forest (100 trees)": {
                "estimator": RandomForestClassifier(
                    n_estimators=100, random_state=self.random_state, n_jobs=-1
                ),
                "family": "Random Forest",
                "use_scaled": False,
                "is_primary": True,
            },
        }
        return suite

    def evaluate_single_model(self, model_name, spec, X_tr, X_te, y_train, y_test):
        """Train one estimator, generate predictions, and compute all metrics."""
        estimator = spec["estimator"]
        start_time = time.time()
        estimator.fit(X_tr, y_train)
        train_time = time.time() - start_time

        y_train_pred = estimator.predict(X_tr)
        y_test_pred = estimator.predict(X_te)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        # Positive class (1 = Malicious / Phishing / Malware) metrics
        precision_pos = precision_score(y_test, y_test_pred, pos_label=1, zero_division=0)
        recall_pos = recall_score(y_test, y_test_pred, pos_label=1, zero_division=0)
        f1_pos = f1_score(y_test, y_test_pred, pos_label=1, zero_division=0)

        # Weighted and macro averages
        weighted_f1 = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)
        macro_f1 = f1_score(y_test, y_test_pred, average="macro", zero_division=0)

        # Confusion matrix values: [[TN, FP], [FN, TP]]
        cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        self.models[model_name] = estimator
        self.confusion_matrices[model_name] = cm

        if hasattr(estimator, "feature_importances_"):
            self.feature_importances[model_name] = estimator.feature_importances_

        record = {
            "Dataset": self.dataset_name,
            "Model": model_name,
            "Model_Family": spec["family"],
            "Scaled": spec["use_scaled"],
            "Is_Primary": spec["is_primary"],
            "Train_Accuracy": round(float(train_acc), 4),
            "Test_Accuracy": round(float(test_acc), 4),
            "Overfit_Gap": round(float(train_acc - test_acc), 4),
            "Precision": round(float(precision_pos), 4),
            "Recall": round(float(recall_pos), 4),
            "F1_Score": round(float(f1_pos), 4),
            "Weighted_F1": round(float(weighted_f1), 4),
            "Macro_F1": round(float(macro_f1), 4),
            "Specificity": round(float(specificity), 4),
            "FPR": round(float(fpr), 4),
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Train_Time_Sec": round(float(train_time), 3),
        }
        return record

    def run_all(self, data_manager):
        """Run all model variants on the exact same train/test split."""
        suite = self.build_model_suite()
        self.results = []

        print(f"\n--- Training & Evaluating Models on {self.dataset_name} ---")
        for model_name, spec in suite.items():
            if spec["use_scaled"]:
                X_tr = data_manager.X_train_scaled
                X_te = data_manager.X_test_scaled
            else:
                X_tr = data_manager.X_train_clean
                X_te = data_manager.X_test_clean

            record = self.evaluate_single_model(
                model_name,
                spec,
                X_tr,
                X_te,
                data_manager.y_train,
                data_manager.y_test,
            )
            self.results.append(record)
            print(
                f"  {model_name:<32} | Train: {record['Train_Accuracy']*100:6.2f}% | "
                f"Test: {record['Test_Accuracy']*100:6.2f}% | F1: {record['F1_Score']*100:6.2f}% | "
                f"FN: {record['FN']}"
            )

        return self.get_results_dataframe()

    def get_results_dataframe(self):
        """Return full benchmark results as a Pandas DataFrame."""
        return pd.DataFrame(self.results)

    def get_primary_results_dataframe(self):
        """
        Return the 4 primary model-family results (one per required algorithm)
        for the 12-experiment cross-dataset comparison.
        """
        df = self.get_results_dataframe()
        return df[df["Is_Primary"]].copy().reset_index(drop=True)

    def get_top_features(self, model_name, top_n=10):
        """Return top_n important features for a tree-based model."""
        if model_name not in self.feature_importances:
            return pd.Series(dtype=float)
        imp = pd.Series(self.feature_importances[model_name], index=self.feature_names)
        return imp.sort_values(ascending=False).head(top_n)
