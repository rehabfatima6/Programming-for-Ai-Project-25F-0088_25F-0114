"""
dataset_manager.py
------------------
Defines the DataSetManager class for loading, inspecting, cleaning, splitting,
and preprocessing classification datasets without data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


class DataSetManager:
    """
    Manages a single dataset from CSV loading through train/test splitting
    and leakage-free preprocessing.
    """

    def __init__(
        self,
        dataset_name,
        file_path,
        target_column,
        drop_columns=None,
        positive_label=None,
        sample_size=None,
        test_size=0.2,
        random_state=42,
    ):
        """Initialize dataset configuration and placeholders."""
        self.dataset_name = dataset_name
        self.file_path = file_path
        self.target_column = target_column
        self.drop_columns = drop_columns if drop_columns is not None else []
        self.positive_label = positive_label
        self.sample_size = sample_size
        self.test_size = test_size
        self.random_state = random_state

        # Populated during workflow execution
        self.raw_df = None
        self.df = None
        self.X = None
        self.y = None
        self.feature_names = []
        self.class_names = []
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.X_train_clean = None
        self.X_test_clean = None
        self.X_train_scaled = None
        self.X_test_scaled = None

        self.eda_summary = {}

    def load_dataset(self):
        """
        Load CSV file, fix known structural artifacts (repeated header rows
        or '?' placeholders), and apply stratified sampling if configured.
        """
        df = pd.read_csv(self.file_path, low_memory=False)
        raw_shape = df.shape

        # Remove repeated header rows inside CSV (e.g., CSE-CIC-IDS2018)
        repeated_headers = 0
        if self.target_column in df.columns:
            header_mask = df[self.target_column].astype(str) == self.target_column
            repeated_headers = int(header_mask.sum())
            if repeated_headers > 0:
                df = df.loc[~header_mask].copy()

        # Replace '?' placeholders (e.g., Drebin Android Malware dataset) with NaN
        question_mark_count = int((df == "?").sum().sum())
        if question_mark_count > 0:
            df = df.replace("?", np.nan)

        # Convert non-target, non-dropped feature columns to numeric when needed
        for col in df.columns:
            if col == self.target_column or col in self.drop_columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        self.raw_df = df.copy()

        # Stratified representative sampling if dataset exceeds sample_size
        sampled = False
        full_class_counts = df[self.target_column].value_counts().to_dict()
        if self.sample_size is not None and len(df) > self.sample_size:
            sampled = True
            df_sample, _ = train_test_split(
                df,
                train_size=self.sample_size,
                stratify=df[self.target_column],
                random_state=self.random_state,
            )
            df = df_sample.reset_index(drop=True)

        self.df = df
        self.eda_summary["raw_shape"] = raw_shape
        self.eda_summary["repeated_header_rows_removed"] = repeated_headers
        self.eda_summary["question_marks_replaced"] = question_mark_count
        self.eda_summary["sampled"] = sampled
        self.eda_summary["full_class_counts"] = full_class_counts
        self.eda_summary["active_shape"] = self.df.shape
        return self.df

    def inspect_dataset(self):
        """
        Inspect dataset dimensions, first 5 rows, column types, missing values,
        infinite values, duplicates, class distribution, and summary statistics.
        """
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        df = self.df
        numeric_df = df.select_dtypes(include=[np.number])
        missing_total = int(df.isna().sum().sum())
        missing_by_col = df.isna().sum()
        missing_cols = missing_by_col[missing_by_col > 0].to_dict()

        inf_total = 0
        inf_cols = {}
        if not numeric_df.empty:
            inf_mask = np.isinf(numeric_df.to_numpy())
            inf_total = int(inf_mask.sum())
            for idx, col in enumerate(numeric_df.columns):
                count = int(inf_mask[:, idx].sum())
                if count > 0:
                    inf_cols[col] = count

        duplicate_count = int(df.duplicated().sum())
        class_counts = df[self.target_column].value_counts()
        class_pct = (df[self.target_column].value_counts(normalize=True) * 100).round(2)

        constant_cols = [
            col for col in df.columns
            if col != self.target_column and col not in self.drop_columns and df[col].nunique(dropna=True) <= 1
        ]

        self.eda_summary.update({
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.value_counts().to_dict(),
            "missing_total": missing_total,
            "missing_cols": missing_cols,
            "inf_total": inf_total,
            "inf_cols": inf_cols,
            "duplicate_count": duplicate_count,
            "class_counts": class_counts.to_dict(),
            "class_pct": class_pct.to_dict(),
            "constant_cols": constant_cols,
            "head_5": df.head(5),
            "describe": numeric_df.describe().T,
        })

        print("=" * 72)
        print(f"EDA REPORT: {self.dataset_name}")
        print("=" * 72)
        print(f"Raw shape (before sampling): {self.eda_summary['raw_shape']}")
        if self.eda_summary["repeated_header_rows_removed"] > 0:
            print(f"Removed repeated header rows: {self.eda_summary['repeated_header_rows_removed']}")
        if self.eda_summary["question_marks_replaced"] > 0:
            print(f"Replaced '?' placeholders with NaN: {self.eda_summary['question_marks_replaced']}")
        if self.eda_summary["sampled"]:
            print(f"Applied stratified sampling -> active shape: {df.shape}")
        else:
            print(f"Active shape: {df.shape}")
        print(f"Total columns: {df.shape[1]} | Dropped non-feature columns: {self.drop_columns}")
        print(f"Missing values: {missing_total} | Columns with NaN: {missing_cols}")
        print(f"Infinite values: {inf_total} | Columns with Inf: {inf_cols}")
        print(f"Duplicate rows: {duplicate_count}")
        print(f"Constant (zero-variance) columns: {len(constant_cols)}")
        print("\nTarget Class Distribution:")
        for label, count in class_counts.items():
            print(f"  - {label}: {count} ({class_pct[label]:.2f}%)")
        print("\nFirst 5 Records (first 8 columns):")
        print(df.iloc[:5, :min(8, df.shape[1])])
        print()

        return self.eda_summary

    def prepare_features_and_target(self):
        """
        Separate features (X) and target (y), drop identifier columns,
        and encode target labels so the threat class is always 1.
        """
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        cols_to_drop = [self.target_column] + [
            col for col in self.drop_columns if col in self.df.columns
        ]
        X = self.df.drop(columns=cols_to_drop).copy()
        y_raw = self.df[self.target_column].astype(str).copy()

        # Encode any remaining non-numeric categorical feature columns if present
        categorical_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        if categorical_cols:
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

        # Ensure consistent binary encoding: 0 = safe/negative, 1 = threat/positive
        unique_labels = sorted(y_raw.unique().tolist())
        if self.positive_label is not None and self.positive_label in unique_labels and len(unique_labels) == 2:
            negative_label = [lbl for lbl in unique_labels if lbl != self.positive_label][0]
            mapping = {negative_label: 0, self.positive_label: 1}
            y = y_raw.map(mapping).to_numpy()
            self.class_names = [negative_label, self.positive_label]
        else:
            y = self.label_encoder.fit_transform(y_raw)
            self.class_names = list(self.label_encoder.classes_)

        self.X = X
        self.y = y
        self.feature_names = list(X.columns)
        self.eda_summary["n_features"] = len(self.feature_names)
        self.eda_summary["class_names"] = self.class_names
        return self.X, self.y

    def split_data(self):
        """Perform stratified 80/20 train/test split with fixed random_state."""
        if self.X is None or self.y is None:
            self.prepare_features_and_target()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y,
        )
        print(
            f"[{self.dataset_name}] Train/Test Split -> "
            f"Train: {self.X_train.shape}, Test: {self.X_test.shape}"
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def handle_missing_and_infinite_values(self):
        """
        Replace infinite values with NaN and impute missing values using
        medians computed ONLY on the training set (no data leakage).
        """
        if self.X_train is None or self.X_test is None:
            self.split_data()

        X_train_clean = self.X_train.replace([np.inf, -np.inf], np.nan).copy()
        X_test_clean = self.X_test.replace([np.inf, -np.inf], np.nan).copy()

        # Fit median strictly on training data
        train_medians = X_train_clean.median(numeric_only=True).fillna(0.0)
        X_train_clean = X_train_clean.fillna(train_medians)
        X_test_clean = X_test_clean.fillna(train_medians)

        self.X_train_clean = X_train_clean
        self.X_test_clean = X_test_clean
        return self.X_train_clean, self.X_test_clean

    def apply_scaling(self):
        """
        Fit StandardScaler strictly on training data and apply the same
        transformation to both training and testing sets.
        """
        if self.X_train_clean is None or self.X_test_clean is None:
            self.handle_missing_and_infinite_values()

        self.scaler.fit(self.X_train_clean)
        self.X_train_scaled = self.scaler.transform(self.X_train_clean)
        self.X_test_scaled = self.scaler.transform(self.X_test_clean)
        return self.X_train_scaled, self.X_test_scaled

    def run_full_pipeline(self):
        """Execute loading, EDA inspection, splitting, imputation, and scaling."""
        self.load_dataset()
        self.inspect_dataset()
        self.prepare_features_and_target()
        self.split_data()
        self.handle_missing_and_infinite_values()
        self.apply_scaling()
        return self.eda_summary
