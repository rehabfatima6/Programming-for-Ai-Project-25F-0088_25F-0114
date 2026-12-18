# PAI Semester Project — Multi-Model Classification & Comparative Analysis

A modular, Object-Oriented Machine Learning project built for **Principles of Artificial Intelligence (PAI)** using Python, NumPy, Pandas, Matplotlib, Seaborn, and Scikit-learn.

## Project Overview

This project trains, evaluates, and compares **four classification algorithms** across **three real-world cybersecurity datasets** (**12 core experiments**, plus feature scaling, KNN `k`-value, and Decision Tree depth ablations):

- **Models Evaluated:**
  1. **Logistic Regression** (scaled vs. unscaled comparison)
  2. **K-Nearest Neighbors (KNN)** (`k=3` vs. `k=5`, with `StandardScaler`)
  3. **Decision Tree** (`max_depth=5`, `max_depth=10`, and unconstrained depth comparison)
  4. **Random Forest** (100 trees, ensemble bagging compared against single Decision Trees)

- **Datasets:**
  1. **Network Intrusion Detection (`CSE-CIC-IDS2018`):** `datasets/network_intrusion/network_intrusion.csv` — Binary classification (`Benign` vs. `Infilteration`). Uses a documented stratified representative sample of 60,000 rows from 331,100 valid rows.
  2. **Web Phishing Detection:** `datasets/phishing/dataset_phishing.csv` — 11,430 URLs across 87 extracted features (`legitimate` vs. `phishing`, 50%/50% balanced).
  3. **Android Malware Detection (`Drebin`):** `datasets/android_malware/android_malware.csv` — 15,036 Android APKs across 215 static permission/API features (`B` vs. `S`).

## Folder Structure

```text
PAI_Semester_Project/
├── datasets/
│   ├── network_intrusion/network_intrusion.csv
│   ├── phishing/dataset_phishing.csv
│   └── android_malware/android_malware.csv
├── src/
│   ├── __init__.py
│   ├── dataset_manager.py     # DataSetManager class (loading, EDA, split, zero-leakage preprocessing)
│   ├── visualizer.py          # Visualizer class (editable pastel palette, 300-DPI white-bg charts)
│   ├── model_benchmark.py     # ModelBenchmark class (training, prediction, metrics)
│   ├── analysis.py            # ComparativeAnalyzer class (per-dataset & cross-dataset insights)
│   └── report_generator.py    # PastelReportGenerator (ReportLab white-background pastel PDF)
├── outputs/
│   ├── network_intrusion/
│   ├── phishing/
│   ├── android_malware/
│   └── overall_comparison/
├── notebooks/
│   └── PAI_Semester_Project.ipynb
├── reports/
│   └── PAI_Project_Report.pdf
├── main.py
├── requirements.txt
├── README.md
├── VIVA_PREPARATION.md
└── .gitignore
```

## How to Run on Windows (Terminal or VS Code)

1. Open **Command Prompt**, **PowerShell**, or **VS Code Integrated Terminal** inside `PAI_Semester_Project`.
2. Activate your Python/Conda environment (e.g., `conda activate notebook-env`) or install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the complete pipeline:
   ```powershell
   python main.py
   ```
4. Launch the interactive Jupyter Notebook:
   ```powershell
   jupyter notebook notebooks/PAI_Semester_Project.ipynb
   ```

## Generated Outputs

- `outputs/<dataset>/`: Class distribution, feature distributions, correlation heatmap, confusion matrices for every variant, model comparison bar chart, train vs. test overfitting chart, feature importance charts, and CSV result tables.
- `outputs/overall_comparison/`: `overall_12_experiments_results.csv`, `overall_all_variants_results.csv`, `overall_12_experiments_comparison.png`, `overall_12_experiments_heatmap.png`, and `comparative_analysis.md`.
- `reports/PAI_Project_Report.pdf`: Complete pure-white pastel-themed PDF project report.

## Customizing Project Colors

All colors for charts, heatmaps, Jupyter Notebook plots, and the PDF report live in one section at the top of `src/visualizer.py` (`BACKGROUND_COLOR`, `PINK`, `LAVENDER`, `BABY_BLUE`, `MINT`, `YELLOW`, `PEACH`, `MODEL_COLORS`). Edit any hex code there and re-run `python main.py` to update the entire project's visual theme.
