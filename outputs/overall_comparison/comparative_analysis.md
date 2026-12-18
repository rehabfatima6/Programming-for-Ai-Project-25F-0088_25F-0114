# COMPARATIVE ANALYSIS REPORT

## Dataset: Network Intrusion

1. **Highest Accuracy:** Decision Tree (depth=5) (78.47%)
2. **Highest Precision:** Decision Tree (depth=5) (90.55%)
3. **Highest Recall:** Decision Tree (Unconstrained) (47.05%, FN=1786)
4. **Highest F1-Score:** Decision Tree (Unconstrained) (46.69%)
5. **Most Consistent:** Decision Tree (depth=10) (Test F1=41.65%, Train-Test Gap=0.45%)
6. **Overfitting Observation:** Decision Tree (Unconstrained) showed the largest Train-Test gap: Train=97.91% vs. Test=69.80% (gap=28.11%).
7. **Underfitting Observation:** Logistic Regression (Unscaled) had the lowest training accuracy (Train=72.12%, Test=72.20%, F1=4.41%).
8. **Scaling & KNN k Comparison:** Logistic Regression improved from 72.20% Acc / 4.41% F1 (unscaled) to 76.79% Acc / 36.95% F1 (scaled). KNN used StandardScaler for fair Euclidean distances: k=3 achieved 73.37% Acc (46.01% F1) vs. k=5 with 75.07% Acc (45.82% F1).
9. **Decision Tree vs. Random Forest:** Decision Tree (depth=10) achieved 78.45% Acc (41.65% F1, gap=0.45%), and Unconstrained DT had 69.80% Acc (gap=28.11%). Random Forest reached 74.22% Acc (45.71% F1, gap=23.62%), reducing single-tree variance.
10. **Top 5 Important Features (Random Forest):** Dst Port (0.1084), Flow IAT Min (0.0570), Flow IAT Mean (0.0542), Flow Duration (0.0535), Fwd Pkts/s (0.0527)

## Dataset: Web Phishing

1. **Highest Accuracy:** Random Forest (100 trees) (95.93%)
2. **Highest Precision:** Random Forest (100 trees) (95.49%)
3. **Highest Recall:** Random Forest (100 trees) (96.41%, FN=41)
4. **Highest F1-Score:** Random Forest (100 trees) (95.95%)
5. **Most Consistent:** KNN (k=5, Scaled) (Test F1=93.87%, Train-Test Gap=1.71%)
6. **Overfitting Observation:** Decision Tree (Unconstrained) showed the largest Train-Test gap: Train=100.00% vs. Test=93.39% (gap=6.61%).
7. **Underfitting Observation:** Logistic Regression (Unscaled) had the lowest training accuracy (Train=82.00%, Test=81.76%, F1=82.13%).
8. **Scaling & KNN k Comparison:** Logistic Regression improved from 81.76% Acc / 82.13% F1 (unscaled) to 93.61% Acc / 93.59% F1 (scaled). KNN used StandardScaler for fair Euclidean distances: k=3 achieved 94.18% Acc (94.11% F1) vs. k=5 with 93.96% Acc (93.87% F1).
9. **Decision Tree vs. Random Forest:** Decision Tree (depth=10) achieved 93.74% Acc (93.73% F1, gap=4.18%), and Unconstrained DT had 93.39% Acc (gap=6.61%). Random Forest reached 95.93% Acc (95.95% F1, gap=4.07%), reducing single-tree variance.
10. **Top 5 Important Features (Random Forest):** google_index (0.1810), page_rank (0.0988), nb_hyperlinks (0.0891), web_traffic (0.0732), nb_www (0.0418)

## Dataset: Android Malware

1. **Highest Accuracy:** Random Forest (100 trees) (98.80%)
2. **Highest Precision:** Random Forest (100 trees) (99.09%)
3. **Highest Recall:** Random Forest (100 trees) (97.66%, FN=26)
4. **Highest F1-Score:** Random Forest (100 trees) (98.37%)
5. **Most Consistent:** KNN (k=3, Scaled) (Test F1=97.88%, Train-Test Gap=0.45%)
6. **Overfitting Observation:** Decision Tree (Unconstrained) showed the largest Train-Test gap: Train=99.89% vs. Test=97.71% (gap=2.19%).
7. **Underfitting Observation:** Decision Tree (depth=5) had the lowest training accuracy (Train=94.39%, Test=93.42%, F1=91.14%).
8. **Scaling & KNN k Comparison:** Logistic Regression improved from 97.84% Acc / 97.07% F1 (unscaled) to 97.84% Acc / 97.07% F1 (scaled). KNN used StandardScaler for fair Euclidean distances: k=3 achieved 98.44% Acc (97.88% F1) vs. k=5 with 98.14% Acc (97.47% F1).
9. **Decision Tree vs. Random Forest:** Decision Tree (depth=10) achieved 96.44% Acc (95.15% F1, gap=1.20%), and Unconstrained DT had 97.71% Acc (gap=2.19%). Random Forest reached 98.80% Acc (98.37% F1, gap=1.09%), reducing single-tree variance.
10. **Top 5 Important Features (Random Forest):** SEND_SMS (0.0793), READ_PHONE_STATE (0.0472), onServiceConnected (0.0433), android.os.Binder (0.0417), android.telephony.SmsManager (0.0406)

## Cross-Dataset Comparative Analysis

1. **Easiest Dataset to Classify:** Android Malware (Mean F1=97.02%, Mean Acc=97.81%)
2. **Most Challenging Dataset:** Network Intrusion (Mean F1=42.53%, Mean Acc=76.13%)
3. **Best Overall Model:** Random Forest (Mean F1=80.01%, Mean Acc=89.65%)
4. **Most Consistent Model Across Datasets:** KNN (Lowest cross-dataset F1 std=28.84%)
5. **Effect of Class Imbalance:** Network Intrusion (~71.9% Benign / ~28.1% Infilteration) and Android Malware (~63.0% Benign / ~37.0% Malware) are moderately imbalanced, so Accuracy alone can mask missed threat detections (False Negatives). Monitoring Recall and F1-Score is essential alongside Accuracy.
6. **Effect of Dimensionality:** Android Malware has 215 binary features, which lets an unconstrained Decision Tree memorize training combinations unless depth-limited or bagged via Random Forest, and increases Euclidean distance concentration in KNN compared to lower-dimensional datasets.