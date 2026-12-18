# Heart Disease Prediction — A Systematic Study of Class Imbalance and Data Signal Quality

## Overview

This project runs a full machine learning pipeline to predict heart disease from the Kaggle
dataset [`oktayrdeki/heart-disease`](https://www.kaggle.com/datasets/oktayrdeki/heart-disease).
It is set up as a **systematic experiment** rather than a search for one "best accuracy" number:
8 model architectures, 2 train/test splits, 3 feature sets, and 9 resampling techniques plus a
no-resampling baseline. That gives **300 test-set evaluations** in total, each scored with
Accuracy, Precision, Recall, F1, and ROC-AUC.

**Key finding:** no configuration reaches a useful level of performance. Across all 300 runs, the
mean ROC-AUC is **0.508**, and the results are spread out about as much as pure chance would
produce. The best single run is **0.590** (Random Forest + RandomUnderSampler). This is the only
hint of a very weak signal, and it is still far too low for any practical use. Correlation, mutual
information, and feature importance all point to the same cause: the features carry almost no
predictive information about the target. The value of this project is in *diagnosing* that result
carefully, not in a headline accuracy figure.

## Dataset

- **Source:** Kaggle, `oktayrdeki/heart-disease`
  <!-- TODO: if the Kaggle page states the data is synthetic, link to that statement here -->
- **Size:** 10,000 records; 20 predictor features (demographic, lifestyle, and clinical) + 1 target
  <!-- TODO: confirm the feature count with df.shape -->
- **Target:** `Heart Disease Status` (binary: Yes / No)
- **Class balance:** 80% No / 20% Yes (test sets: 400 / 1,600 at 80:20 and 200 / 800 at 90:10)

## Experimental Design

| Group | Feature set | Models | Splits | Imbalance settings | Runs |
|---|---|---|---|---|---|
| **A** | All features | 8 | 80:20, 90:10 | 10 | 160 |
| **B1** | FS_LR (top 10 by RFE-LR) | 6 (no ResNet, TabNet) | 90:10 | 10 | 60 |
| **B2** | FS_RF (top 10 by RFE-RF) | 8 | 90:10 | 10 | 80 |
| | | | | **Total** | **300** |

<!-- TODO: confirm ResNet and TabNet were not run for FS_LR (or add their results) -->

**Models:** Logistic Regression, Decision Tree, Random Forest, XGBoost, MLP, DNN, ResNet, TabNet

**Imbalance settings (10):** no resampling (baseline), SMOTE, ADASYN, RandomUnderSampler,
NearMiss, ClusterCentroids, SMOTETomek, SMOTEENN, ADASYN+Tomek, BorderlineSMOTE+Tomek

## Methodology

| Stage | What was done |
|---|---|
| **1. Data acquisition** | Loaded via `kagglehub`; explored shape, dtypes, distributions, and class balance |
| **2. Preprocessing** | Stratified train/test split (80:20 and 90:10) to test whether split ratio changes the outcome. Missing values imputed (mean for numeric, mode for categorical), categorical features encoded, and features scaled with `StandardScaler` fit on the training set only <!-- TODO: confirm imputation is also fit after the split --> |
| **3. Feature selection** | Recursive Feature Elimination (RFE) compared across 4 estimators (LR, Decision Tree, RF, Gradient Boosting) using `RepeatedStratifiedKFold`. Top-10 features selected separately with LR (`rfe_lr_features.pkl`) and RF (`rfe_rf_features.pkl`) |
| **4. Training + imbalance handling** | 5-fold `StratifiedKFold` on the training set. Resampling is applied to the training folds only, so validation folds and the test set keep the original 80:20 class ratio |
| **5. Evaluation** | The model from the best-scoring fold is evaluated on the held-out test set. Accuracy, Precision, Recall, F1, ROC-AUC, and the confusion matrix are recorded for every run (see Limitations about best-fold selection) |
| **6. Diagnostic analysis** | Pearson correlation, mutual information, and Random Forest feature importance between each feature and the target, to tell a modeling problem apart from a data problem |

## Results

### 1. Baseline accuracy is misleading

Group A, no resampling:

| Model | Acc (80:20) | Recall (80:20) | AUC (80:20) | Acc (90:10) | Recall (90:10) | AUC (90:10) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.800 | 0.000 | 0.468 | 0.800 | 0.000 | 0.486 |
| Decision Tree | 0.770 | 0.048 | 0.495 | 0.778 | 0.080 | 0.513 |
| Random Forest | 0.800 | 0.000 | 0.504 | 0.800 | 0.000 | 0.506 |
| XGBoost | 0.796 | 0.055 | 0.522 | 0.791 | 0.040 | 0.539 |
| MLP | 0.800 | 0.000 | 0.491 | 0.800 | 0.000 | 0.504 |
| DNN | 0.800 | 0.000 | 0.505 | 0.800 | 0.000 | 0.505 |
| ResNet | 0.800 | 0.000 | 0.485 | 0.800 | 0.000 | 0.518 |
| TabNet | 0.800 | 0.000 | 0.500 | 0.800 | 0.000 | 0.500 |

Every baseline model reaches 77–80% accuracy, which is just the majority-class rate. In 12 of the
16 runs the model **predicts "No" for every case** (Recall = 0). Decision Tree and XGBoost catch
only 4–8% of positive cases.

Logistic Regression shows why this happens most clearly. Because the features carry almost no
signal, the model has nothing to separate the classes with, so it falls back on the class ratio
it was trained on. With 80% "No" in the training data, it gives every patient roughly the same
probability of disease (about 0.2). That is below the 0.5 threshold, so every prediction is "No".

### 2. Best result per model (by ROC-AUC, all groups)

| Model | Feature set | Split | Technique | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Random Forest | All | 90:10 | RandomUnderSampler | 0.654 | 0.281 | 0.485 | 0.356 | **0.590** |
| MLP | All | 90:10 | NearMiss | 0.523 | 0.227 | 0.560 | 0.323 | 0.566 |
| Decision Tree | All | 90:10 | RandomUnderSampler | 0.536 | 0.216 | 0.500 | 0.297 | 0.551 |
| XGBoost | FS_LR | 90:10 | SMOTE | 0.749 | 0.296 | 0.185 | 0.228 | 0.548 |
| ResNet | FS_RF | 90:10 | NearMiss | 0.550 | 0.218 | 0.485 | 0.301 | 0.542 |
| TabNet | FS_RF | 90:10 | NearMiss | 0.520 | 0.223 | 0.565 | 0.320 | 0.537 |
| Logistic Regression | FS_RF | 90:10 | NearMiss | 0.512 | 0.219 | 0.560 | 0.315 | 0.533 |
| DNN | All | 80:20 | ADASYN | 0.601 | 0.224 | 0.368 | 0.278 | 0.530 |

Even each model's best run stays between 0.53 and 0.59.

### 3. The highest-recall runs are degenerate

These are the top runs in `best_by_recall.csv`. Read on Recall alone they look like the best
models, but the TN column shows what they actually do:

| Model | Feature set | Split | Technique | Recall | Precision | Accuracy | TN | FP | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | All | 80:20 | SMOTEENN | 1.000 | 0.200 | 0.200 | **0** | 1,600 | 0.466 |
| Logistic Regression | All | 90:10 | SMOTEENN | 1.000 | 0.200 | 0.200 | **0** | 800 | 0.526 |
| MLP | FS_RF | 90:10 | SMOTEENN | 0.985 | 0.203 | 0.225 | 28 | 772 | 0.485 |
| DNN | FS_RF | 90:10 | SMOTEENN | 0.950 | 0.199 | 0.225 | 35 | 765 | 0.471 |

<!-- MLP and DNN TN/FP are derived from Recall and Precision on the 200 / 800 test set -->

Almost every healthy patient is labeled "Yes". Recall is high only because the model predicts
"Yes" for nearly everyone, so Precision and Accuracy fall to ~0.20, the base rate of the positive
class.

**The same model fails in both directions.** Logistic Regression predicts "No" for everyone
without resampling (Section 1), and "Yes" for everyone after SMOTEENN. SMOTEENN adds synthetic
"Yes" examples and then removes training points that sit close to the other class. Because the
two classes overlap almost completely, this removes most of the "No" examples, and the training
data becomes mostly "Yes". In neither case has the model learned anything: only the class ratio
it was trained on changed.

This also sets a useful reference point for F1. A model that predicts "Yes" for every case gets
**F1 = 0.333** without learning anything. Only Random Forest + RandomUnderSampler at 90:10 clearly
beats it (F1 = 0.356); the few other runs above 0.333 do so by less than 0.004.

### 4. Overall result: ROC-AUC ≈ 0.5 everywhere

| Group | Runs | Mean ROC-AUC | Std | Max |
|---|---|---|---|---|
| A — all features | 160 | 0.511 | 0.024 | 0.590 |
| B1 — FS_LR | 60 | 0.508 | 0.020 | 0.548 |
| B2 — FS_RF | 80 | 0.503 | 0.020 | 0.550 |
| **All** | **300** | **0.508** | **0.022** | **0.590** |

A ROC-AUC of 0.50 is what random guessing gives.

**How much of this is noise?** If the features carried no signal at all, sampling noise alone
would make test-set ROC-AUC vary with a standard deviation of about 0.016 (80:20 test set) to
0.023 (90:10 test set), or roughly **0.021** across these runs. The observed spread (**0.022**) is
almost exactly that, so most of the differences between models and techniques are noise.

The highest values deserve a closer look. Under pure noise, the best of 300 independent runs would
typically land around 0.56 (90% range: 0.55–0.58). The observed best, 0.590, sits slightly above
that range. Random Forest with undersampling also scores consistently higher on both splits
(RandomUnderSampler: 0.569 and 0.590; SMOTEENN: 0.550 and 0.578). This may be a **very weak real
signal**, though best-fold selection could also inflate these numbers (see Limitations). Either
way, an AUC below 0.6 is far from useful for screening.

### 5. Diagnosis: the features carry almost no signal

Three independent checks agree:

| Check | What it captures | Result |
|---|---|---|
| Pearson correlation with target | Linear relationships | All features between −0.02 and +0.02 |
| Mutual information with target | Non-linear relationships | All features near zero <!-- TODO: add max MI value --> |
| Random Forest feature importance | Interactions used by a tree model | Spread almost evenly; no feature stands out |

The neural models (MLP, DNN, ResNet, TabNet) were included to check whether non-linear
architectures could find patterns that linear and tree models missed. They could not: their mean
ROC-AUC is 0.502–0.508, the same as the simpler models, which matches the mutual information result.

Full results: [`master_results.csv`](05_results/master_results.csv) (Group A, 160 runs, with
confusion matrices) · [`fs_results_combined.csv`](05_results/fs_results_combined.csv) (Groups B1
and B2, 140 runs)

## What This Project Demonstrates

- **Systematic experimentation:** 300 runs reported in full, not just favorable ones
- **Correct reading of imbalanced data:** identifying that 80% accuracy was the majority-class
  rate, and that near-perfect recall and F1 ≈ 0.33 came from predicting "Yes" for everyone
- **Root-cause diagnosis over metric-chasing:** instead of tuning against a ceiling, the project
  tested *why* the ceiling exists, using three independent lines of evidence
- **Honest reporting:** a null result is presented clearly, together with a statistical check of
  how much of the variation is noise

## Limitations

- **The dataset appears to be synthetic.** Conclusions about feature–target relationships apply
  to this dataset only and say nothing about real-world heart disease risk factors.
- **Best-fold selection is optimistically biased.** The test-set model comes from the best of 5
  folds, which favors lucky folds. This may partly explain the highest AUC values. Reporting mean
  ± std across folds, or retraining on the full training set, would give an unbiased estimate.
- **Some Group A results are exact duplicates.** In 15 of the 160 Group A runs, ClusterCentroids
  returns the same CV and test results as RandomUnderSampler, or ADASYN+Tomek returns the same
  results as ADASYN, mostly for the tree models and TabNet. This points to a sampler that was not
  swapped in the training loop. These rows do not change the overall conclusion, but they should
  not be read as independent results.
  <!-- TODO: re-run the affected notebooks, or remove this bullet once fixed -->
- **The design is not fully crossed.** Feature-selected runs use the 90:10 split only, and FS_LR
  does not include ResNet or TabNet.
- **The trained models must not be used** for any real screening or diagnostic purpose.

## Future Work

- **Label permutation test:** retrain on shuffled labels and compare the resulting ROC-AUC
  distribution with the real one, for a direct test of "no signal"
- **Check the Random Forest + undersampling result:** repeat it with repeated cross-validation
  and no best-fold selection, to see whether the AUC ≈ 0.57–0.59 holds
- **Unbiased evaluation:** replace best-fold selection with retraining on the full training set
- **Visual summary:** a histogram of all 300 ROC-AUC values with a reference line at 0.5
- **Positive control:** run the same pipeline on a real clinical dataset (e.g., UCI Heart
  Disease) to confirm it can detect signal when signal exists

## Repository Structure

```
heart-disease-imbalance-study/
├── README.md
├── requirements.txt
├── 01_data_acquisition/
│   └── Step1_Data_Acquisition.ipynb
├── 02_preprocessing/
│   └── Step2_Data_Preprocessing.ipynb      (80:20 and 90:10 splits)
├── 03_feature_selection/
│   ├── Step3_RFE.ipynb                      (RFE with Random Forest only)
│   └── Step3_FS_LR.ipynb                    (RFE comparison: LR, CART, RF, GBM → rfe_lr_features.pkl, rfe_rf_features.pkl)
├── 04_model_training/
│   ├── Step4_Train_{Model}_{80,90}.ipynb            ← Group A
│   └── Step4_Train_{Model}_90_FS_{LR,RF}.ipynb      ← Groups B1 and B2
│       Model ∈ {Log, DecisionTree, Random, XGBoost, MLP, DNN, ResNet, TabNet}
└── 05_results/
    ├── summary.ipynb               ← aggregates results and draws the figures
    ├── master_results.csv          ← Group A (160 runs, with confusion matrices)
    ├── fs_results_combined.csv     ← Groups B1 + B2 (140 runs)
    ├── best_by_recall.csv          ← top 20 configurations by Recall (excl. baseline)
    ├── best_by_f1.csv              ← top 20 by F1
    ├── best_by_auc.csv             ← top 20 by ROC-AUC
    ├── technique_comparison.png
    ├── heatmap_recall_8020.png
    ├── heatmap_recall_9010.png
    └── fs_vs_no_fs_recall.png
```

## Reproducing This Work

1. Install dependencies: `pip install -r requirements.txt`
2. Download the dataset: `kagglehub.dataset_download("oktayrdeki/heart-disease")`
3. Run `01_data_acquisition` and `02_preprocessing` to create the 80:20 and 90:10 splits
4. Run `03_feature_selection/Step3_FS_LR.ipynb` to create `rfe_lr_features.pkl` and
   `rfe_rf_features.pkl` <!-- TODO: point notebooks to ../03_feature_selection/models/ instead of copying the folder -->
5. Run the Group A and Group B notebooks in `04_model_training/` (each is self-contained)
6. Run `05_results/summary.ipynb` to aggregate all results and draw the figures

## Author's Note

This project deliberately documents a negative result. In real-world data science, recognizing
that a performance ceiling comes from the data, and proving it, is more useful than tuning
hyperparameters indefinitely. This project was built to show that skill.
