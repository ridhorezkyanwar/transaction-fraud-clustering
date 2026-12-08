# Transaction Clustering & Pseudo-Label Classification (Fraud-Analysis Prototype)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python badge" />
  <img src="https://img.shields.io/badge/scikit-learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn badge" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter badge" />
</p>

## Project Overview

This repository presents a machine learning project for financial transaction analysis, focusing on fraud detection and anomaly identification through a structured two-stage workflow.

The first stage uses unsupervised learning to cluster transactions and discover natural groupings in the data. The second stage converts those cluster assignments into labels for a supervised classification model.

The project includes Jupyter notebooks for both clustering and classification, dataset artifacts, and saved model files.

> **Important evaluation boundary:** the supervised stage trains against the `Target` created by the clustering workflow. That measures how well the classifier reproduces cluster-derived labels; it does **not** establish real-world fraud-detection accuracy unless those labels are independently validated against confirmed fraud outcomes. Treat this repository as an unsupervised transaction-segmentation / anomaly-analysis prototype until a ground-truth fraud label, leakage-safe split, baseline comparison, and precision/recall evaluation on confirmed outcomes are documented.

## Step-by-Step Process

1. Explore the data
   - Review the transaction dataset and understand the features.
   - Key transaction attributes include TransactionID, AccountID, TransactionAmount, TransactionType, Location, DeviceID, IP Address, MerchantID, AccountBalance, PreviousTransactionDate, Channel, CustomerAge, CustomerOccupation, TransactionDuration, and LoginAttempts.
   - Confirm data readiness for modeling and identify any preprocessing requirements.

2. Preprocess the dataset
   - Encode categorical values using label encoding or other appropriate transformations.
   - Scale numerical features so clustering and classification algorithms can learn effectively.
   - Prepare the feature matrix for both clustering and supervised training.

3. Build clustering models
   - Apply KMeans clustering to segment transactions into groups.
   - Use PCA to reduce dimensionality for visualization and to help interpret cluster structure.
   - Evaluate clustering quality using silhouette score and other cluster validity metrics.
   - Save the clustering model and attach cluster labels to the dataset for the classification stage.

4. Train classification models
   - Load the labeled dataset from the clustering stage (`data_clustering.csv` or `data_clustering_inverse.csv`).
   - Split the data into training and testing sets.
   - Train supervised classifiers such as Decision Tree and Random Forest.
   - Perform hyperparameter tuning with GridSearchCV or RandomizedSearchCV to improve model performance.
   - Evaluate the final model with metrics like accuracy, precision, recall, and F1-score.
   - Persist the best classification model for future inference.

5. Save and reuse artifacts
   - Store the cleaned dataset, cluster labels, and trained model artifacts for reproducibility.
   - Reuse saved models for inference or further analysis without retraining from scratch.

## Repository Contents

- `[Clustering]_Submission_Akhir_BMLP_Ridho_Rezky_Anwar.ipynb` - Clustering notebook for unsupervised transaction segmentation.
- `[Klasifikasi]_Submission_Akhir_BMLP_Ridho_Rezky_Anwar.ipynb` - Classification notebook that uses cluster labels to train supervised models.
- `data_clustering.csv` - Cluster-labeled dataset for classification.
- `data_clustering_inverse.csv` - Alternative labeled dataset based on cluster interpretation.
- `decision_tree_model.h5` - Saved Decision Tree classification model.
- `model_clustering.h5` - Saved clustering model.
- `PCA_model_clustering.h5` - Saved PCA dimensionality reduction model.
- `tuning_classification.h5` - Saved tuned classification model.

> **Artifact format note:** the four `.h5` files were written with `joblib.dump`, so they are
> Python pickles containing scikit-learn estimators, not HDF5/Keras models. Load them with
> `joblib.load("model_clustering.h5")`; `keras.models.load_model` or `h5py` will fail.

### Committed dataset schema

Both CSV files contain 1,945 rows and the same 11 columns:
`TransactionAmount`, `TransactionType`, `Location`, `Channel`, `CustomerAge`,
`CustomerOccupation`, `TransactionDuration`, `LoginAttempts`, `AccountBalance`,
`CustomerAgeGroup`, and `Target`. The `Target` column holds three cluster-derived labels
(`0`, `1`, `2`), not a binary fraud label. The raw identifiers listed in Step 1
(`TransactionID`, `AccountID`, `DeviceID`, `IP Address`, `MerchantID`,
`PreviousTransactionDate`) were removed during preprocessing and are not present in these
files.

## How to Use

1. Open the clustering notebook in Jupyter or Google Colab.
2. Execute all cells in the clustering notebook to generate cluster labels and save the labeled dataset.
3. Open the classification notebook.
4. Execute all cells in the classification notebook to train, evaluate, and save the final model.

## Goals

- Discover transaction patterns using unsupervised clustering.
- Measure how well a supervised classifier reproduces cluster-derived pseudo-labels.
- Explore groups and potential anomalies for further, evidence-based review.
- Save workflow artifacts to support reproducibility and portfolio presentation.
- Do not present cluster-label accuracy as confirmed fraud-detection performance without independent ground-truth validation.
