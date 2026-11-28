# Alzheimer’s Disease Progression Prediction

Research project exploring longitudinal clinical data and structural MRI for studying Alzheimer's disease progression.

## Team

- Yasmine Abdenadher
- Othmen Chtioui
- Ibrahim Raboudi

## 1. Project overview

The objective is to investigate machine learning and deep learning methods for analyzing Alzheimer's disease progression using longitudinal data.

The project includes:
- Clinical and demographic data preparation.
- Structural T1 MRI preprocessing.
- Construction of longitudinal subject-level datasets.
- Progression and conversion prediction experiments.
- Evaluation of a 3D CNN-BRNN deep learning architecture.

This project is an experimental research prototype. It is not a clinically validated diagnostic or prediction system.

## 2. Datasets

### ADNI

The Alzheimer's Disease Neuroimaging Initiative (ADNI) provides longitudinal clinical, demographic and neuroimaging data.

### OASIS-2

OASIS-2 provides longitudinal clinical and MRI data for studying dementia progression.

The cohorts are evaluated separately because their diagnostic and labeling frameworks differ. Their labels are not directly interchangeable.

Original datasets are not included in this repository. Users must obtain access and respect the corresponding data-use agreements. Restricted data must not be redistributed.

## 3. Repository structure

```text
BigData/
├── Data/
│   └── oasis2_pipeline/
│       ├── README.md
│       └── requirements.txt
├── docs/
│   ├── papers/
│   ├── presentations/
│   ├── references/
│   └── reports/
│       ├── Experimental_Results.md
│       └── final_comparison.csv
├── notebooks/
├── results/
├── src/
│   ├── data/
│   ├── experiments/
│   ├── models/
│   ├── preprocessing/
│   ├── project_management/
│   └── validation/
└── README.md
## 4. Main implementation

### Data preparation

`src/data/build_tables.py` prepares clinical tables, longitudinal features and prediction labels.

### MRI preprocessing

Structural T1 MRI scans are converted into standardized 3D arrays of size 136 × 136 × 136.

### Longitudinal manifests

`src/models/prepare_dl_manifest_v2.py` builds subject-level manifests containing MRI visits available on or before the prediction date.

### Model architecture

`src/models/model_3dcnn_brnn.py` combines a 3D CNN for MRI feature extraction with a bidirectional GRU for longitudinal sequences.

### Training and evaluation

`src/models/train_3dcnn_brnn_v2.py` trains and evaluates the model using two-fold subject-level stratified cross-validation.

`src/models/test_3dcnn_overfit.py` checks whether the model can learn a very small training sample. This is a technical test, not evidence of generalization.

## 5. Experimental setup

Four experiments were conducted:

| Cohort | Prediction task |
|---|---|
| ADNI | Progression |
| ADNI | Conversion |
| OASIS-2 | Progression |
| OASIS-2 | Conversion |

Evaluation metrics:
- Accuracy
- Balanced accuracy
- F1-score
- ROC-AUC

Detailed results are available in `docs/reports/Experimental_Results.md` and `docs/reports/final_comparison.csv`.

## 6. Main results

Mean results across the two folds:

| Experiment | Accuracy | Balanced accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| ADNI Progression | 0.5545 | 0.4063 | 0.0000 | 0.5191 |
| ADNI Conversion | 0.7917 | 0.5000 | 0.0000 | 0.4981 |
| OASIS-2 Progression | 0.7174 | 0.5000 | 0.0000 | 0.7480 |
| OASIS-2 Conversion | 0.8298 | 0.5000 | 0.0000 | 0.7230 |

### Interpretation

At the default classification threshold of 0.5, the model classified all test subjects as negative in these experiments. Consequently, the F1-score was zero and no positive cases were detected.

The OASIS-2 ROC-AUC results suggest some ability to rank positive cases above negative cases, but this did not translate into positive predictions at the selected threshold.

Accuracy must be interpreted carefully because of class imbalance.

These results are preliminary and do not demonstrate reliable clinical prediction.

## 7. Limitations

- Small numbers of subjects and positive cases.
- Two-fold cross-validation provides limited evaluation.
- Many subjects have only one MRI visit, limiting temporal information available to the GRU.
- A fixed classification threshold of 0.5 was used.
- MRI preprocessing did not include full skull stripping or template registration.
- ADNI and OASIS-2 were evaluated separately.
- Independent external validation has not been completed.

## 8. Reproducibility

The main scripts are available under `src/`.

The deep learning experiments used Python, PyTorch, NumPy, pandas and scikit-learn.

MRI data, generated arrays, manifests and model checkpoints are not distributed in this repository. Users must prepare their own authorized datasets before reproducing the experiments.

For the OASIS-2 Spark pipeline, refer to `Data/oasis2_pipeline/README.md`.

## 9. Future work

- Improve MRI preprocessing.
- Investigate class imbalance and classification thresholds.
- Evaluate additional clinical and imaging features.
- Increase the number of subjects and positive cases.
- Perform independent validation.
- Improve reproducibility and experimental documentation.

## 10. Disclaimer

This project is developed for academic and research purposes only. Its results must not be used for medical diagnosis, treatment decisions or clinical recommendations.
