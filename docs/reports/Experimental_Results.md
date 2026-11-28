# Alzheimer’s Progression Prediction — Experimental Results

## 1. Objective

Evaluate a 3D CNN-BRNN model for two prediction tasks:
- Progression: predicting whether a subject's condition will worsen.
- Conversion: predicting conversion to dementia.

Experiments were conducted separately on ADNI and OASIS-2.

## 2. Experimental setup

- Input: preprocessed longitudinal T1-weighted MRI volumes.
- Architecture: 3D Convolutional Neural Network (CNN) followed by a Bidirectional GRU.
- Evaluation: 2-fold stratified cross-validation at subject level.
- Training: 10 epochs per fold.
- Learning rate: 0.0001.
- Hardware: NVIDIA GeForce MX450 (2 GB GPU memory).

## 3. Dataset summary

| Cohort | Task | Subjects | MRI visits | Positive | Negative |
|---|---|---:|---:|---:|---:|
| ADNI | Progression | 25 | 46 | 8 | 17 |
| ADNI | Conversion | 24 | 44 | 5 | 19 |
| OASIS-2 | Progression | 46 | 59 | 13 | 33 |
| OASIS-2 | Conversion | 41 | 53 | 7 | 34 |

## 4. Results

Mean metrics across the two folds:

| Cohort | Task | Accuracy | Balanced accuracy | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|
| ADNI | Progression | 0.5545 | 0.4063 | 0.0000 | 0.5191 |
| ADNI | Conversion | 0.7917 | 0.5000 | 0.0000 | 0.4981 |
| OASIS-2 | Progression | 0.7174 | 0.5000 | 0.0000 | 0.7480 |
| OASIS-2 | Conversion | 0.8298 | 0.5000 | 0.0000 | 0.7230 |

The individual fold metrics are available in `final_comparison.csv`.

## 5. Interpretation

OASIS-2 produced the highest ROC-AUC values:
- Progression: 0.7480.
- Conversion: 0.7230.

ADNI results were close to random ranking, with ROC-AUC values of 0.5191 and 0.4981.

All four experiments produced an F1-score of zero at the default 0.5 classification threshold. The confusion matrices showed that the model predicted all test subjects as negative. Therefore, the accuracy values should not be interpreted alone as evidence of good predictive performance.

The higher ROC-AUC values on OASIS-2 suggest that the model's scores ranked positive and negative cases with some separation, even though the default threshold did not identify positive cases.

## 6. Limitations

- The number of subjects, especially positive cases, is small.
- The datasets are imbalanced.
- Two-fold cross-validation gives a limited estimate of generalization.
- Many subjects have only one MRI visit, limiting the temporal information available to the GRU.
- The classification threshold was fixed at 0.5.
- ADNI and OASIS-2 use different diagnostic and labeling frameworks, so their results are evaluated separately.
- The model is an experimental prototype and has not been clinically validated.

## 7. Conclusion

The project successfully implemented a complete experimental pipeline covering MRI preprocessing, longitudinal dataset construction, 3D CNN-BRNN model training, and subject-level cross-validation on ADNI and OASIS-2.

The most promising ranking results were obtained on OASIS-2. However, the model did not identify positive cases at the default classification threshold. The experiments therefore demonstrate the implementation and evaluation of the proposed approach, but do not establish reliable clinical prediction.

Further work should focus on increasing the number of subjects, improving class balance, investigating classification thresholds, and evaluating more robust temporal and imaging representations.
