# EEG Sleep Stage Classification

Classifying EEG time series into five sleep stages (labels 0–4) using combined wavelet and Fourier features with a compact 1D CNN.

A Time Series Analysis group project by **Maissa Lakel**, Sarah Djoubani, Feriel Rouainia, Nour El Houda Elyebdri and Asma Bekhedda. We each experimented with different aspects of the project to build a shared understanding and hands-on experience.

## Pipeline

1. **Preprocessing:** checks for missing and infinite values, skewness and outliers, then standardization. Outliers are kept, as they may carry signal information.
2. **Exploration:** class distribution, sample and mean signals per class, ACF/PACF plots.
3. **Feature extraction (292 features):** each signal is normalized, then a 4-level Daubechies 4 wavelet decomposition (DWT) is concatenated with the FFT magnitude spectrum.
4. **Model:** two Conv1D blocks (8 and 16 filters) with batch normalization and max pooling, a 32-unit dense layer, dropout and a softmax output. Trained with Adam and early stopping.
5. **Inference:** predicts stages for an unlabeled set of 1,000 signals.

## Data

The training set has 4,999 signals of 178 points each, with an imbalanced class distribution:

| Class | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Share | 10.2% | 13.9% | 40.0% | 20.8% | 15.0% |

The data files are not included in this repository.

## Results

Held-out split of 1,500 samples (30%):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 0.68 | 0.59 | 0.63 | 154 |
| 1 | 0.43 | 0.30 | 0.35 | 209 |
| 2 | 0.63 | 0.74 | 0.68 | 600 |
| 3 | 0.78 | 0.85 | 0.81 | 312 |
| 4 | 0.61 | 0.49 | 0.54 | 225 |

**Accuracy: 64.9%, macro F1: 0.60.**

Class 1 is the hardest (F1 0.35, recall 0.30): 44% of its samples are predicted as class 2. Class 3 is the easiest (F1 0.81).

## Getting started

```bash
pip install numpy pandas matplotlib seaborn tqdm PyWavelets scikit-learn imbalanced-learn scipy statsmodels tensorflow jupyter
jupyter notebook EEG_Classification.ipynb
```

Place `Sleep Train 5000.csv` and `Sleep Test 1000.csv` next to the notebook, then run the cells in order.

## Limitations and future work

- The same split is used for early stopping and for the final evaluation, so the reported accuracy may be optimistic.
- Scalers are fitted before the train/test split, which leaks some test information.
- The preprocessed CSV's header row is read back as a data sample during feature extraction.
- Each segment is classified in isolation. Sequence models (LSTM, attention), feature selection and ensembles are natural next steps.
