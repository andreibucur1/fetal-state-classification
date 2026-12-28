# fetal-state-classification

Classification of fetal state from cardiotocography (CTG) data, using Linear Discriminant Analysis and Gaussian Naive Bayes. University project for DSAD (discriminant analysis).

## Data

- Source: [Cardiotocography, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/193/cardiotocography)
- Original file: `data_in/CTG.xls` (2126 observations)
- Predictors: 21 features, from `LB` to `Tendency`
- Target: `NSP` (1 = Normal, 2 = Suspect, 3 = Pathologic)

The data is split 75% / 25%, stratified on `NSP` (`random_state=42`):

| File | Content |
|---|---|
| `data_in/CTG.csv` | training set (1594 rows) |
| `data_in/CTG_apply.csv` | apply set, predictors only (532 rows) |
| `data_in/CTG_apply_real.csv` | real classes of the apply set, used only for checking |

## How to run

Requires `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib` and `xlrd`.

```bash
pip install pandas numpy scipy scikit-learn matplotlib xlrd
python main.py
```

## Project structure

- `main.py` - data preparation, models, evaluation and predictions
- `functions.py` - F test and model evaluation
- `charts.py` - plots

## Outputs (`data_out/`)

| File | Content |
|---|---|
| `f_test_predictors.csv` | F test for each predictor |
| `f_test_scores.csv` | F test for the discriminant axes |
| `discriminant_scores.csv` | discriminant scores of the training set |
| `lda_train_*.csv`, `bayes_train_*.csv` | predictions and confusion matrices on the training set |
| `lda_apply_*.csv` | predictions and confusion matrix on the apply set |
| `model_metrics.csv` | accuracy and Cohen's Kappa |
| `lda_scores_scatter.png` | instances and class centers on the discriminant axes |
| `lda_scores_distributions.png` | distributions of the discriminant axes by class |

## Results

| Model | Set | Accuracy | Cohen's Kappa |
|---|---|---|---|
| LDA | train | 0.8808 | 0.6634 |
| Naive Bayes | train | 0.8030 | 0.5636 |
| LDA | apply | 0.8684 | 0.6249 |

LDA is selected based on Cohen's Kappa on the training set. On the apply set, recall is 0.96 for Normal, 0.59 for Suspect and 0.48 for Pathologic, so the model misses many of the Suspect and Pathologic cases.
