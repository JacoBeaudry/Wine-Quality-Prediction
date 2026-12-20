# Wine Quality Prediction — Regression, Classification and Clustering

An academic machine learning project at Collège La Cité exploring how chemical properties relate to wine quality. Developed as a team project, it compares supervised and unsupervised learning approaches using red and white wine data.

**Tech stack:** Python · scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · Jupyter

## Project objectives

- Predict a numerical quality score using regression.
- Classify wines into low, medium and high quality categories.
- Identify natural groups using unsupervised clustering.
- Compare models against baselines, tune hyperparameters and interpret results.

## Dataset and attribution

The files `winequality-red.csv` and `winequality-white.csv` correspond to the [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality). The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C56S3T](https://doi.org/10.24432/C56S3T).

The processed files in this repository are derived from the original data through merging, cleaning, feature preparation and train/test splitting.

## Methodology

The red and white wine datasets are combined, cleaned and explored. A reusable Python module handles data loading, duplicate removal and quality categorization. The supervised experiments use train/test splits, cross-validation and GridSearchCV to compare models. Scaling is incorporated where appropriate.

## Results

### Regression

Linear regression, Ridge, decision trees, KNN, Random Forest, Gradient Boosting and stacking were compared.

The final notebook reports the following results on a common test set:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Stacking | 0.524 | 0.682 | 0.399 |
| Tuned Random Forest | 0.531 | 0.686 | 0.392 |
| Tuned Gradient Boosting | 0.532 | 0.690 | 0.386 |
| Tuned KNN | 0.551 | 0.707 | 0.354 |

Stacking combines KNN, Random Forest and Gradient Boosting with a Ridge meta-model. Its moderate R² indicates that chemistry alone does not fully explain quality ratings.

### Classification

Quality scores are grouped into three classes: low (up to 4), medium (5–6) and high (7 or more). Because the classes are imbalanced, macro F1 and per-class recall are emphasized alongside accuracy.

| Model | Accuracy | Macro F1 | Macro recall |
| --- | ---: | ---: | ---: |
| Tuned Random Forest | 0.773 | 0.613 | 0.630 |
| Tuned SVM | 0.664 | 0.543 | 0.674 |
| Tuned Gradient Boosting | 0.791 | 0.535 | 0.501 |
| Stacking | 0.617 | 0.522 | 0.720 |

Random Forest provides the strongest macro F1 in this comparison. Gradient Boosting achieves higher accuracy, but performs less well across the minority classes.

### Clustering

K-Means, agglomerative clustering (Ward) and DBSCAN are compared using silhouette scores, Davies–Bouldin index and adjusted Rand index (ARI). PCA is used for visualization.

K-Means and Ward clustering recover much of the red/white wine separation without using wine type as a clustering feature (ARI 0.917 and 0.883, respectively). None of the tested methods separates quality categories effectively.

## Repository structure

```text
data/          Raw and processed data
notebooks/     Exploration, preparation and model experiments
src/           Reusable data preparation functions
rapport/       Academic report and presentation
```

- [Exploration](notebooks/explorations.ipynb)
- [Preparation](notebooks/preparations.ipynb)
- [Regression](notebooks/regression.ipynb)
- [Classification](notebooks/classification.ipynb)
- [Clustering](notebooks/clustering.ipynb)

## Run locally

Install the notebook dependencies in a Python environment:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn jupyter
cd notebooks
python -m jupyter notebook
```

Open the notebooks in the order listed above. They use relative paths to the data folder and shared preprocessing module.

## Limitations

The chemical variables omit subjective tasting preferences and other factors influencing wine quality. Class imbalance makes low-quality wines especially difficult to identify. The reported results are notebook experiments, not externally validated production performance; repeated comparisons on the same test set warrant a fresh evaluation set for future work.
