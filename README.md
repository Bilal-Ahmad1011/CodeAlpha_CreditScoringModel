# Credit Scoring Model

A beginner-friendly machine-learning project for exploring credit-risk classification with the UCI Statlog German Credit dataset. The project includes exploratory data analysis, preprocessing, three classification models, model evaluation, command-line predictions, and a Streamlit web application.

> **Educational use only.** This project is not suitable for real credit approval or other consequential decisions. The dataset is small, historical, and contains sensitive attributes.

## Project overview

Credit scoring is a way of summarizing information from past credit records to estimate a credit-risk category. In this educational project, classification models use historical applicant features to predict whether a record is labeled good or bad credit risk.

The project objectives are to:

- Explore a real-world-style tabular dataset and prepare it for machine learning.
- Train and compare Logistic Regression, Decision Tree, and Random Forest classifiers.
- Evaluate their predictions with common classification metrics and visualizations.
- Demonstrate single-applicant predictions through a CLI and a Streamlit form.

The positive class is **Bad Credit (`1`)**. These predictions demonstrate model behavior on a historical dataset; they are not a recommendation about an actual applicant or a real loan decision.

## Features

- Loads the original UCI German Credit data automatically when it is not already present.
- Explores the data in a Jupyter notebook.
- Preprocesses numeric and categorical features in scikit-learn pipelines.
- Trains and compares Logistic Regression, Decision Tree, and Random Forest classifiers.
- Reports Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Generates confusion matrices, a combined ROC curve, and tree-model feature-importance plots.
- Predicts credit risk through a command-line JSON interface or Streamlit form.
- Validates prediction inputs and displays a `Good Credit` or `Bad Credit` label and, when supported, the estimated bad-credit probability.

## Dataset

This project uses the original whitespace-separated `german.data` file from the **UCI Statlog (German Credit Data)** dataset:

- Official dataset page: <https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data>
- Direct download: <https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data>
- Dataset DOI: <https://doi.org/10.24432/C5NC77>
- UCI lists the dataset under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

The dataset contains **1,000 records, 20 input features, and one target column**. In the project pipeline, the 20 features are grouped into **7 numeric** and **13 categorical** columns. The project saves the downloaded source at `data/raw/german.data`; this raw file is excluded from Git by `.gitignore`.

### Input features

The feature names below are the names expected by this project's trained pipelines and prediction tools. Categorical inputs use the source dataset's codes. Consult the [UCI dataset page](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) for the original value definitions.

| # | Feature | Type | Description |
|---:|---|---|---|
| 1 | `checking_account_status` | Categorical | Status of the existing checking account. |
| 2 | `duration_months` | Numeric | Requested credit duration, in months. |
| 3 | `credit_history` | Categorical | Previous credit history and repayment record. |
| 4 | `purpose` | Categorical | Stated purpose of the credit. |
| 5 | `credit_amount` | Numeric | Requested credit amount. |
| 6 | `savings_account` | Categorical | Savings account or bonds category. |
| 7 | `employment_since` | Categorical | Employment-duration category. |
| 8 | `installment_rate` | Numeric / encoded level | Installment rate as a percentage of disposable income, represented by an integer level. |
| 9 | `personal_status_sex` | Categorical / sensitive | Historical personal-status and sex category. |
| 10 | `other_debtors` | Categorical | Whether another debtor or guarantor is recorded. |
| 11 | `residence_since` | Numeric / encoded level | Present-residence duration represented by an integer level. |
| 12 | `property` | Categorical | Recorded property category. |
| 13 | `age` | Numeric | Applicant's age in years. |
| 14 | `other_installment_plans` | Categorical | Other recorded installment-plan category. |
| 15 | `housing` | Categorical | Housing category. |
| 16 | `existing_credits` | Numeric | Number of existing credits at this bank. |
| 17 | `job` | Categorical | Historical job/occupation category. |
| 18 | `people_liable` | Numeric | Number of people the applicant is liable to support. |
| 19 | `telephone` | Categorical | Telephone status/category. |
| 20 | `foreign_worker` | Categorical / sensitive | Historical foreign-worker indicator. |

The labels and categories describe this historical dataset; they are not a recommendation to collect or use the same information in a real lending system.

### Target and label meanings

The original target column is `class`. UCI's encoding and this project's binary encoding are:

| Original label | Original meaning | Project target (`credit_risk`) |
|---:|---|---:|
| `1` | Good credit risk | `0` — Good Credit |
| `2` | Bad credit risk | `1` — Bad Credit |

This makes bad credit risk class `1`, the positive class for Precision, Recall, F1-score, and ROC-AUC calculations.

## Technologies

- **Python** — project language.
- **Pandas and NumPy** — data loading and tabular/numeric operations.
- **Scikit-learn** — preprocessing pipelines, train/test splitting, classifiers, and metrics.
- **Matplotlib and Seaborn** — evaluation visualizations.
- **Streamlit** — browser-based applicant form and prediction display.
- **Jupyter Notebook** — exploratory data analysis.
- **Joblib** — saving and loading fitted model pipelines.

Dependencies are listed in [`requirements.txt`](requirements.txt).

## Machine-learning workflow

1. **Load data:** `src/data_preprocessing.py` downloads the UCI source file if it is missing, reads its 20 features and target, and maps the target labels.
2. **Explore data:** `notebooks/credit_scoring_eda.ipynb` displays sample rows, dataset shape, missing-value counts, target balance, and numeric-feature distributions.
3. **Preprocess:** seven numeric features are median-imputed and standardized. Thirteen categorical features are most-frequent-imputed and one-hot encoded. These steps are kept inside scikit-learn pipelines.
4. **Split:** a stratified 80/20 train/test split uses `random_state=42` so the models use the same partitions and the class proportions remain similar.
5. **Train:** `src/train_model.py` trains all three classifiers using the shared preprocessing pipeline and saves their fitted pipelines in `models/`.
6. **Evaluate:** `src/evaluate_model.py` evaluates saved models on the held-out test partition, writes metrics to CSV, and generates plots under `outputs/`.
7. **Predict:** `src/predict.py` accepts a JSON applicant for command-line prediction. `app.py` provides a form that uses the same prediction function and the existing saved Random Forest pipeline.

Preprocessing is fitted on training data only, helping prevent test-set leakage. The dataset itself has no missing values, but imputers are included as defensive preprocessing. Tree-based models do not generally need scaling; this project uses the same preprocessing stages in each model pipeline.

### Algorithms

- **Logistic Regression** estimates class probabilities from weighted feature values. It provides a useful baseline.
- **Decision Tree** makes a sequence of feature-based decisions. It is intuitive, but an unconstrained tree can overfit; this project limits its depth and minimum leaf size.
- **Random Forest** combines predictions from many randomized decision trees. It can be more stable than one tree, though it is less straightforward to explain.

Current model settings are in `src/train_model.py`: Logistic Regression has `max_iter=1000`; the Decision Tree has `max_depth=5` and `min_samples_leaf=5`; and the Random Forest has 300 trees, `max_depth=10`, and `min_samples_leaf=2`. Each classifier uses `random_state=42`.

## Model performance

The table below is based on the current contents of [`outputs/metrics/model_metrics.csv`](outputs/metrics/model_metrics.csv). Values are displayed to six decimal places for readability; the CSV contains the stored values.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.780000 | 0.666667 | 0.533333 | 0.592593 | 0.804048 |
| Decision Tree | 0.675000 | 0.459016 | 0.466667 | 0.462810 | 0.670476 |
| Random Forest | 0.780000 | 0.750000 | 0.400000 | 0.521739 | 0.810714 |

These are results from one fixed stratified test split, not a guarantee of future performance. The Random Forest has the highest ROC-AUC and Precision in this run; Logistic Regression has higher Recall for the bad-credit class. Metric trade-offs matter, and no single value describes every kind of model error.

- **Accuracy:** fraction of all test predictions that are correct.
- **Precision:** among predictions of bad credit, fraction that are labeled bad credit.
- **Recall:** among examples labeled bad credit, fraction the model identifies as bad credit.
- **F1-score:** harmonic-mean summary of Precision and Recall.
- **ROC-AUC:** measures how well predicted scores rank bad-credit examples above good-credit examples across thresholds.

### Evaluation plots

Running `python -m src.evaluate_model` regenerates these artifacts:

| Artifact | What it shows |
|---|---|
| `outputs/confusion_matrices/logistic_regression.png` | Actual versus predicted labels for Logistic Regression. |
| `outputs/confusion_matrices/decision_tree.png` | Actual versus predicted labels for the Decision Tree. |
| `outputs/confusion_matrices/random_forest.png` | Actual versus predicted labels for the Random Forest. |
| `outputs/roc_curves/model_comparison.png` | ROC curves and AUC comparison for all three models. |
| `outputs/feature_importance/decision_tree.png` | Top 15 encoded features used by the Decision Tree. |
| `outputs/feature_importance/random_forest.png` | Top 15 encoded features used by the Random Forest. |
| `outputs/metrics/model_metrics.csv` | Stored model comparison metrics. |

Confusion-matrix rows are actual classes and columns are predicted classes. Feature importance describes how tree models use encoded features; it does not demonstrate causality, fairness, or that a feature is appropriate for real lending decisions.

## Streamlit web application

The web interface is in the root-level `app.py`. It loads the already-trained Random Forest and does not retrain a model when the app starts. The app reads categorical dropdown choices and numeric defaults from the saved model's fitted preprocessing pipeline.

The applicant form has inputs for all 20 model features: non-negative numeric fields use number inputs, and categorical fields use dropdowns with values observed by the saved model. On submission, the existing `predict_applicant` function validates the values and runs the saved preprocessing/model pipeline. The page displays **Good Credit** or **Bad Credit** and the model's estimated probability for class `1` (bad credit).

If `models/random_forest.joblib` is missing, the app displays a message telling the user to train the models first. The model probability is an estimate, not a guarantee or a real-world credit decision.

## Project structure

The tree below lists the actual project components. The raw dataset and trained model files are local generated artifacts ignored by Git; the other listed source, notebook, configuration, and evaluation files are project files.

```text
CodeAlpha_CreditScoringModel/
├── .gitignore
├── .vscode/
│   └── settings.json
├── app.py
├── data/
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       ├── .gitkeep
│       └── german.data                        [downloaded; ignored by Git]
├── models/
│   ├── .gitkeep
│   ├── decision_tree.joblib                   [generated; ignored by Git]
│   ├── logistic_regression.joblib             [generated; ignored by Git]
│   └── random_forest.joblib                   [generated; ignored by Git]
├── notebooks/
│   └── credit_scoring_eda.ipynb
├── outputs/
│   ├── confusion_matrices/
│   │   ├── .gitkeep
│   │   ├── decision_tree.png
│   │   ├── logistic_regression.png
│   │   └── random_forest.png
│   ├── feature_importance/
│   │   ├── .gitkeep
│   │   ├── decision_tree.png
│   │   └── random_forest.png
│   ├── metrics/
│   │   ├── .gitkeep
│   │   └── model_metrics.csv
│   └── roc_curves/
│       ├── .gitkeep
│       └── model_comparison.png
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── evaluate_model.py
│   ├── predict.py
│   └── train_model.py
├── README.md
└── requirements.txt
```

| Folder or file | Purpose |
|---|---|---|
| `.gitignore` | Excludes the raw download, generated model binaries, Python caches, local secrets, and temporary files. The named evaluation outputs are allowed by the current ignore rules. |
| `.vscode/settings.json` | Selects the VS Code virtual-environment manager. |
| `app.py` | Streamlit applicant form; loads the saved Random Forest and calls the existing prediction function. It does not retrain the model at startup. |
| `data/raw/` | Stores the original downloaded UCI dataset used by preprocessing. |
| `data/processed/` | Reserved for prepared data. The current pipeline preprocesses in memory and does not save files here. |
| `notebooks/credit_scoring_eda.ipynb` | Exploratory notebook for inspecting rows, missing values, target balance, and numeric distributions. |
| `src/__init__.py` | Marks `src` as a Python package so modules can be run with `python -m src...`. |
| `src/data_preprocessing.py` | Downloads and loads data, maps the target, defines preprocessing, and creates the stratified split. |
| `src/train_model.py` | Builds, trains, and saves the three preprocessing/model pipelines. |
| `src/evaluate_model.py` | Loads models, calculates metrics, and generates the CSV and visualization outputs. |
| `src/predict.py` | Validates applicant data and provides command-line prediction using a saved model. |
| `models/` | Holds the trained `.joblib` pipelines used by evaluation, CLI prediction, and Streamlit. Regenerate these with the training command if missing. |
| `outputs/` | Stores confusion matrices, the ROC comparison, tree feature-importance plots, and model metrics. |
| `requirements.txt` | Lists the Python dependencies for the notebook, model workflow, and web app. |
| `README.md` | Project documentation and usage guide. |

## Installation and execution (Windows PowerShell)

Use Python 3.10 or newer. The following commands clone the repository and run the project from its root directory.

### 1. Clone the repository and open the project directory

```powershell
git clone https://github.com/Bilal-Ahmad1011/CodeAlpha_CreditScoringModel.git
Set-Location -Path .\CodeAlpha_CreditScoringModel
```

### 2. Create and activate the virtual environment

```powershell
if (-not (Test-Path .\.venv\Scripts\Activate.ps1)) { py -m venv .venv }
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r .\requirements.txt
```

### 4. Train all three models

```powershell
python -m src.train_model
```

If `data/raw/german.data` is absent, training downloads it from UCI. The three fitted pipelines are saved to `models/`.

### 5. Evaluate the models and generate outputs

```powershell
python -m src.evaluate_model
```

This writes the metrics CSV, three confusion matrices, the combined ROC curve, and two feature-importance plots to `outputs/`.

### 6. Use the command-line prediction module

Check its options:

```powershell
python -m src.predict --help
```

Prepare `applicant.json` in the project root with exactly the 20 input feature names listed above. Use numeric JSON numbers for numeric features and category codes supported by the saved model for categorical features; do not include the target label. Then run:

Example input shape:

```json
{
  "checking_account_status": "A11",
  "duration_months": 6,
  "credit_history": "A34",
  "purpose": "A43",
  "credit_amount": 1169,
  "savings_account": "A65",
  "employment_since": "A75",
  "installment_rate": 4,
  "personal_status_sex": "A93",
  "other_debtors": "A101",
  "residence_since": 4,
  "property": "A121",
  "age": 67,
  "other_installment_plans": "A143",
  "housing": "A152",
  "existing_credits": 2,
  "job": "A173",
  "people_liable": 1,
  "telephone": "A192",
  "foreign_worker": "A201"
}
```

This demonstrates the input format only. The prediction module validates that categorical values are supported by the selected saved model.

```powershell
python -m src.predict --input .\applicant.json
```

The Random Forest is the default. To specify another saved model:

```powershell
python -m src.predict --input .\applicant.json --model .\models\logistic_regression.joblib
```

### 7. Run the Streamlit web application

Ensure `models/random_forest.joblib` exists. If it does not, run the training command above first. Then start the app from the project root:

```powershell
python -m streamlit run app.py
```

Streamlit opens the application in a browser. The app loads the saved Random Forest and does not retrain it at startup.

### 8. Check dependency consistency

```powershell
python -m pip check
```

### Optional: open the exploratory notebook

```powershell
jupyter notebook .\notebooks\credit_scoring_eda.ipynb
```

## Limitations and future improvements

### Limitations

- The dataset has only 1,000 records and dates from 1994; it does not represent modern lending populations.
- The target is a historical label, not a verified measure of a person's future ability to repay.
- Sensitive characteristics such as personal status/sex and foreign-worker status are present and can contribute to unfair outcomes.
- The metrics come from one stratified 80/20 split. The project does not currently use cross-validation or provide uncertainty estimates.
- UCI documents a misclassification cost matrix, but this implementation does not tune its classification threshold or optimize that matrix.
- A model prediction or feature-importance score does not establish cause and effect, fairness, or probability calibration.
- This is an educational example, not a deployed, legally reviewed, or appropriate real-world loan-approval system.

### Future improvements

- Add automated tests for data loading, input validation, model evaluation, and web interactions.
- Add cross-validation and tune hyperparameters using training data only.
- Compare thresholds using a validation set and an explicitly justified error-cost policy.
- Evaluate probability calibration and fairness impacts.
- Explore a larger, more recent, appropriately licensed dataset for research and learning.

## Dataset citation

Hofmann, H. (1994). *Statlog (German Credit Data).* UCI Machine Learning Repository. <https://doi.org/10.24432/C5NC77>. Dataset page: <https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data>.
