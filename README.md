# Credit Scoring Model

A beginner-friendly machine-learning project that compares Logistic Regression, a Decision Tree, and a Random Forest on the UCI Statlog German Credit dataset. It provides data exploration, preprocessing, model training and evaluation, a command-line prediction tool, and a Streamlit web interface.

> **Educational use only.** This project is not suitable for real credit approval or other consequential decisions. The dataset is small, historical, and contains sensitive attributes.

## Project overview

The project demonstrates how classification models can learn from historical applicant records to predict the dataset's credit-risk label. The positive class is **Bad Credit (`1`)**. Users can inspect the data and model metrics, or enter an applicant's information in the web interface to see the saved Random Forest's predicted class and estimated probability of bad credit.

This is a learning demonstration, not a financial product or a recommendation about an actual applicant.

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

The dataset contains **1,000 records, 20 input features, and one target column**. The project saves the downloaded source at `data/raw/german.data`; this raw file is excluded from Git by `.gitignore`.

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

## Web application screenshots

The following image references use the requested relative paths. **The screenshot files are not currently present in this project.** The `screenshots/` directory contains only `.gitkeep`; add the real screenshots at the paths below to have them display on GitHub. No screenshots have been generated or fabricated.

### Application home

![Credit Scoring Streamlit application home screen](screenshots/app_home.png)

*Caption: Main applicant input form. Add the actual `screenshots/app_home.png` image to display it here.*

### Good Credit prediction

![Streamlit Good Credit prediction result](screenshots/good_credit.png)

*Caption: Example interface after a Good Credit prediction. Add the actual `screenshots/good_credit.png` image to display it here.*

### Bad Credit prediction

![Streamlit Bad Credit prediction result](screenshots/bad_credit.png)

*Caption: Example interface after a Bad Credit prediction. Add the actual `screenshots/bad_credit.png` image to display it here.*

## Project structure and GitHub files

`[GitHub]` indicates files intended for version control. `[Local / ignored]` indicates machine-specific, downloaded, or regeneratable files excluded by `.gitignore`. `[Add later]` indicates a screenshot path reserved for the real image you will provide.

```text
credit-scoring-model/
├── .git/                                      [Local Git metadata]
├── .gitignore                                 [GitHub]
├── .venv/                                     [Local / ignored Python environment]
├── .vscode/
│   └── settings.json                          [GitHub; shared VS Code setting]
├── app.py                                     [GitHub; Streamlit interface]
├── data/
│   ├── processed/
│   │   └── .gitkeep                           [GitHub; reserved folder]
│   └── raw/
│       ├── .gitkeep                           [GitHub; keeps folder]
│       └── german.data                        [Local / ignored UCI download]
├── models/
│   ├── .gitkeep                               [GitHub; keeps folder]
│   ├── decision_tree.joblib                   [Local / ignored trained model]
│   ├── logistic_regression.joblib             [Local / ignored trained model]
│   └── random_forest.joblib                   [Local / ignored trained model]
├── notebooks/
│   └── credit_scoring_eda.ipynb               [GitHub]
├── outputs/
│   ├── confusion_matrices/
│   │   ├── .gitkeep                           [GitHub]
│   │   ├── decision_tree.png                  [GitHub; generated result]
│   │   ├── logistic_regression.png             [GitHub; generated result]
│   │   └── random_forest.png                  [GitHub; generated result]
│   ├── feature_importance/
│   │   ├── .gitkeep                           [GitHub]
│   │   ├── decision_tree.png                  [GitHub; generated result]
│   │   └── random_forest.png                  [GitHub; generated result]
│   ├── metrics/
│   │   ├── .gitkeep                           [GitHub]
│   │   └── model_metrics.csv                  [GitHub; generated result]
│   └── roc_curves/
│       ├── .gitkeep                           [GitHub]
│       └── model_comparison.png                [GitHub; generated result]
├── screenshots/
│   ├── .gitkeep                               [GitHub; keeps folder]
│   ├── app_home.png                           [Add later; real screenshot]
│   ├── good_credit.png                        [Add later; real screenshot]
│   └── bad_credit.png                         [Add later; real screenshot]
├── src/
│   ├── __init__.py                            [GitHub]
│   ├── data_preprocessing.py                  [GitHub]
│   ├── evaluate_model.py                      [GitHub]
│   ├── predict.py                             [GitHub]
│   └── train_model.py                         [GitHub]
├── README.md                                  [GitHub]
└── requirements.txt                           [GitHub]
```

| Folder or file | Purpose and connection | GitHub status |
|---|---|---|
| `.git/` | Git's local repository metadata; it is created by Git and is not committed as a project file. | Local metadata |
| `.gitignore` | Prevents local environments, raw data, model binaries, caches, secrets, and temporary files from being staged; allows the named evaluation artifacts. | Include |
| `.venv/` | Local Python virtual environment with installed dependencies. Recreate it from `requirements.txt`. | Exclude |
| `.vscode/settings.json` | Selects VS Code's virtual-environment manager and has no machine-specific interpreter path. | Include; editor-specific |
| `app.py` | Loads the saved Random Forest, derives its feature choices, and invokes the prediction module for form submissions. | Include |
| `data/raw/` | Holds the original UCI dataset read by the preprocessing module. | Include `.gitkeep`; exclude dataset file |
| `data/processed/` | Reserved for prepared data; the current pipeline processes data in memory and does not write here. | Include `.gitkeep` |
| `notebooks/credit_scoring_eda.ipynb` | Loads the shared data loader and provides introductory exploratory analysis. | Include |
| `src/__init__.py` | Makes `src` a Python package for `python -m src...` commands. | Include |
| `src/data_preprocessing.py` | Downloads/loads data, defines feature groups and preprocessing, maps labels, and creates the shared train/test split. | Include |
| `src/train_model.py` | Builds and fits all three model pipelines and saves them under `models/`. | Include |
| `src/evaluate_model.py` | Loads saved pipelines, calculates metrics on the held-out partition, and generates CSV/plot results in `outputs/`. | Include |
| `src/predict.py` | Validates applicant input and predicts a Good/Bad label and bad-risk probability using a saved model; also provides the CLI. | Include |
| `models/` | Stores pipelines used by evaluation, CLI prediction, and Streamlit. Training recreates them. | Include `.gitkeep`; exclude `.joblib` files |
| `outputs/` | Contains confusion matrices, ROC plot, tree feature-importance plots, and the metrics CSV. | Include current named results |
| `screenshots/` | Reserved for actual Streamlit UI screenshots embedded above. Images have not yet been provided. | Include `.gitkeep`; add real PNGs later |
| `requirements.txt` | Lists the Python libraries needed for analysis, training, evaluation, notebook, and web app. | Include |
| `README.md` | Project documentation and run instructions. | Include |

`src/__pycache__/` may appear after Python runs. It is generated automatically and ignored by `.gitignore`; it is not required in the submission. The trained `.joblib` files and raw dataset can be recreated/downloaded locally, so they are excluded from GitHub.

## Installation and execution (Windows PowerShell)

Use Python 3.10 or newer. Replace the example path if the project is in another location.

### 1. Open the project and create/activate the virtual environment

```powershell
Set-Location -Path "D:\CodeAlpha_CreditScoringModel"
if (-not (Test-Path .\.venv\Scripts\Activate.ps1)) { py -m venv .venv }
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r .\requirements.txt
```

### 3. Train all three models

```powershell
python -m src.train_model
```

If `data/raw/german.data` is absent, training downloads it from UCI. The three fitted pipelines are saved to `models/`.

### 4. Evaluate the models and generate outputs

```powershell
python -m src.evaluate_model
```

This writes the metrics CSV, three confusion matrices, the combined ROC curve, and two feature-importance plots to `outputs/`.

### 5. Use the command-line prediction module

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

### 6. Run the Streamlit web application

Ensure `models/random_forest.joblib` exists. If it does not, run the training command above first. Then start the app from the project root:

```powershell
python -m streamlit run app.py
```

Streamlit opens the application in a browser. The app loads the saved Random Forest and does not retrain it at startup.

### 7. Check dependency consistency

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
