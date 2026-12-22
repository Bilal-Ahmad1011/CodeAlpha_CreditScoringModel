# Credit Scoring Model

A beginner-friendly classification project that compares Logistic Regression, a Decision Tree, and a Random Forest using the UCI Statlog German Credit dataset. It includes a reproducible preprocessing and training workflow, evaluation metrics and plots, and a command-line prediction module for one new applicant.

> **Educational use only.** This project is not suitable for real credit decisions. The dataset is small, historical, and contains sensitive attributes. Its predictions may reflect unfair patterns in the source data.

## Project objective

The objective is to use historical applicant information to predict the dataset's credit-risk label. In this project, the **positive class is bad credit risk (`1`)**. The models learn from labeled examples; they do not establish whether an individual is actually creditworthy in a real lending context.

## Dataset

The project uses the original, whitespace-separated `german.data` file from the **UCI Statlog (German Credit Data)** dataset:

- Official dataset page: <https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data>
- Direct data download: <https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data>
- Dataset DOI: <https://doi.org/10.24432/C5NC77>
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), as identified on the UCI page.

The dataset has **1,000 records, 20 input features, and one target column**. The verified source has 700 examples labeled good and 300 labeled bad, with no missing or duplicate records. The project downloads the source file to `data/raw/german.data` when it is needed and the file is not already present.

### Input features

These are the feature names used by the project, along with plain-language descriptions. Categorical values use the codes in the original UCI file; the full code definitions are available on the [UCI dataset page](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data).

| # | Project feature | Type | What it describes |
|---:|---|---|---|
| 1 | `checking_account_status` | Categorical | Status of the applicant's existing checking account. |
| 2 | `duration_months` | Numeric | Requested credit duration, in months. |
| 3 | `credit_history` | Categorical | Previous credit history and repayment record. |
| 4 | `purpose` | Categorical | Stated purpose of the credit. |
| 5 | `credit_amount` | Numeric | Requested credit amount. |
| 6 | `savings_account` | Categorical | Savings account or bond category. |
| 7 | `employment_since` | Categorical | How long the applicant has been employed. |
| 8 | `installment_rate` | Numeric | Installment rate as a percentage of disposable income (an encoded level). |
| 9 | `personal_status_sex` | Categorical and sensitive | Historical personal-status/sex category. |
| 10 | `other_debtors` | Categorical | Whether another debtor or guarantor is recorded. |
| 11 | `residence_since` | Numeric | Length of time at the current residence (an encoded level). |
| 12 | `property` | Categorical | Recorded property category. |
| 13 | `age` | Numeric | Applicant's age in years. |
| 14 | `other_installment_plans` | Categorical | Other recorded installment plans. |
| 15 | `housing` | Categorical | Housing category. |
| 16 | `existing_credits` | Numeric | Number of existing credits at this bank. |
| 17 | `job` | Categorical | Historical job/occupation category. |
| 18 | `people_liable` | Numeric | Number of people the applicant is liable to support. |
| 19 | `telephone` | Categorical | Telephone status/category. |
| 20 | `foreign_worker` | Categorical and sensitive | Historical foreign-worker indicator. |

These features describe the dataset; they are not a recommendation to collect or use the same information in a real lending system.

### Target and label encoding

The original target column is named `class` in the source data. UCI documents its labels as:

| Original label | Meaning | Project label (`credit_risk`) |
|---:|---|---:|
| `1` | Good credit risk | `0` |
| `2` | Bad credit risk | `1` |

The mapping is performed in `src/data_preprocessing.py`. Class `1` is therefore the positive class when the project reports precision, recall, F1-score, and ROC-AUC.

## Preprocessing and training

The shared preprocessing and split logic is in `src/data_preprocessing.py`.

1. The source file is read as 20 applicant features and one target column.
2. Original target labels are mapped from `1/2` to `0/1`.
3. The data is divided into training and test partitions using a **stratified 80/20 split** and `random_state=42`. Stratification keeps the class proportions similar between the partitions.
4. The seven numeric features are median-imputed and standardized. The 13 categorical features are most-frequent-imputed and one-hot encoded.
5. Preprocessing is inside each scikit-learn `Pipeline`, so imputers, scaling, and category encoding are fitted on training data—not the test set. This helps prevent data leakage.
6. Each model is trained on the same training partition. The fitted pipeline is saved as a `.joblib` file in `models/`.

The source dataset has no missing values, but imputers are included as a defensive preprocessing step. The Decision Tree and Random Forest also use the shared scaling step; tree models generally do not require scaling, but the project keeps preprocessing consistent.

## Algorithms

- **Logistic Regression** learns a weighted relationship between the input features and the probability of each class. It is a useful baseline and can be easier to interpret than an ensemble.
- **Decision Tree** learns a sequence of questions about feature values. It is intuitive, but an unconstrained tree can overfit. This project limits its depth and minimum leaf size.
- **Random Forest** trains many decision trees on randomized data/features and combines their predictions. This can improve stability over a single tree, though it is less straightforward to explain.

The current settings are implemented in `src/train_model.py`: Logistic Regression uses `max_iter=1000`; the Decision Tree uses `max_depth=5` and `min_samples_leaf=5`; and the Random Forest uses 300 trees, `max_depth=10`, and `min_samples_leaf=2`. All three classifiers use `random_state=42`.

## Evaluation metrics and current results

The evaluation script scores the saved models on the same held-out test partition. The metrics below are read from [`outputs/metrics/model_metrics.csv`](outputs/metrics/model_metrics.csv) and rounded to three decimal places for display.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.780 | 0.667 | 0.533 | 0.593 | 0.804 |
| Decision Tree | 0.675 | 0.459 | 0.467 | 0.463 | 0.670 |
| Random Forest | 0.780 | 0.750 | 0.400 | 0.522 | 0.811 |

These are the results from this project's current fixed train/test split, not a guarantee of future performance. The full stored values are in the CSV; rerunning training/evaluation can update the generated artifacts if code, data, or model settings change.

- **Accuracy** is the fraction of all test predictions that are correct.
- **Precision** for class `1` is the fraction of applicants predicted as bad risk that are labeled bad risk.
- **Recall** for class `1` is the fraction of applicants labeled bad risk that the model identifies.
- **F1-score** combines precision and recall using their harmonic mean.
- **ROC-AUC** measures how well the model ranks bad-risk examples above good-risk examples across probability thresholds. It uses predicted probabilities, not just the default class threshold.

No single metric tells the whole story. For example, the Random Forest has the highest ROC-AUC and precision in this split, while Logistic Regression has higher bad-risk recall. Which trade-off matters depends on the application and the cost of each type of mistake.

## Evaluation visualizations

Running `python -m src.evaluate_model` creates the following files:

- `outputs/confusion_matrices/logistic_regression.png`
- `outputs/confusion_matrices/decision_tree.png`
- `outputs/confusion_matrices/random_forest.png`
- `outputs/roc_curves/model_comparison.png`
- `outputs/feature_importance/decision_tree.png`
- `outputs/feature_importance/random_forest.png`
- `outputs/metrics/model_metrics.csv`

A **confusion matrix** compares actual and predicted labels; its rows are actual classes and its columns are predicted classes. The **ROC curve** compares true-positive and false-positive rates across thresholds for all three models. **Feature-importance plots** show the top 15 one-hot-encoded features used by the Decision Tree and Random Forest. Importance is not proof of cause and effect, fairness, or suitability for lending decisions.

These result images and the metrics CSV are kept eligible for GitHub by `.gitignore`; Python cache files and other unlisted generated files remain excluded.

## Project structure

`[GitHub]` means the file should be included in the submission. `[Local]` means it is generated or machine-specific and excluded by `.gitignore`. `[Optional]` identifies a component useful for development but not required to train/evaluate/predict.

```text
credit-scoring-model/
├── .gitignore                              [GitHub]
├── .vscode/
│   └── settings.json                       [GitHub; shared editor setting]
├── .venv/                                  [Local; Python environment]
├── data/
│   ├── raw/
│   │   ├── .gitkeep                        [GitHub; keeps the folder]
│   │   └── german.data                     [Local; downloaded, ignored]
│   └── processed/
│       └── .gitkeep                        [GitHub; reserved folder]
├── notebooks/
│   └── credit_scoring_eda.ipynb            [GitHub]
├── src/
│   ├── __init__.py                         [GitHub]
│   ├── data_preprocessing.py               [GitHub]
│   ├── train_model.py                      [GitHub]
│   ├── evaluate_model.py                   [GitHub]
│   └── predict.py                          [GitHub]
├── models/
│   ├── .gitkeep                            [GitHub; keeps the folder]
│   └── *_*.joblib                          [Local; trained model files]
├── outputs/
│   ├── confusion_matrices/
│   │   ├── .gitkeep                        [GitHub]
│   │   └── <model>.png                     [GitHub; evaluation result]
│   ├── roc_curves/
│   │   ├── .gitkeep                        [GitHub]
│   │   └── model_comparison.png             [GitHub; evaluation result]
│   ├── feature_importance/
│   │   ├── .gitkeep                        [GitHub]
│   │   └── <tree-model>.png                 [GitHub; evaluation result]
│   └── metrics/
│       ├── .gitkeep                        [GitHub]
│       └── model_metrics.csv                [GitHub; evaluation result]
└── requirements.txt                        [GitHub]
```

| Folder or file | Purpose, contents, and connection to the project | GitHub |
|---|---|---|
| `data/` | Holds dataset files used by preprocessing. `train_model.py` and `evaluate_model.py` get data through `data_preprocessing.py`. | Folder placeholders included |
| `data/raw/` | Stores the original downloaded UCI file. The loader reads it; the download function creates it if missing. | Keep the dataset file local; include `.gitkeep` |
| `data/processed/` | Reserved for future saved/cleaned data. The current pipeline preprocesses data in memory and does not write here. | Include `.gitkeep`; no processed data currently generated |
| `notebooks/` | Contains exploratory analysis and plots for learning. The notebook imports the shared loader from `src/`. | Include the notebook |
| `src/` | Python package with the data, training, evaluation, and prediction workflow. | Include source files |
| `src/__init__.py` | Marks `src` as a Python package so `python -m src.train_model` and related module commands work. | Include |
| `src/data_preprocessing.py` | Downloads/loads data, names the features, maps labels, defines preprocessing, and creates the shared split. Used by the other modules. | Include |
| `src/train_model.py` | Builds and fits all three preprocessing/model pipelines, then saves them to `models/`. | Include |
| `src/evaluate_model.py` | Loads the saved models, computes metrics on the held-out test data, and writes the CSV and plots to `outputs/`. | Include |
| `src/predict.py` | Validates one applicant's JSON fields, loads a saved pipeline, and returns a `Good`/`Bad` prediction and bad-risk probability. | Include |
| `models/` | Receives trained `.joblib` pipelines required by evaluation and prediction. Training recreates them. | Include `.gitkeep`; exclude model binaries |
| `outputs/` | Stores generated evaluation results. The named plots and metrics in the tree are useful submission evidence; evaluation regenerates them. | Include named plots and CSV |
| `requirements.txt` | Lists NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, joblib, and Jupyter dependencies. | Include |
| `README.md` | Explains the project, dataset, results, commands, limitations, and submission structure. | Include |
| `.gitignore` | Excludes the environment, raw data, model binaries, caches, secrets-file patterns, and temporary files, while allowing the final evaluation artifacts. | Include |
| `.venv/` | Local virtual environment containing installed Python packages. It is machine-specific and can be recreated from `requirements.txt`. | Exclude |
| `.vscode/settings.json` | Sets VS Code's default Python environment manager to `venv`; it contains no machine-specific interpreter path. | Include; optional for other editors |

The actual saved model files are `logistic_regression.joblib`, `decision_tree.joblib`, and `random_forest.joblib`. They are intentionally ignored because they can be regenerated with the training command and may depend on installed library versions.

## Installation and PowerShell commands

Use Python 3.10 or newer. In the commands below, replace the project path if you cloned the repository somewhere other than `D:\CodeAlpha_CreditScoringModel`.

### 1. Open the project directory

```powershell
Set-Location -Path "D:\CodeAlpha_CreditScoringModel"
```

### 2. Create and activate `.venv`

The first command creates the environment only if it does not exist. Activation is needed in each new PowerShell window.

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

This downloads the dataset if necessary and creates the three model files in `models/`.

### 5. Evaluate the models and generate plots

```powershell
python -m src.evaluate_model
```

This evaluates all three models and generates the confusion matrices, combined ROC curve, Decision Tree and Random Forest feature-importance plots, and metrics CSV listed above. There is no separate plot-generation module; rerun this evaluation command to regenerate them.

To list the generated plots:

```powershell
Get-ChildItem .\outputs\confusion_matrices, .\outputs\roc_curves, .\outputs\feature_importance
```

### 6. Check the prediction command

```powershell
python -m src.predict --help
```

### 7. Make a prediction from JSON

Save a JSON object with all 20 feature names as `applicant.json` in the project root. For example, this shows the required JSON shape and original categorical-code format:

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

This example is for input format only. Replace its values with the applicant values you intend to test. Numeric fields must be finite JSON numbers; categorical values must be string codes known to the selected trained model. The JSON must not include the target label.

Run the default Random Forest:

```powershell
python -m src.predict --input .\applicant.json
```

Select a different saved model if desired:

```powershell
python -m src.predict --input .\applicant.json --model .\models\logistic_regression.joblib
```

The output contains the predicted label (`Good` or `Bad`) and the estimated probability of bad risk. This is a model estimate, not a guarantee.

### 8. Check dependency conflicts

```powershell
python -m pip check
```

`No broken requirements found.` means pip did not detect dependency conflicts in the active environment.

### Optional: open the exploratory notebook

Jupyter is listed in `requirements.txt`. Once dependencies are installed, launch the notebook from the project root:

```powershell
jupyter notebook .\notebooks\credit_scoring_eda.ipynb
```

## Limitations and future improvements

### Current limitations

- The dataset has only 1,000 records and was created in 1994; it does not represent modern lending populations.
- The target is a historical label, not a verified measure of a person's future ability to repay.
- The data includes sensitive attributes such as personal status/sex and foreign-worker status. Their use can reproduce unfair patterns.
- The reported metrics use one stratified 80/20 split. Results can vary with a different sample or split; the project does not currently run cross-validation.
- The default prediction threshold is the classifier's default threshold. UCI also provides a cost matrix, but this implementation does not tune its threshold or optimize that matrix.
- Feature importance and predicted probabilities do not establish causality, fairness, or probability calibration.
- This is a local educational project, not a deployed or legally reviewed credit decision system.

### Possible future improvements

- Add automated unit and integration tests for data validation, training, and predictions.
- Use cross-validation and tune model hyperparameters on training data only.
- Compare threshold choices using a validation set and an explicitly chosen error-cost policy.
- Assess calibration and report class-specific metrics and uncertainty.
- Add fairness analysis and carefully justify whether sensitive or proxy features should be used.
- Evaluate on a larger, more recent, appropriately licensed dataset before considering any real-world research use.

## GitHub preparation

### What to include and exclude

The current `.gitignore` keeps local or reproducible items out of Git: `.venv/`, `data/raw/german.data`, generated `.joblib` model files, Python/editor caches, temporary files, `.env` files, and private-key/certificate files. It allows the project's final evaluation artifacts—the named PNG plots and `model_metrics.csv`—to be included as submission evidence.

The shared `.vscode/settings.json` is safe to include: it selects the VS Code virtual-environment manager and contains no absolute local path. Do not commit credentials if any are added in the future. A pattern-based scan of the current source, notebook, README, requirements, `.gitignore`, and VS Code files found no common hard-coded API-key/password assignments, bearer tokens, or private-key blocks. This is not a substitute for reviewing files before a public push.

### Suggested repository details

- **Repository name:** `codealpha-credit-scoring-model`
- **Description:** `A beginner-friendly credit-risk classification project comparing Logistic Regression, Decision Tree, and Random Forest on the UCI German Credit dataset.`

### Commands to upload manually

No GitHub repository or remote is configured automatically by this project. First create an **empty** repository on GitHub with the suggested name, then replace `YOUR-USERNAME` below with your GitHub username. Review `git status` before committing. The `.gitignore` rules exclude the raw dataset and model binaries.

```powershell
Set-Location -Path "D:\CodeAlpha_CreditScoringModel"
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Prepare CodeAlpha credit scoring submission"
git remote add origin "https://github.com/YOUR-USERNAME/codealpha-credit-scoring-model.git"
git push -u origin main
```

If Git needs your commit author details, configure your own Git name and email before committing. Do not put passwords, access tokens, or other credentials in the repository or remote URL.

## Citation

Hofmann, H. (1994). *Statlog (German Credit Data).* UCI Machine Learning Repository. <https://doi.org/10.24432/C5NC77>. Dataset page: <https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data>.
