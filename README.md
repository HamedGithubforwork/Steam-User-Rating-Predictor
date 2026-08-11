# Steam User Rating Predictor

## Project Overview

This project predicts the percentage of positive Steam user reviews for a game using information available from its Steam store page. The project includes the full machine learning workflow from collecting Steam data to preprocessing features, training models, and comparing results.

The final processed dataset contains 15,450 games and 21 columns. The prediction target is `positive_review_percentage`.

## Project Pipeline

1. Collect game metadata and review summaries from Steam.
2. Save raw records in JSONL format so collection can resume without starting over.
3. Clean and transform the raw data into a modeling dataset.
4. Remove review count fields that would leak the target into the model.
5. Encode numeric, boolean, categorical, and multilabel features.
6. Split the data into training, validation, and test sets.
7. Train several regression models and compare MAE and RMSE.

## Features Used

The models use information such as price, release year, release month, supported operating systems, genres, categories, developer, publisher, minimum RAM, minimum storage, minimum CPU speed, and whether minimum or recommended PC requirements are available.

Review totals and other review outcome fields are removed from the feature set because they would leak information about the prediction target.

## Models Evaluated

The project compares multiple models including Linear Regression, Random Forest, XGBoost, LightGBM, Gradient Boosting, a shallow Decision Tree, and several simple baseline models.

The dataset is split into 10,814 training rows, 2,318 validation rows, and 2,318 test rows.

## Results

XGBoost achieved the best test RMSE at approximately `14.65`.

The full linear tabular model achieved the best test MAE at approximately `11.38`.

These models improved substantially over the simple mean and median baselines, which had test MAE values around `13.9` and `13.7` respectively.

Detailed model results are available in `results/metrics.csv`.

## Technologies Used

Python, pandas, NumPy, scikit learn, XGBoost, LightGBM, Beautiful Soup, Requests, and tqdm.

## Project Structure

`collect_data.py` collects Steam store metadata and review summaries.

`preprocess.py` cleans the raw data, extracts useful features, removes leakage fields, and creates the model input dataset.

`train.py` builds preprocessing pipelines, trains regression models, and evaluates them.

`config.py` stores shared project settings.

`utils.py` contains reusable preprocessing and evaluation helpers.

`data/processed/model_input.csv` contains the processed modeling dataset.

`results/metrics.csv` contains the model comparison results.

## Setup

Install the required packages with:

```bash
pip install -r requirements.txt
```

The raw Steam dataset is tracked with Git LFS. If you want the raw data when cloning the repository, install Git LFS first:

```bash
git lfs install
git clone https://github.com/HamedGithubforwork/Steam-User-Rating-Predictor.git
```

## Running the Project

To preprocess the included raw Steam data:

```bash
python preprocess.py --input data/raw/steam_raw.jsonl --min-total-reviews 20
```

To train and evaluate the models:

```bash
python train.py --input data/processed/model_input.csv --output-dir results
```

The data collection script can also gather new Steam data. Full collection requires a Steam API key stored in the `STEAM_API_KEY` environment variable. A small manual test can be run with selected Steam app IDs:

```bash
python collect_data.py --manual-appids 570,730,440
```

## Author

Hamed Vasheghani Farahani
