# StayWise – Airbnb Nightly Price Prediction (AWS S3 + MLflow)

A reproducible machine-learning pipeline that predicts the nightly price of a vacation-rental listing.
The raw data is stored in **AWS S3**, the models are built with **scikit-learn, XGBoost and LightGBM**, and every
experiment is tracked and the best model is registered with **MLflow**.

**Dataset:** NYC Airbnb Open Data 2019 (`AB_NYC_2019_data.csv`) – 48,895 listings, 16 columns (see `docs/data_dictionary.docx`).

## Project overview and objectives
StayWise wants to help hosts set competitive prices. The goals of this project are to:
1. Store the raw dataset in an AWS S3 bucket and read it from Python with `boto3`.
2. Clean the data, handle missing values and outliers, and engineer new features.
3. Train and compare several regression models that predict the nightly price.
4. Log parameters, metrics and artifacts for every run in MLflow and register the best model in the Model Registry.

## Repository structure
```
staywise-price-prediction/
├── staywise_price_prediction.py   # whole pipeline: S3 upload/read -> preprocessing -> models -> MLflow -> registry
├── requirements.txt               # Python dependencies
├── .gitignore                     # excludes data, MLflow artifacts, secrets, environments
├── README.md                      # this file
└── docs/
    ├── data_dictionary.docx       # description of the dataset columns
    └── screenshots/               # MLflow UI screenshots used below
```

## Setup
```bash
# 1. Create and activate a virtual environment 
python -m venv .venv
.venv\Scripts\activate          

# 2. Install dependencies
pip install -r requirements.txt
```

**AWS configuration**
1. In S3, create a bucket (this project uses `staywise-airbnb-akashprajapati-2026`; the name is set at the top of the script – change `BUCKET` if you use another).
2. In IAM, create a user with S3 access and generate an access key.
3. Set your credentials as environment variables (never commit them):
```powershell
# Windows PowerShell
$env:AWS_ACCESS_KEY_ID="your_access_key"
$env:AWS_SECRET_ACCESS_KEY="your_secret_key"
$env:AWS_DEFAULT_REGION="us-east-1"      # must match your bucket's region
```
```bash


## Execution
```bash
# First run: uploads the CSV to s3://<bucket>/airbnb/raw_data/listings.csv, then trains and registers the best model
python staywise_price_prediction.py --csv AB_NYC_2019_data.csv

# Later runs: read the data already stored in S3
python staywise_price_prediction.py

# Open the MLflow UI (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Training takes roughly 5–10 minutes. The tracking store is a local SQLite file (`mlflow.db`) because the Model Registry requires a database backend.

## Workflow
```
S3 raw CSV --> clean + feature engineering --> 80/20 train/test split
          --> Pipeline[ColumnTransformer -> model] trained on log(price)
          --> 5-fold CV on train set + evaluation on test set
          --> MLflow run per model (params, metrics, plots, model)
          --> best model (lowest CV RMSE) registered as "staywise-price-predictor", alias "champion"
```

### Data cleaning and preprocessing
| Issue | Treatment |
|---|---|
| Prices of $0 and extreme maximum ($10,000) | Removed prices below $10 and above the 99th percentile (> $799) |
| `minimum_nights` up to 1,250 | Removed listings requiring more than 365 nights |
| `last_review` / `reviews_per_month` missing (~20%) | Missing means "never reviewed": `has_reviews` flag, reviews per month = 0, `days_since_last_review` feature |
| Missing `name` | `name_missing` flag and `name_length` feature |
| Identifier columns (`id`, `host_id`, `host_name`) | Dropped |
| Categorical fields | One-hot encoding for borough and room type; target encoding for the 221 neighbourhoods (fitted inside the pipeline, so no data leakage) |
| Skewed target | Models learn `log(1 + price)` and predictions are converted back to dollars |

**Engineered features:** distance to Times Square (haversine, km), listing-name length, multi-listing-host flag, log of minimum nights and number of reviews.
After cleaning, **48,396** listings remain.

### Models compared
Ridge regression (baseline), Random Forest, XGBoost and LightGBM. Models are compared by 5-fold cross-validation RMSE on the training set; the 20% test set is used only for final reporting.

## Results
Metrics are in US dollars on the held-out test set (9,680 listings).

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| **LightGBM** (registered) | **73.20** | 73.70 | 42.14 | 0.506 |
| XGBoost | 73.23 | 73.23 | 41.92 | 0.512 |
| Random Forest | 73.93 | 74.71 | 42.54 | 0.492 |
| Ridge (baseline) | 79.81 | 81.59 | 46.58 | 0.394 |



## Key insights and observations
- **Room type and location drive price.** Median price is $160 for an entire home, $70 for a private room and $45 for a shared room. By borough: Manhattan $149, Brooklyn $90, Queens and Staten Island $75, Bronx $65.
- **Distance to Midtown matters.** Distance to Times Square has the strongest correlation with price among the numeric features (r ≈ −0.33), stronger than any review-based feature.
- **Non-linear models clearly beat the linear baseline.** R² improves from 0.39 (Ridge) to about 0.51 and MAE drops from about $46.6 to about $42.
- **The top models are practically tied.** LightGBM, XGBoost and Random Forest are within about $0.7 CV RMSE of each other; LightGBM had the lowest CV RMSE and was registered as the champion.
- **Outlier handling was essential.** Raw prices reach $10,000 and would dominate a squared-error loss; trimming the top 1% and using a log-transformed target made training stable.
- **Limitations.** An R² of about 0.5 and a typical error of about $42 is reasonable for this dataset, which has no bedrooms, amenities, photos, seasonality or quality ratings. Prices are 2019 NYC asking prices and the model is not meant for luxury listings (> $799).
- **Next steps.** Add amenity/bedroom features if available, text features from listing names, hyper-parameter tuning (e.g. Optuna) and serving the `champion` model with `mlflow models serve`.
