# Big Data Analytics for House Price Prediction

This project contains the Part B code appendix for the 6CS030 Big Data portfolio. The notebook follows the assessment pipeline for a data analysis topic and the house price prediction requirements from the project document.

## Project Structure

- **bigdata_house.ipynb** - Reproducible notebook covering data loading, EDA, cleaning, feature engineering, modelling, evaluation, and prediction examples
- **app.py** - Streamlit web application for entering house details and predicting the sale price with a trained XGBoost model
- **kc_house_data.csv** - King County house sales dataset used by the notebook
- **requirements.txt** - Python package dependencies for the notebook and web app
- **report/** - Project documentation and literature review

## Installation

1. Clone this repository:
   ```bash
   git clone git@github.com:prakashrawat12/House_price_predication.git
   cd House_price_predication
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Notebook Evidence for Part A Report

Use the notebook outputs as technical support for these report sections:

- **Methodology:** Data acquisition, cleaning, feature engineering, train/test split, and model training pipeline
- **Result and Discussion:** Descriptive statistics, missing-value summary, visualisations, model comparison table, tuned XGBoost metrics, residual plots, and feature importance chart
- **Conclusion:** The final summary cell reports row counts, removed records, best model, error metrics, R-squared, and the most influential predictive features

## Reproducibility

### Google Colab Setup

In Google Colab, place the dataset at:

```text
/content/drive/MyDrive/Bigdata/kc_house_data.csv
```

The notebook also falls back to the local project copy:

```text
kc_house_data.csv
```

Run the cells from top to bottom. XGBoost is installed automatically if it is missing.

## Streamlit Web Application

Run the prediction GUI from the project folder:

```bash
streamlit run app.py
```

### Application Features

The app provides:

- **Interactive Input Panel:** Enter house details including bedrooms, bathrooms, square footage, condition, grade, location coordinates, and more
- **Price Prediction:** Get instant price estimates with price-per-square-foot breakdown
- **Market Analysis:** Compare predictions against zipcode historical averages
- **Visual Diagnostics:** View model performance with actual vs. predicted scatter plots
- **Historical Context:** Explore price distributions for selected zipcodes

## Dataset

The King County House Sales dataset includes properties sold between May 2014 and May 2015. Features include:

- Property attributes (bedrooms, bathrooms, square footage)
- Location data (zipcode, latitude, longitude)
- Quality indicators (condition, grade, view)
- Historical information (year built, year renovated)

## Model Details

- **Algorithm:** XGBoost Regressor
- **Features:** 25+ engineered features including house age, renovation status, basement presence, and living-to-lot ratios
- **Validation:** 80/20 train-test split with comprehensive error metrics

## Development Timeline

This project was developed incrementally following industry best practices:

- **2026-07-27:** Initialize house price prediction project structure
- **2026-07-27:** Add dataset loading and initial data inspection
- **2026-07-29:** Implement data cleaning for missing values and duplicate records
- **2026-07-29:** Handle outliers using IQR and statistical methods
- **2026-07-30:** Perform exploratory data analysis with summary statistics
- **2026-07-30:** Add correlation analysis and feature distribution visualizations
- **2026-08-01:** Implement feature engineering for numerical variables
- **2026-08-01:** Encode categorical features using one-hot and label encoding
- **2026-08-02:** Prepare training and testing datasets
- **2026-08-02:** Build preprocessing pipeline with feature scaling
- **2026-08-04:** Implement baseline XGBoost regression model
- **2026-08-04:** Add hyperparameter tuning using RandomizedSearchCV
- **2026-08-05:** Optimize XGBoost model with cross-validation
- **2026-08-07:** Evaluate model using RMSE, MAE, and R² metrics
- **2026-08-07:** Implement prediction diagnostics with residual analysis
- **2026-08-09:** Refactor training pipeline and improve code organization
- **2026-08-10:** Finalize house price prediction workflow and update documentation

## License

This project is part of academic coursework for 6CS030 Big Data Analytics.
