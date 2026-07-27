from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


# Configuration Constants
RANDOM_STATE = 42
DATA_PATH = Path(__file__).with_name("kc_house_data.csv")

st.set_page_config(
    page_title="House Price Predictor",
    page_icon=":house:",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 1.4rem;
        max-width: 1240px;
    }
    div[data-testid="stMetric"] {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 12px 14px;
        background: #ffffff;
    }
    .prediction-panel {
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 18px 20px;
        background: #f8fafc;
    }
    .small-note {
        color: #64748b;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(f"Dataset not found: {DATA_PATH}")
        st.stop()

    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    clean = data.copy()
    clean = clean.drop_duplicates()

    valid_structure = (
        (clean["price"] > 0)
        & (clean["bedrooms"].between(1, 10))
        & (clean["bathrooms"] > 0)
        & (clean["sqft_living"] > 0)
        & (clean["sqft_lot"] > 0)
    )
    clean = clean.loc[valid_structure].copy()

    def iqr_filter(frame: pd.DataFrame, column: str, multiplier: float = 1.5) -> pd.Series:
        q1 = frame[column].quantile(0.25)
        q3 = frame[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        return frame[column].between(lower, upper)

    outlier_mask = iqr_filter(clean, "price") & iqr_filter(clean, "sqft_living")
    return clean.loc[outlier_mask].copy()


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    features = data.copy()
    features["sale_year"] = features["date"].dt.year
    features["sale_month"] = features["date"].dt.month
    features["house_age"] = features["sale_year"] - features["yr_built"]
    features["was_renovated"] = (features["yr_renovated"] > 0).astype(int)
    features["years_since_renovation"] = np.where(
        features["yr_renovated"] > 0,
        features["sale_year"] - features["yr_renovated"],
        0,
    )
    features["has_basement"] = (features["sqft_basement"] > 0).astype(int)
    features["living_lot_ratio"] = features["sqft_living"] / features["sqft_lot"]
    features["price_per_sqft"] = features["price"] / features["sqft_living"]
    return features


@st.cache_resource(show_spinner="Training XGBoost model...")
def train_model(data: pd.DataFrame) -> tuple[Pipeline, dict[str, float], pd.DataFrame, pd.DataFrame]:
    model_df = engineer_features(clean_data(data))

    excluded = ["id", "date", "price", "price_per_sqft"]
    x = model_df.drop(columns=excluded)
    y = model_df["price"]

    categorical_features = ["zipcode"]
    numeric_features = [column for column in x.columns if column not in categorical_features]

    numeric_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=600,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=1.0,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "clean_rows": len(model_df),
    }

    diagnostics = pd.DataFrame(
        {
            "actual_price": y_test,
            "predicted_price": predictions,
        }
    )
    diagnostics["absolute_error"] = (
        diagnostics["actual_price"] - diagnostics["predicted_price"]
    ).abs()

    return pipeline, metrics, model_df, diagnostics


def money(value: float) -> str:
    return f"${value:,.0f}"


raw_df = load_data()
model, model_metrics, prepared_df, diagnostics_df = train_model(raw_df)

zipcode_profile = (
    prepared_df.groupby("zipcode")
    .agg(
        lat=("lat", "median"),
        long=("long", "median"),
        sqft_living15=("sqft_living15", "median"),
        sqft_lot15=("sqft_lot15", "median"),
        average_price=("price", "mean"),
        records=("price", "size"),
    )
    .reset_index()
    .sort_values("zipcode")
)

st.title("King County House Price Predictor")
st.caption("Interactive XGBoost regression app for the 6CS030 Big Data Analytics project.")

metrics_columns = st.columns(4)
metric_cols[0].metric("Clean Records", f"{model_metrics['clean_rows']:,.0f}")
metrics_columns[1].metric("Test MAE", money(model_metrics["MAE"]))
metrics_columns[2].metric("Test RMSE", money(model_metrics["RMSE"]))
metrics_columns[3].metric("Test R2", f"{model_metrics['R2']:.3f}")

st.divider()

input_col, result_col = st.columns([0.92, 1.08], gap="large")

with input_col:
    st.subheader("House Details")

    selected_zipcode = st.selectbox(
        "Zipcode",
        options=zipcode_profile["zipcode"].astype(int).tolist(),
        index=0,
    )
    zip_defaults = zipcode_profile.loc[
        zipcode_profile["zipcode"] == selected_zipcode
    ].iloc[0]

    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 0.5, 8.0, 2.0, step=0.25)
    floors = st.slider("Floors", 1.0, 3.5, 1.0, step=0.5)

    sqft_living = st.number_input(
        "Living Area (sqft)", min_value=290, max_value=14000, value=1800, step=50
    )
    sqft_lot = st.number_input(
        "Lot Area (sqft)", min_value=520, max_value=1_700_000, value=7500, step=100
    )
    sqft_above = st.number_input(
        "Above-ground Area (sqft)",
        min_value=290,
        max_value=14000,
        value=min(1800, sqft_living),
        step=50,
    )
    sqft_basement = st.number_input(
        "Basement Area (sqft)",
        min_value=0,
        max_value=5000,
        value=max(0, sqft_living - sqft_above),
        step=50,
    )

    condition = st.slider("Condition", 1, 5, 3)
    grade = st.slider("Construction Grade", 1, 13, 7)
    view = st.slider("View Score", 0, 4, 0)
    waterfront = st.toggle("Waterfront property", value=False)

    year_cols = st.columns(3)
    with year_cols[0]:
        yr_built = st.number_input("Year Built", 1900, 2015, 1980, step=1)
    with year_cols[1]:
        yr_renovated = st.number_input("Year Renovated", 0, 2015, 0, step=1)
    with year_cols[2]:
        sale_year = st.number_input("Sale Year", 2014, 2026, 2015, step=1)

    sale_month = st.slider("Sale Month", 1, 12, 6)

    location_cols = st.columns(2)
    with location_cols[0]:
        lat = st.number_input(
            "Latitude",
            min_value=47.0,
            max_value=48.0,
            value=float(zip_defaults["lat"]),
            step=0.001,
            format="%.4f",
        )
    with location_cols[1]:
        long = st.number_input(
            "Longitude",
            min_value=-123.0,
            max_value=-121.0,
            value=float(zip_defaults["long"]),
            step=0.001,
            format="%.4f",
        )

    sqft_living15 = st.number_input(
        "Neighbour Living Area 15 (sqft)",
        min_value=399,
        max_value=7000,
        value=int(zip_defaults["sqft_living15"]),
        step=50,
    )
    sqft_lot15 = st.number_input(
        "Neighbour Lot Area 15 (sqft)",
        min_value=651,
        max_value=900000,
        value=int(zip_defaults["sqft_lot15"]),
        step=100,
    )

house_age = max(0, sale_year - yr_built)
years_since_renovation = max(0, sale_year - yr_renovated) if yr_renovated else 0

input_record = pd.DataFrame(
    [
        {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": int(waterfront),
            "view": view,
            "condition": condition,
            "grade": grade,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "yr_built": yr_built,
            "yr_renovated": yr_renovated,
            "zipcode": selected_zipcode,
            "lat": lat,
            "long": long,
            "sqft_living15": sqft_living15,
            "sqft_lot15": sqft_lot15,
            "sale_year": sale_year,
            "sale_month": sale_month,
            "house_age": house_age,
            "was_renovated": int(yr_renovated > 0),
            "years_since_renovation": years_since_renovation,
            "has_basement": int(sqft_basement > 0),
            "living_lot_ratio": sqft_living / sqft_lot,
        }
    ]
)

predicted_price = float(model.predict(input_record)[0])
zip_average = float(zip_defaults["average_price"])
price_per_sqft = predicted_price / sqft_living

with result_col:
    st.subheader("Prediction")
    st.markdown(
        f"""
        <div class="prediction-panel">
            <div class="small-note">Estimated sale price</div>
            <h1>{money(predicted_price)}</h1>
            <div class="small-note">Estimated price per sqft: {money(price_per_sqft)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    compare_cols = st.columns(3)
    compare_cols[0].metric("Zipcode Average", money(zip_average))
    compare_cols[1].metric("Difference", money(predicted_price - zip_average))
    compare_cols[2].metric("House Age", f"{house_age} years")

    st.subheader("Market Context")
    context_df = prepared_df.loc[prepared_df["zipcode"] == selected_zipcode].copy()
    fig = px.histogram(
        context_df,
        x="price",
        nbins=35,
        title=f"Historical Prices in Zipcode {selected_zipcode}",
        labels={"price": "Sale Price"},
        color_discrete_sequence=["#2A9D8F"],
    )
    fig.add_vline(
        x=predicted_price,
        line_width=3,
        line_dash="dash",
        line_color="#E76F51",
        annotation_text="Prediction",
    )
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Model Diagnostics")
    diagnostic_sample = diagnostics_df.sample(
        min(1200, len(diagnostics_df)), random_state=RANDOM_STATE
    )
    diag_fig = px.scatter(
        diagnostic_sample,
        x="actual_price",
        y="predicted_price",
        opacity=0.45,
        labels={
            "actual_price": "Actual Price",
            "predicted_price": "Predicted Price",
        },
        color_discrete_sequence=["#457B9D"],
    )
    min_axis = min(diagnostic_sample["actual_price"].min(), diagnostic_sample["predicted_price"].min())
    max_axis = max(diagnostic_sample["actual_price"].max(), diagnostic_sample["predicted_price"].max())
    diag_fig.add_shape(
        type="line",
        x0=min_axis,
        y0=min_axis,
        x1=max_axis,
        y1=max_axis,
        line=dict(color="#E76F51", dash="dash"),
    )
    diag_fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(diag_fig, width="stretch")

st.divider()

with st.expander("Prediction input sent to the model"):
    st.dataframe(input_record, width="stretch")

with st.expander("Dataset and modelling notes"):
    st.write(
        """
        The app uses the King County house sales dataset, cleans duplicate/anomalous/outlier records,
        engineers the same project features used in the notebook, and trains an XGBoost regression
        model. The notebook remains the full technical appendix for EDA, baseline Linear Regression,
        Random Forest comparison, XGBoost tuning, and report evidence.
        """
    )
