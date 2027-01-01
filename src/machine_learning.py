import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["Platform", "Genre", "Publisher", "Year"]
TARGET = "Global_Sales"

def train_sales_model(df):
    """Train a metadata-only model; regional sales are intentionally excluded."""
    model_df = df[FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
    X = model_df[FEATURES]
    y = model_df[TARGET]

    if len(model_df) < 30:
        raise ValueError("At least 30 usable rows are recommended to train the model.")

    categorical = ["Platform", "Genre", "Publisher"]
    numeric = ["Year"]

    preprocessor = ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical),
        ("numeric", SimpleImputer(strategy="median"), numeric)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5),
        "R2": float(r2_score(y_test, predictions)),
    }
    results = pd.DataFrame({
        "Actual global sales (millions)": y_test.values,
        "Predicted global sales (millions)": predictions
    })
    return pipeline, metrics, results
