from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "Name", "Platform", "Year", "Genre", "Publisher",
    "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"
}

def load_sales_data(uploaded_file=None, default_path="data/vgsales.csv"):
    """Load Kaggle-style video game sales data and normalize its columns."""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        path = Path(default_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find {path}. Upload a CSV or add the Kaggle dataset."
            )
        df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    df = df.copy()
    for col in ["Year", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Name"] = df["Name"].fillna("Unknown title").astype(str)
    df["Platform"] = df["Platform"].fillna("Unknown").astype(str)
    df["Genre"] = df["Genre"].fillna("Unknown").astype(str)
    df["Publisher"] = df["Publisher"].fillna("Unknown").astype(str)

    df = df.dropna(subset=["Global_Sales"])
    df = df[df["Global_Sales"] >= 0]
    df = df.drop_duplicates(subset=["Name", "Platform", "Year", "Publisher"])
    df["Year"] = df["Year"].round().astype("Int64")
    return df.reset_index(drop=True)
