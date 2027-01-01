import pandas as pd

REGION_COLUMNS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]

def headline_metrics(df):
    return {
        "games": int(len(df)),
        "global_sales": float(df["Global_Sales"].sum()),
        "average_sales": float(df["Global_Sales"].mean()),
        "publishers": int(df["Publisher"].nunique()),
        "platforms": int(df["Platform"].nunique()),
    }

def sales_by_genre(df):
    return (df.groupby("Genre", as_index=False)
              .agg(Titles=("Name", "count"),
                   Global_Sales=("Global_Sales", "sum"),
                   Average_Sales=("Global_Sales", "mean"))
              .sort_values("Global_Sales", ascending=False))

def sales_by_platform(df):
    return (df.groupby("Platform", as_index=False)
              .agg(Titles=("Name", "count"),
                   Global_Sales=("Global_Sales", "sum"))
              .sort_values("Global_Sales", ascending=False))

def yearly_sales(df):
    clean = df.dropna(subset=["Year"])
    return (clean.groupby("Year", as_index=False)["Global_Sales"]
                .sum().sort_values("Year"))

def regional_sales(df):
    return df[REGION_COLUMNS].sum().rename_axis("Region").reset_index(name="Sales")
