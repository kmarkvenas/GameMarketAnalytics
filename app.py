import streamlit as st
import pandas as pd
from src.data_loader import load_sales_data
from src.analysis import (
    headline_metrics, sales_by_genre, sales_by_platform,
    yearly_sales, regional_sales
)
from src.machine_learning import train_sales_model
from src.visualization import bar_chart, line_chart

st.set_page_config(page_title="GameMarket Analytics", page_icon="🎮", layout="wide")
st.title("🎮 GameMarket Analytics")
st.caption("Explore historical video game sales, compare markets, and test a machine-learning sales model.")

#with st.sidebar:
#    st.header("Data")
#    uploaded = st.file_uploader("Upload a Kaggle-style video game sales CSV", type=["csv"])
#    st.caption("Expected columns: Name, Platform, Year, Genre, Publisher, regional sales, Global_Sales.")
#    st.divider()
#    st.caption("The included demo dataset is synthetic. Replace it with the Kaggle dataset for real analysis.")

try:
    #df = load_sales_data(uploaded)
    df = load_sales_data()
except Exception as exc:
    st.error(f"Unable to load data: {exc}")
    st.stop()

with st.sidebar:
    #st.success(f"Loaded {len(df):,} records")
    genres = ["All"] + sorted(df["Genre"].dropna().unique().tolist())
    selected_genre = st.selectbox("Filter genre", genres)
    platforms = ["All"] + sorted(df["Platform"].dropna().unique().tolist())
    selected_platform = st.selectbox("Filter platform", platforms)

filtered = df.copy()
if selected_genre != "All":
    filtered = filtered[filtered["Genre"] == selected_genre]
if selected_platform != "All":
    filtered = filtered[filtered["Platform"] == selected_platform]

metrics = headline_metrics(filtered)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Titles", f"{metrics['games']:,}")
c2.metric("Global sales", f"{metrics['global_sales']:,.1f}M")
c3.metric("Average sales / title", f"{metrics['average_sales']:.2f}M")
c4.metric("Platforms", f"{metrics['platforms']:,}")

overview, genres_tab, platforms_tab, ml_tab, data_tab = st.tabs([
    "Market overview", "Genre analysis", "Platform analysis", "Machine learning", "Data"
])

with overview:
    st.subheader("Global sales over time")
    yearly = yearly_sales(filtered)
    if not yearly.empty:
        st.pyplot(line_chart(yearly, "Year", "Global_Sales",
                             "Global video game sales by release year",
                             "Release year", "Global sales (millions)"))
    else:
        st.info("No release-year data available for this filter.")
    st.subheader("Sales by region")
    region = regional_sales(filtered)
    st.bar_chart(region.set_index("Region")["Sales"])
    st.caption("Sales are reported in millions of units in the source dataset.")

with genres_tab:
    st.subheader("Genre performance")
    genre_summary = sales_by_genre(filtered)
    st.dataframe(genre_summary, use_container_width=True, hide_index=True)
    st.pyplot(bar_chart(genre_summary, "Genre", "Global_Sales",
                        "Total global sales by genre", "Genre",
                        "Global sales (millions)"))

with platforms_tab:
    st.subheader("Platform performance")
    platform_summary = sales_by_platform(filtered).head(15)
    st.dataframe(platform_summary, use_container_width=True, hide_index=True)
    st.pyplot(bar_chart(platform_summary, "Platform", "Global_Sales",
                        "Top 15 platforms by global sales", "Platform",
                        "Global sales (millions)"))

with ml_tab:
    st.subheader("Predicting global sales from game metadata")
    st.info(
        "The model uses platform, genre, publisher, and release year. "
        "Regional sales are excluded because they are components of global sales "
        "and would create target leakage."
    )
    if st.button("Train / evaluate Random Forest model"):
        with st.spinner("Training model..."):
            try:
                model, scores, results = train_sales_model(df)
                a, b, c = st.columns(3)
                a.metric("MAE", f"{scores['MAE']:.3f}M")
                b.metric("RMSE", f"{scores['RMSE']:.3f}M")
                c.metric("R²", f"{scores['R2']:.3f}")
                st.write("First 20 test-set predictions")
                st.dataframe(results.head(20), use_container_width=True, hide_index=True)
                st.caption("Metrics are from a random holdout split, not a future-year test. "
                           "Treat results as exploratory, not as a reliable commercial forecast.")
            except Exception as exc:
                st.error(f"Model training failed: {exc}")

with data_tab:
    st.subheader("Cleaned dataset preview")
    st.dataframe(filtered.head(500), use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered data as CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_video_game_sales.csv",
        mime="text/csv"
    )
