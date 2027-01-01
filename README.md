# GameMarket Analytics

An interactive Python data-science portfolio project for exploring historical video game sales and evaluating a machine-learning model.

## Features

- CSV ingestion, validation, and basic cleaning
- KPI summary and regional sales analysis
- Genre and platform comparisons
- Historical sales trend visualization
- Random Forest regression using game metadata
- Interactive Streamlit dashboard and filtered CSV export

## Quick start

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app starts with a small synthetic demo dataset. Upload the Kaggle dataset to analyze real historical data.

## Dataset

Download the [Video Game Sales dataset on Kaggle](https://www.kaggle.com/datasets/gregorut/videogamesales) and upload `vgsales.csv` through the dashboard.

The expected columns are:

`Name, Platform, Year, Genre, Publisher, NA_Sales, EU_Sales, JP_Sales, Other_Sales, Global_Sales`

Sales values in this dataset are in millions of units.

## Machine-learning approach

The baseline portfolio model is a Random Forest regressor using platform, genre, publisher, and release year. Regional sales are deliberately excluded because global sales are calculated from regional sales; including them would leak information from the target.

The current evaluation uses a random train/test split. This is useful for a quick demonstration, but it does not prove the model can forecast future releases. A stronger next step is a chronological split by release year and comparison against a mean or median baseline.

## Suggested portfolio improvements

1. Add a chronological evaluation and compare MAE/RMSE with a baseline.
2. Add model feature-importance analysis.
3. Add unit tests for data cleaning and aggregation.
4. Add screenshots and a short demo GIF to the repository.
5. Add a discussion of dataset limitations and survivorship / reporting bias.

## Important limitations

The Kaggle dataset is historical and does not represent the entire modern game market. Sales figures, coverage, and release-year completeness vary. Correlation in this dataset should not be interpreted as causation, and this model should not be used as an investment or commercial decision tool.
