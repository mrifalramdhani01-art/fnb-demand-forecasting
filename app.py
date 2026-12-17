import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="F&B Forecasting", layout="wide")
st.title("F&B Demand Forecasting Dashboard")

st.sidebar.header("Configuration")
days = st.sidebar.selectbox("Forecast Period", [7, 14, 30])

@st.cache_data
def generate_data():
    dates = pd.date_range("2025-01-01", periods=365)
    rows = []
    for sku in ["Coffee", "Latte", "Matcha", "Croissant"]:
        for date in dates:
            qty = max(0, int(
                30 + 10 * np.sin(date.dayofweek / 7 * 2 * np.pi)
                + 5 * np.sin(date.dayofyear / 365 * 2 * np.pi)
                + np.random.normal(0, 4)
            ))
            rows.append([date, sku, qty])
    return pd.DataFrame(rows, columns=["date", "sku", "sales_qty"])

df = generate_data()
df["dayofweek"] = df["date"].dt.dayofweek
df["dayofyear"] = df["date"].dt.dayofyear
df["month"] = df["date"].dt.month

sku = st.selectbox("Select Product", df["sku"].unique())
data = df[df["sku"] == sku].copy()

X = data[["dayofweek", "dayofyear", "month"]]
y = data["sales_qty"]

split = int(len(data) * 0.8)
model = LGBMRegressor(n_estimators=100, verbosity=-1)
model.fit(X.iloc[:split], y.iloc[:split])

pred = model.predict(X.iloc[split:])
wape = np.abs(y.iloc[split:].values - pred).sum() / max(
    y.iloc[split:].sum(), 1
) * 100

future_dates = pd.date_range(
    df["date"].max() + pd.Timedelta(days=1), periods=days
)
future = pd.DataFrame({
    "dayofweek": future_dates.dayofweek,
    "dayofyear": future_dates.dayofyear,
    "month": future_dates.month
})
forecast = model.predict(future).clip(0)

c1, c2, c3 = st.columns(3)
c1.metric("Historical Sales", f"{y.sum():,.0f}")
c2.metric("Average Daily Sales", f"{y.mean():.1f}")
c3.metric("Validation WAPE", f"{wape:.1f}%")

result = pd.DataFrame({
    "Date": future_dates,
    "Product": sku,
    "Forecast Quantity": np.round(forecast).astype(int)
})

st.subheader("Historical Sales")
st.plotly_chart(
    px.line(data, x="date", y="sales_qty", title="Daily Sales"),
    use_container_width=True
)

st.subheader("Forecast")
st.dataframe(result, use_container_width=True)
st.download_button(
    "Download Forecast CSV",
    result.to_csv(index=False),
    "forecast.csv",
    "text/csv"
)
