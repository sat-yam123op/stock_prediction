import os
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="LSTM Stock Predictor", layout="wide")
st.title("📈 LSTM Stock Price Predictor")

# -----------------------------
# LOAD MODEL (ONLY MODEL — scaler not reused)
# -----------------------------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "stock_model.keras")

@st.cache_resource
def load_lstm():
    return load_model(MODEL_PATH)

model = load_lstm()

# -----------------------------
# USER INPUT
# -----------------------------
stock = st.text_input(
    "Enter Stock Ticker (Yahoo Finance format)",
    "POWERGRID.NS"
)

col1, col2 = st.columns(2)
start_date = col1.date_input("Start Date", pd.to_datetime("2015-01-01"))
end_date = col2.date_input("End Date", pd.to_datetime("today"))

# -----------------------------
# DATA DOWNLOAD
# -----------------------------
@st.cache_data
def load_data(ticker, start, end):
    return yf.download(ticker, start=start, end=end, auto_adjust=True)

# -----------------------------
# MAIN ACTION
# -----------------------------
if st.button("Predict Next Day Price"):

    df = load_data(stock, start_date, end_date)

    if df is None or len(df) < 150:
        st.error("❌ Not enough data (need at least 150 rows)")
        st.stop()

    st.subheader("Raw Data Preview")
    st.dataframe(df.tail())

    close_df = df[['Close']]

    # -----------------------------
    # RUNTIME SCALER (PER STOCK)
    # -----------------------------
    runtime_scaler = MinMaxScaler()
    scaled = runtime_scaler.fit_transform(close_df)

    # -----------------------------
    # CREATE WINDOW
    # -----------------------------
    window = 100
    last_window = scaled[-window:]
    x_input = np.array([last_window])

    # -----------------------------
    # PREDICT
    # -----------------------------
    pred_scaled = model.predict(x_input, verbose=0)
    pred_price = runtime_scaler.inverse_transform(pred_scaled)[0][0]

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.subheader("📌 Predicted Next Day Close Price")
    st.success(f"₹ {pred_price:,.2f}")

    # -----------------------------
    # PRICE CHART
    # -----------------------------
    st.subheader("📊 Last 200 Days Close Price")

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(close_df.tail(200), label="Close Price")
    ax.axhline(pred_price, linestyle="--", label="Predicted Next")
    ax.legend()
    st.pyplot(fig)

    # -----------------------------
    # MOVING AVERAGES
    # -----------------------------
    st.subheader("📉 Moving Averages")

    ma50 = close_df.rolling(50).mean()
    ma100 = close_df.rolling(100).mean()

    fig2, ax2 = plt.subplots(figsize=(12,5))
    ax2.plot(close_df.tail(300), label="Close")
    ax2.plot(ma50.tail(300), label="MA50")
    ax2.plot(ma100.tail(300), label="MA100")
    ax2.legend()
    st.pyplot(fig2)

# -----------------------------
# FOOTER
# -----------------------------
st.caption("Demo LSTM — trained on historical close prices")
