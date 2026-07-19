"""
📈 Stock Price Predictor
A Streamlit app that predicts stock closing prices using historical data
and technical market indicators (SMA, EMA, RSI, MACD, Bollinger Bands).

Run locally:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from datetime import date, timedelta

# --------------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------
# STYLING
# --------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #10b981, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 0.2rem;
    }
    .sub-header {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.25);
        padding: 12px 16px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">📈 Stock Price Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Predicting closing prices from historical data & technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands) using machine learning.</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------
# SIDEBAR — USER INPUTS
# --------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    ticker = st.text_input("Stock Ticker Symbol", value="AAPL", help="e.g. AAPL, MSFT, TSLA, RELIANCE.NS, TCS.NS").upper().strip()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=date.today() - timedelta(days=5 * 365))
    with col2:
        end_date = st.date_input("End Date", value=date.today())

    st.divider()
    st.subheader("Model Settings")
    model_choice = st.selectbox("Prediction Model", ["Random Forest", "Linear Regression"])
    test_size = st.slider("Test Data Size (%)", 10, 40, 20) / 100
    forecast_days = st.slider("Days to Forecast Ahead", 1, 30, 7)

    st.divider()
    run_btn = st.button("🚀 Run Prediction", use_container_width=True, type="primary")

    st.divider()
    st.caption("Built with Streamlit · yfinance · scikit-learn")
    st.markdown("[⭐ View source on GitHub](https://github.com/amansinghgaharwarofficial-dev/Stock_Price_Pridiction)")


# --------------------------------------------------------------------------------
# DATA FETCHING
# --------------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_data(symbol: str, start, end) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df


# --------------------------------------------------------------------------------
# TECHNICAL INDICATORS
# --------------------------------------------------------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # Simple & Exponential Moving Averages
    data["SMA_10"] = data["Close"].rolling(10).mean()
    data["SMA_20"] = data["Close"].rolling(20).mean()
    data["SMA_50"] = data["Close"].rolling(50).mean()
    data["EMA_10"] = data["Close"].ewm(span=10, adjust=False).mean()
    data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()

    # RSI (Relative Strength Index)
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    data["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    mid = data["Close"].rolling(20).mean()
    std = data["Close"].rolling(20).std()
    data["BB_upper"] = mid + 2 * std
    data["BB_lower"] = mid - 2 * std

    # Volatility & momentum
    data["Volatility_10"] = data["Close"].pct_change().rolling(10).std()
    data["Momentum_5"] = data["Close"] - data["Close"].shift(5)
    data["Daily_Return"] = data["Close"].pct_change()
    data["Volume_Change"] = data["Volume"].pct_change()

    data = data.dropna()
    return data


FEATURES = [
    "Open", "High", "Low", "Volume",
    "SMA_10", "SMA_20", "SMA_50", "EMA_10", "EMA_20",
    "RSI", "MACD", "MACD_signal", "BB_upper", "BB_lower",
    "Volatility_10", "Momentum_5", "Daily_Return", "Volume_Change",
]


# --------------------------------------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------------------------------------
def train_model(data: pd.DataFrame, model_name: str, test_size: float):
    X = data[FEATURES]
    y = data["Close"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)
    else:
        model = LinearRegression()

    model.fit(X_train_scaled, y_train)
    preds_test = model.predict(X_test_scaled)

    metrics = {
        "MAE": mean_absolute_error(y_test, preds_test),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds_test)),
        "R2": r2_score(y_test, preds_test),
    }

    return model, scaler, X_test, y_test, preds_test, metrics


def forecast_future(model, scaler, data: pd.DataFrame, days: int) -> pd.DataFrame:
    """Iteratively forecast future closing prices by rolling the feature window forward."""
    history = data.copy()
    future_rows = []
    last_date = history.index[-1]

    for i in range(days):
        latest = history.iloc[[-1]][FEATURES]
        latest_scaled = scaler.transform(latest)
        next_close = model.predict(latest_scaled)[0]

        next_date = last_date + pd.tseries.offsets.BDay(1)
        new_row = history.iloc[-1].copy()
        new_row["Open"] = new_row["Close"]
        new_row["High"] = max(new_row["Close"], next_close)
        new_row["Low"] = min(new_row["Close"], next_close)
        new_row["Close"] = next_close
        new_row.name = next_date

        history = pd.concat([history, pd.DataFrame([new_row])])
        history = add_indicators(history) if False else history  # keep simple; indicators recompute below
        history["SMA_10"] = history["Close"].rolling(10).mean()
        history["SMA_20"] = history["Close"].rolling(20).mean()
        history["SMA_50"] = history["Close"].rolling(50).mean()
        history["EMA_10"] = history["Close"].ewm(span=10, adjust=False).mean()
        history["EMA_20"] = history["Close"].ewm(span=20, adjust=False).mean()
        delta = history["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss
        history["RSI"] = 100 - (100 / (1 + rs))
        ema12 = history["Close"].ewm(span=12, adjust=False).mean()
        ema26 = history["Close"].ewm(span=26, adjust=False).mean()
        history["MACD"] = ema12 - ema26
        history["MACD_signal"] = history["MACD"].ewm(span=9, adjust=False).mean()
        mid = history["Close"].rolling(20).mean()
        std = history["Close"].rolling(20).std()
        history["BB_upper"] = mid + 2 * std
        history["BB_lower"] = mid - 2 * std
        history["Volatility_10"] = history["Close"].pct_change().rolling(10).std()
        history["Momentum_5"] = history["Close"] - history["Close"].shift(5)
        history["Daily_Return"] = history["Close"].pct_change()
        history["Volume_Change"] = history["Volume"].pct_change()

        future_rows.append({"Date": next_date, "Predicted_Close": next_close})
        last_date = next_date

    return pd.DataFrame(future_rows).set_index("Date")


# --------------------------------------------------------------------------------
# MAIN APP LOGIC
# --------------------------------------------------------------------------------
if run_btn:
    if not ticker:
        st.warning("Please enter a valid stock ticker symbol.")
        st.stop()

    with st.spinner(f"Fetching data for {ticker}..."):
        try:
            raw_df = load_data(ticker, start_date, end_date)
        except Exception as e:
            st.error(f"Could not fetch data for '{ticker}'. Error: {e}")
            st.stop()

    if raw_df.empty or len(raw_df) < 60:
        st.error("Not enough historical data found for this ticker/date range. Try a longer date range or a different symbol.")
        st.stop()

    data = add_indicators(raw_df)

    with st.spinner("Training model and generating predictions..."):
        model, scaler, X_test, y_test, preds_test, metrics = train_model(data, model_choice, test_size)
        future_df = forecast_future(model, scaler, data, forecast_days)

    # ---- METRICS ROW ----
    last_close = float(data["Close"].iloc[-1])
    predicted_next = float(future_df["Predicted_Close"].iloc[0])
    change_pct = (predicted_next - last_close) / last_close * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last Close", f"${last_close:,.2f}")
    m2.metric("Next Predicted Close", f"${predicted_next:,.2f}", f"{change_pct:+.2f}%")
    m3.metric("Model R² Score", f"{metrics['R2']:.3f}")
    m4.metric("RMSE", f"${metrics['RMSE']:,.2f}")

    st.divider()

    # ---- PRICE CHART WITH PREDICTIONS ----
    st.subheader("📊 Price History & Forecast")

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
        vertical_spacing=0.05, subplot_titles=("Closing Price", "RSI")
    )

    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"],
        low=data["Low"], close=data["Close"], name="Price"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_20"], name="SMA 20", line=dict(width=1, color="orange")), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_50"], name="SMA 50", line=dict(width=1, color="purple")), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["BB_upper"], name="BB Upper", line=dict(width=1, dash="dot", color="gray")), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["BB_lower"], name="BB Lower", line=dict(width=1, dash="dot", color="gray")), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=future_df.index, y=future_df["Predicted_Close"],
        name="Forecast", line=dict(width=3, color="#10b981", dash="dash"),
        mode="lines+markers"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI", line=dict(width=1.5, color="#3b82f6")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)

    fig.update_layout(
        height=650, template="plotly_dark", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ---- ACTUAL VS PREDICTED (TEST SET) ----
    st.subheader("🎯 Model Accuracy: Actual vs Predicted (Test Set)")
    comp_fig = go.Figure()
    comp_fig.add_trace(go.Scatter(x=X_test.index, y=y_test, name="Actual Close", line=dict(color="#3b82f6")))
    comp_fig.add_trace(go.Scatter(x=X_test.index, y=preds_test, name="Predicted Close", line=dict(color="#f97316", dash="dash")))
    comp_fig.update_layout(height=400, template="plotly_dark", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(comp_fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Model Performance Metrics**")
        st.dataframe(pd.DataFrame({
            "Metric": ["MAE", "RMSE", "R² Score"],
            "Value": [f"${metrics['MAE']:.2f}", f"${metrics['RMSE']:.2f}", f"{metrics['R2']:.3f}"]
        }), hide_index=True, use_container_width=True)

    with c2:
        st.write(f"**Forecast for Next {forecast_days} Trading Days**")
        display_future = future_df.copy()
        display_future["Predicted_Close"] = display_future["Predicted_Close"].round(2)
        st.dataframe(display_future, use_container_width=True)

    st.divider()
    st.subheader("🔍 Feature Importance" if model_choice == "Random Forest" else "🔍 Feature Coefficients")
    if model_choice == "Random Forest":
        importance_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=True)
    else:
        importance_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": model.coef_
        }).sort_values("Importance", ascending=True)

    imp_fig = go.Figure(go.Bar(
        x=importance_df["Importance"], y=importance_df["Feature"], orientation="h",
        marker_color="#10b981"
    ))
    imp_fig.update_layout(height=450, template="plotly_dark", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(imp_fig, use_container_width=True)

    st.info(
        "⚠️ **Disclaimer:** This tool is for educational purposes only and does not constitute "
        "financial advice. Stock markets are volatile and influenced by many unpredictable factors. "
        "Do not make investment decisions based solely on this model.",
        icon="⚠️"
    )

else:
    st.markdown(
        """
        ### 👋 Welcome!
        Enter a stock ticker in the sidebar and click **Run Prediction** to:
        - 📥 Pull historical OHLCV data (via Yahoo Finance)
        - 🧮 Compute technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands)
        - 🤖 Train a machine learning model to predict closing prices
        - 🔮 Forecast future closing prices for the next N trading days

        **Try tickers like:** `AAPL`, `GOOGL`, `TSLA`, `MSFT`, `RELIANCE.NS`, `TCS.NS`, `INFY.NS`
        """
    )
