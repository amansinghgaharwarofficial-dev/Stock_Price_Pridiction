import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------------
# Page Configuration
# -----------------------------------------
st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Closing Price Prediction")
st.write("Predicting Stock Closing Price using Simple and Multiple Linear Regression")

# -----------------------------------------
# Load Dataset
# -----------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("AAPL.csv")

df = load_data()

# -----------------------------------------
# Dataset Preview
# -----------------------------------------
st.header("Dataset Preview")

st.dataframe(df.head())

st.write("Shape:", df.shape)

# -----------------------------------------
# Data Cleaning
# -----------------------------------------
st.header("Data Cleaning")

df.drop_duplicates(inplace=True)

df.fillna(df.mean(numeric_only=True), inplace=True)

st.success("Missing values handled and duplicate rows removed.")

# -----------------------------------------
# Dataset Information
# -----------------------------------------
st.header("Statistical Summary")

st.dataframe(df.describe())

# -----------------------------------------
# Correlation Heatmap
# -----------------------------------------
st.header("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)

# -----------------------------------------
# Target Variable
# -----------------------------------------
y = df["Close"]

# ==================================================
# Simple Linear Regression
# ==================================================

st.header("Simple Linear Regression")

X_simple = df[["Open"]]

X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
    X_simple,
    y,
    test_size=0.2,
    random_state=42
)

simple_model = LinearRegression()

simple_model.fit(X_train_simple, y_train_simple)

y_pred_simple = simple_model.predict(X_test_simple)

simple_mae = mean_absolute_error(y_test_simple, y_pred_simple)

simple_rmse = np.sqrt(mean_squared_error(y_test_simple, y_pred_simple))

simple_r2 = r2_score(y_test_simple, y_pred_simple)

col1, col2, col3 = st.columns(3)

col1.metric("MAE", round(simple_mae,4))
col2.metric("RMSE", round(simple_rmse,4))
col3.metric("R² Score", round(simple_r2,4))

st.write("Intercept:", simple_model.intercept_)

st.write("Coefficient:", simple_model.coef_[0])

# ==================================================
# Multiple Linear Regression
# ==================================================

st.header("Multiple Linear Regression")

features = ["Open","High","Low","Volume"]

X = df[features]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

multiple_model = LinearRegression()

multiple_model.fit(X_train,y_train)

y_pred = multiple_model.predict(X_test)

multiple_mae = mean_absolute_error(y_test,y_pred)

multiple_rmse = np.sqrt(mean_squared_error(y_test,y_pred))

multiple_r2 = r2_score(y_test,y_pred)

col1, col2, col3 = st.columns(3)

col1.metric("MAE", round(multiple_mae,4))
col2.metric("RMSE", round(multiple_rmse,4))
col3.metric("R² Score", round(multiple_r2,4))

# -----------------------------------------
# Coefficients
# -----------------------------------------
st.header("Model Coefficients")

coef_df = pd.DataFrame(
    {
        "Feature":features,
        "Coefficient":multiple_model.coef_
    }
)

st.dataframe(coef_df)

st.write("Intercept:", multiple_model.intercept_)

# -----------------------------------------
# Actual vs Predicted
# -----------------------------------------
st.header("Actual vs Predicted")

fig, ax = plt.subplots(figsize=(7,5))

ax.scatter(y_test,y_pred)

ax.set_xlabel("Actual Close Price")

ax.set_ylabel("Predicted Close Price")

ax.set_title("Actual vs Predicted")

st.pyplot(fig)

# -----------------------------------------
# Residual Plot
# -----------------------------------------
st.header("Residual Plot")

residuals = y_test - y_pred

fig, ax = plt.subplots(figsize=(7,5))

ax.scatter(y_pred,residuals)

ax.axhline(y=0,color="red",linestyle="--")

ax.set_xlabel("Predicted")

ax.set_ylabel("Residual")

ax.set_title("Residual Plot")

st.pyplot(fig)

# -----------------------------------------
# Model Comparison
# -----------------------------------------
st.header("Model Comparison")

comparison = pd.DataFrame({
    "Model":["Simple Linear Regression",
             "Multiple Linear Regression"],
    "MAE":[simple_mae,multiple_mae],
    "RMSE":[simple_rmse,multiple_rmse],
    "R² Score":[simple_r2,multiple_r2]
})

st.dataframe(comparison)

# -----------------------------------------
# Interpretation
# -----------------------------------------
st.header("Interpretation")

st.write(f"""
### Intercept

The intercept value of the Multiple Linear Regression model is
**{multiple_model.intercept_:.4f}**.

It represents the predicted closing price when all input features are zero.

### Coefficients

Positive coefficients indicate that an increase in that feature generally increases the predicted closing price.

Negative coefficients indicate that an increase in that feature generally decreases the predicted closing price.

Among all features, the feature with the largest absolute coefficient has the greatest influence on the predicted closing price.
""")

# -----------------------------------------
# Footer
# -----------------------------------------
st.success("Project Completed Successfully ✅")