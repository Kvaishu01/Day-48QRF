
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title="Day 47 - Quantile Regression Forests (with LightGBM)", layout="wide")
st.title("🌳 Day 47 — Quantile Regression Forests (QRF) with LightGBM")

st.markdown("""
This demo shows **Quantile Regression Forests** behavior using **LightGBM**.
Instead of just predicting the mean, we estimate lower and upper quantiles 
(uncertainty intervals).
""")

# --- Generate synthetic dataset (no upload needed) ---
np.random.seed(42)
X = np.linspace(0, 10, 200)
y = np.sin(X) + 0.1 * X + np.random.normal(0, 0.2, size=len(X))
X = X.reshape(-1, 1)

df = pd.DataFrame({"X": X.flatten(), "y": y})
st.subheader("📂 Dataset Preview")
st.dataframe(df.head())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train LightGBM models for quantiles
def train_quantile(alpha):
    params = {
        "objective": "quantile",
        "alpha": alpha,
        "verbosity": -1
    }
    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=200)
    return model

st.subheader("⚙️ Model Training")
lower_q = st.slider("Lower Quantile (alpha)", 0.01, 0.49, 0.1)
upper_q = st.slider("Upper Quantile (alpha)", 0.51, 0.99, 0.9)

st.write(f"Training models for {lower_q*100:.0f}th and {upper_q*100:.0f}th percentiles...")

model_lower = train_quantile(lower_q)
model_upper = train_quantile(upper_q)
model_mean = train_quantile(0.5)  # median model as proxy for mean

# Predictions
y_pred_lower = model_lower.predict(X_test)
y_pred_upper = model_upper.predict(X_test)
y_pred_mean = model_mean.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred_mean))
st.metric("📊 RMSE (median prediction)", f"{rmse:.3f}")

# Visualization
st.subheader("📈 Predictions with Uncertainty Intervals")
plt.figure(figsize=(8,5))
plt.scatter(X_train, y_train, color="gray", alpha=0.5, label="Train data")
plt.scatter(X_test, y_test, color="blue", alpha=0.5, label="Test data")
plt.scatter(X_test, y_pred_mean, color="red", label="Predicted (Median)")
plt.fill_between(X_test.flatten(), y_pred_lower, y_pred_upper, color="orange", alpha=0.3, label="Prediction Interval")
plt.legend()
plt.xlabel("X")
plt.ylabel("y")
st.pyplot(plt.gcf())
