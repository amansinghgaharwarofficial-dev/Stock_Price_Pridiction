<<<<<<< HEAD
# 📈 Stock Price Predictor

A Streamlit web app that predicts stock **closing prices** using historical price data and technical market indicators — SMA, EMA, RSI, MACD, and Bollinger Bands — powered by a scikit-learn (Random Forest / Linear Regression) model.

**Repo:** https://github.com/amansinghgaharwarofficial-dev/Stock_Price_Pridiction

**Live demo:** _add your deployed link here after Step 2 below_

---

## ✨ Features

- 🔎 Look up any ticker (e.g. `AAPL`, `TSLA`, `RELIANCE.NS`)
- 📊 Interactive candlestick chart with SMA/EMA/Bollinger Bands overlays
- 📉 RSI panel for momentum reading
- 🤖 Choice of Random Forest or Linear Regression model
- 🔮 Multi-day forward forecast of closing prices
- 🎯 Model accuracy metrics (MAE, RMSE, R²) + actual vs. predicted chart
- 🧠 Feature importance chart

---

## 🗂️ Project Structure

```
stock-predictor/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .streamlit/config.toml    # Theme configuration
└── README.md
```

---

## 🖥️ Run Locally

```bash
git clone https://github.com/amansinghgaharwarofficial-dev/Stock_Price_Pridiction.git
cd Stock_Price_Pridiction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## 🚀 Step 1 — Push to GitHub

Your repo already exists here:
👉 **https://github.com/amansinghgaharwarofficial-dev/Stock_Price_Pridiction**

Push this project into it:

```bash
cd stock-predictor
git init
git add .
git commit -m "Initial commit: Streamlit stock price predictor"
git branch -M main
git remote add origin https://github.com/amansinghgaharwarofficial-dev/Stock_Price_Pridiction.git
git push -u origin main
```

> If the repo already has a README/commit from creating it on GitHub, pull first to avoid a conflict:
> `git pull origin main --allow-unrelated-histories`, resolve any conflicts, then push.

Once pushed, this is the source Streamlit Cloud will deploy from.

---

## ☁️ Step 2 — Deploy on Streamlit Community Cloud (free)

1. Go to https://share.streamlit.io and sign in with GitHub
2. Click **Create app** → **From existing repo**
3. Select your repo `amansinghgaharwarofficial-dev/Stock_Price_Pridiction`, branch `main`, main file `app.py`
4. Click **Deploy** — build takes 1–2 minutes

---

## 🌐 Step 3 — Get an Attractive URL

When deploying, Streamlit Cloud lets you set a **custom app subdomain** before/after the first deploy (App settings → General → "App URL"). Pick something short and memorable instead of the random default:

```
https://stock-price-predictor.streamlit.app
https://stockcast-ai.streamlit.app
https://predict-my-stock.streamlit.app
https://smartstock-forecast.streamlit.app
```

To set it:
1. Open your app on https://share.streamlit.io
2. Click **⋮ (menu)** → **Settings** → **General**
3. Under **App URL**, type your desired subdomain (must be unique across all Streamlit Cloud apps) and save
4. Your app is now live at `https://<your-chosen-name>.streamlit.app`

> Want a fully custom domain like `stocks.yourdomain.com`? Streamlit Cloud supports CNAME-based custom domains on paid plans — see [Streamlit's docs](https://docs.streamlit.io) for the current steps.

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It does not constitute financial advice. Stock markets are volatile and influenced by many factors this model does not capture — never make real investment decisions based solely on its output.
=======
# Stock_Price_Pridiction
>>>>>>> be35b0213ae4e5b4959d919299a261964b7a793f
