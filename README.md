# 📈 S&P 500 Stock Price Trend Predictor

An LSTM-based deep learning model that predicts the **next-day closing price trend** (Up/Down) of the S&P 500 index using historical market data and technical indicators.

> 🎓 **University Project** — Built as part of a deep learning coursework to explore time-series classification with recurrent neural networks.

---

## 🧠 Project Overview

This project applies a **Long Short-Term Memory (LSTM)** neural network to classify the next-day price movement of the S&P 500 index (`^GSPC`) as either **Up** or **Down**, treating it as a binary classification problem.

The model is trained on historical price data (2022–2024) enriched with engineered technical indicators, and evaluated using standard classification metrics including accuracy, precision, recall, F1-score, and a confusion matrix.

---

## 📁 Repository Structure

```
stock-price-predictor/
├── SP500_Price_Trend_Predictor.ipynb   # Main notebook — S&P 500 trend prediction (classification)
└── README.md                           # This file
```

---

## 🔑 Key Features

- **Data Source:** Real-time S&P 500 data fetched via [Yahoo Finance](https://pypi.org/project/yfinance/) (`yfinance`)
- **Feature Engineering:** 7 handcrafted features including technical indicators
- **Deep Learning Model:** Stacked LSTM architecture with dropout regularization
- **Binary Classification:** Predicts next-day trend — *Up (1)* or *Down (0)*
- **Early Stopping:** Prevents overfitting with validation-based early stopping
- **Visualization:** Loss/accuracy curves, confusion matrix, and predictions vs actuals

---

## 📊 Features Used

| Feature           | Description                                    |
|-------------------|------------------------------------------------|
| `Close`           | Daily closing price                            |
| `Volume`          | Daily trading volume                           |
| `High_Low_Range`  | Intraday price range (High − Low)              |
| `Momentum_5`      | 5-day price momentum                           |
| `Volatility_5`    | 5-day rolling standard deviation of returns    |
| `SMA_10`          | 10-day Simple Moving Average                   |
| `SMA_50`          | 50-day Simple Moving Average                   |

---

## 🏗️ Model Architecture

```
LSTM(128, return_sequences=True)
  → Dropout(0.3)
  → LSTM(64, return_sequences=False)
  → Dropout(0.3)
  → Dense(32, activation='relu')
  → Dense(1, activation='sigmoid')
```

| Component       | Details                        |
|-----------------|--------------------------------|
| **Loss**        | Binary Cross-Entropy           |
| **Optimizer**   | Adam                           |
| **Window Size** | 30 days                        |
| **Train/Test**  | 80% / 20% (chronological split)|
| **Epochs**      | Up to 100 (with early stopping, patience=10) |
| **Framework**   | TensorFlow / Keras             |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/stock-price-predictor.git
   cd stock-price-predictor
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn yfinance tensorflow scikit-learn
   ```

3. **Run the notebook:**
   Open `SP500_Price_Trend_Predictor.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run all cells.

---

## 📈 Results

The notebook produces the following outputs:

- **📉 S&P 500 Close Price Chart** — Visualizes raw historical data (2022–2024)
- **📊 Label Distribution** — Shows balance of Up vs Down days
- **📈 Training Loss & Accuracy Curves** — Tracks model performance across epochs
- **🔢 Classification Report** — Precision, Recall, F1-score per class
- **🟦 Confusion Matrix** — Heatmap of true vs predicted labels
- **📍 Predictions vs Actuals** — Visual comparison on test data
- **🔮 Next-Day Prediction** — Predicts the upcoming trading day's trend with confidence score

---

## 🛠️ Tech Stack

| Technology       | Purpose                          |
|------------------|----------------------------------|
| Python           | Core programming language        |
| TensorFlow/Keras | Deep learning framework          |
| NumPy            | Numerical computing              |
| Pandas           | Data manipulation                |
| Matplotlib       | Data visualization               |
| Seaborn          | Statistical visualizations       |
| yfinance         | Financial data download          |
| scikit-learn     | Preprocessing & evaluation metrics |

---

## ⚠️ Disclaimer

> This project is for **educational purposes only** and is not intended as financial advice. Stock market prediction is inherently uncertain, and model outputs should **not** be used for real-world trading decisions. Always consult a qualified financial advisor before making investment decisions.

---

## 📄 License

This project is open source and available for academic and educational use.

---

## 👤 Author

Built as a university deep learning project exploring LSTM-based time-series classification on financial data.
