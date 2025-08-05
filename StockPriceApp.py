import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

# --- Title ---
st.title("📈 Stock Price Predictor App")

# --- Sidebar for stock input ---
stock = st.sidebar.text_input("Enter the Stock ID", "GOOG")

# --- Download data ---
end = datetime.now()
start = datetime(end.year-20, end.month, end.day)
google_data = yf.download(stock, start, end)

# --- Load trained model ---
model = load_model("Latest_stock_price_model.keras")

# --- Tabs for better organization ---
tab1, tab2, tab3 = st.tabs(["📈 Stock Data", "📊 Moving Averages", "🔮 Predictions"])

# --- Tab 1: Stock Data ---
with tab1:
    st.header("Stock Historical Data")
    st.write(google_data)
    st.line_chart(google_data['Close'])

# --- Function for plotting ---
def plot_graph(figsize, *args, labels=None, title=""):
    fig = plt.figure(figsize=figsize)
    for idx, series in enumerate(args):
        label = labels[idx] if labels else None
        plt.plot(series, label=label)
    if labels:
        plt.legend()
    plt.title(title)
    return fig

# --- Tab 2: Moving Averages ---
with tab2:
    st.header("Moving Averages")
    google_data['MA_for_250_days'] = google_data['Close'].rolling(250).mean()
    google_data['MA_for_200_days'] = google_data['Close'].rolling(200).mean()
    google_data['MA_for_100_days'] = google_data['Close'].rolling(100).mean()

    st.subheader("Close Price vs 250-Day MA")
    st.pyplot(plot_graph((15,6), google_data['Close'], google_data['MA_for_250_days'], 
                          labels=["Close", "250-Day MA"], title="Close vs 250-Day Moving Average"))

    st.subheader("Close Price vs 200-Day MA")
    st.pyplot(plot_graph((15,6), google_data['Close'], google_data['MA_for_200_days'], 
                          labels=["Close", "200-Day MA"], title="Close vs 200-Day Moving Average"))

    st.subheader("Close Price vs 100-Day MA")
    st.pyplot(plot_graph((15,6), google_data['Close'], google_data['MA_for_100_days'], 
                          labels=["Close", "100-Day MA"], title="Close vs 100-Day Moving Average"))

    st.subheader("100-Day vs 250-Day Moving Averages")
    st.pyplot(plot_graph((15,6), google_data['MA_for_100_days'], google_data['MA_for_250_days'],
                          labels=["100-Day MA", "250-Day MA"], title="100 vs 250 Days MA"))

# --- Tab 3: Predictions ---
with tab3:
    st.header("Stock Price Predictions")

    # Preparing data
    splitting_len = int(len(google_data) * 0.7)
    x_test = pd.DataFrame(google_data['Close'][splitting_len:])

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(x_test)

    x_data = []
    y_data = []

    for i in range(100, len(scaled_data)):
        x_data.append(scaled_data[i-100:i])
        y_data.append(scaled_data[i])

    x_data, y_data = np.array(x_data), np.array(y_data)

    # Reshape for LSTM
    x_data = np.reshape(x_data, (x_data.shape[0], x_data.shape[1], 1))

    # Predict
    predictions = model.predict(x_data)

    # Inverse transform
    inv_predictions = scaler.inverse_transform(predictions)
    inv_y_data = scaler.inverse_transform(y_data)

    # Create DataFrame
    plotting_data = pd.DataFrame(
        {
            'Original Test Data': inv_y_data.reshape(-1),
            'Predicted Values': inv_predictions.reshape(-1)
        },
        index=google_data.index[splitting_len+100:]
    )

    st.subheader("Original vs Predicted Table")
    st.write(plotting_data)

    st.subheader("Original Close Price vs Predicted Close Price")
    fig = plt.figure(figsize=(15,6))
    plt.plot(pd.concat([google_data['Close'][:splitting_len+100], plotting_data['Original Test Data'], plotting_data['Predicted Values']], axis=0))
    plt.legend(["Historical Data", "Original Test Data", "Predicted Data"])
    plt.title("Stock Price Prediction vs Reality")
    st.pyplot(fig)
