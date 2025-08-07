import tkinter as tk
from tkinter import messagebox
import yfinance as yf
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# GUI Setup
root = tk.Tk()
root.title("Stock Price Predictor")
root.geometry("400x300")
root.configure(bg="#fff8dc")

def predict_price():
    symbol = entry.get().upper().strip()
    if not symbol:
        messagebox.showerror("Error", "Please enter a stock symbol.")
        return

    try:
        df = yf.download(symbol, start="2020-01-01", end="2024-12-31")
        df = df[['Close']].dropna()
        df['Prediction'] = df[['Close']].shift(-1)

        X = np.array(df.drop(['Prediction'], axis=1))[:-1]
        y = np.array(df['Prediction'])[:-1]

        model = LinearRegression()
        model.fit(X, y)

        x_future = np.array(df.drop(['Prediction'], axis=1))[-1:]
        prediction = model.predict(x_future)[0]

        mse = mean_squared_error(y, model.predict(X))

        result_label.config(
            text=f"Next Day Price: ₹{prediction:.2f}\nMSE: {mse:.4f}",
            fg="#006400",
            bg="#fff8dc"
        )

        # Plot actual vs predicted
        plt.figure(figsize=(8, 4))
        plt.plot(df.index[:-1], y, label='Actual', color='green')
        plt.plot(df.index[:-1], model.predict(X), label='Predicted', color='orange')
        plt.title(f"{symbol} Stock Price Prediction")
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        messagebox.showerror("Error", f"Could not fetch or process data:\n{e}")

# GUI Components
tk.Label(root, text="Stock Price Predictor", font=("Arial", 18, "bold"), bg="#fff8dc", fg="#8b0000").pack(pady=10)
tk.Label(root, text="Enter Stock Symbol (e.g., AAPL):", font=("Arial", 12), bg="#fff8dc").pack(pady=5)

entry = tk.Entry(root, font=("Arial", 12), width=20, justify="center", bg="#ffffe0", fg="#000")
entry.pack(pady=5)

tk.Button(root, text="Predict", font=("Arial", 12, "bold"), command=predict_price, bg="#f4a460", fg="black", activebackground="#ffdead").pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 12), bg="#fff8dc", fg="green")
result_label.pack(pady=10)

tk.Label(root, text="Powered by yFinance + Scikit-Learn", font=("Arial", 8), bg="#fff8dc", fg="gray").pack(side="bottom", pady=5)

root.mainloop()