"""Generated from Jupyter notebook: Forestry TS with LSTM

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main() -> None:
    rng = np.random.default_rng(42)
    n = 120
    dates = pd.date_range("2015-01-01", periods=n, freq="ME")
    df = pd.DataFrame(
        {
            "date": dates,
            "fire_occurrences": rng.integers(0, 5, n),
            "temperature": 15 + 10 * np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 1, n),
            "humidity": rng.uniform(30, 90, n),
            "wind_speed": rng.uniform(0, 15, n),
            "vegetation_index": 0.4 + 0.1 * np.sin(np.linspace(0, 6 * np.pi, n)),
        }
    )
    run_forestry_analysis_with_df(df)


def run_forestry_analysis_with_df(df: pd.DataFrame) -> None:
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    df.fillna(method="ffill", inplace=True)
    plt.figure(figsize=(12, 6))
    plt.plot(df["date"], df["fire_occurrences"], label="Wildfires")
    plt.plot(df["date"], df["temperature"], label="Temperature")
    plt.xlabel("Year")
    plt.ylabel("Occurrences / Temperature")
    plt.title("Wildfires vs. Temperature Over Time")
    plt.legend()
    plt.savefig("wildfire_temperature_trend.png")
    plt.close()
    features = ["temperature", "humidity", "wind_speed"]
    if all(feature in df.columns for feature in features):
        X = df[features]
        y = df["fire_occurrences"] > 0
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_model.fit(X_train, y_train)
        y_pred = rf_model.predict(X_test)
        print(f"Fire Risk Prediction Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    if "vegetation_index" in df.columns:

        class LSTMModel(nn.Module):
            def __init__(self, input_size, hidden_size, output_size, num_layers):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size, hidden_size, num_layers, batch_first=True
                )
                self.fc = nn.Linear(hidden_size, output_size)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        ndvi_data = df["vegetation_index"].values.reshape(-1, 1)
        X_ndvi, y_ndvi = [], []
        seq_length = 12
        for i in range(len(ndvi_data) - seq_length):
            X_ndvi.append(ndvi_data[i : i + seq_length])
            y_ndvi.append(ndvi_data[i + seq_length])
        X_ndvi, y_ndvi = np.array(X_ndvi), np.array(y_ndvi)
        X_ndvi_train, X_ndvi_test = X_ndvi[:-12], X_ndvi[-12:]
        y_ndvi_train, y_ndvi_test = y_ndvi[:-12], y_ndvi[-12:]
        X_ndvi_train = torch.tensor(X_ndvi_train, dtype=torch.float32)
        y_ndvi_train = torch.tensor(y_ndvi_train, dtype=torch.float32)
        X_ndvi_test = torch.tensor(X_ndvi_test, dtype=torch.float32)
        y_ndvi_test = torch.tensor(y_ndvi_test, dtype=torch.float32)
        model = LSTMModel(input_size=1, hidden_size=32, output_size=1, num_layers=1)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        for epoch in range(5):
            model.train()
            optimizer.zero_grad()
            output = model(X_ndvi_train)
            loss = criterion(output.squeeze(), y_ndvi_train)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted_ndvi = model(X_ndvi_test).squeeze().numpy()
        plt.figure(figsize=(10, 5))
        plt.plot(y_ndvi_test.numpy(), label="Actual NDVI")
        plt.plot(predicted_ndvi, label="Predicted NDVI", linestyle="dashed")
        plt.legend()
        plt.savefig("ndvi_forecast.png")
        plt.close()
    print("Forestry time series analysis complete.")


if __name__ == "__main__":
    main()
