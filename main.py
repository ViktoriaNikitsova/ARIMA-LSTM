from pathlib import Path
import os
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

# TensorFlow / Keras
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

TRAIN_RATIO = 0.70

ARIMA_ORDER = (5, 1, 0)

# Настройки LSTM
LOOKBACK = 4          # сколько прошлых недель подаём на вход модели
EPOCHS = 100
NEURONS = 4
BATCH_SIZE = 1
LEARNING_RATE = 0.001
RANDOM_STATE = 7

def set_reproducibility(seed: int = 7) -> None:
    # Фиксирует random_state для воспроизводимости результатов
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def clean_column_name(name: str) -> str:
    # Удаляет угловые скобки из названий столбцов Финама
    return str(name).strip().replace("<", "").replace(">", "")


def parse_number(value):
    """
    Преобразует числа из файлов Финама в float
    В некоторых файлах тысячи отделены запятыми: 5,556.5 -> 5556.5
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    value = str(value).strip().replace(" ", "")
    value = value.replace(",", "")

    if value == "":
        return np.nan

    return float(value)


def load_finam_csv(file_path: Path) -> pd.DataFrame:
    # Загружает файл Финама
    df = pd.read_csv(file_path, sep=";", encoding="utf-8-sig")
    df.columns = [clean_column_name(c) for c in df.columns]

    if "DATE" not in df.columns or "CLOSE" not in df.columns:
        raise ValueError(f"В файле {file_path.name} нет столбцов DATE и CLOSE.")

    df["DATE"] = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d")

    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "VOL"]:
        if col in df.columns:
            df[col] = df[col].apply(parse_number)

    df = df.sort_values("DATE").dropna(subset=["CLOSE"]).reset_index(drop=True)
    return df


def get_ticker_from_filename(file_path: Path) -> str:
    # Определяет тикер по имени файла: SBER_210101_251231.csv -> SBER
    return file_path.stem.split("_")[0].upper()


def train_test_split_series(series: np.ndarray, train_ratio: float = 0.70):
    # Делит временной ряд на train/test без перемешивания
    train_size = int(len(series) * train_ratio)
    train = series[:train_size]
    test = series[train_size:]
    return train, test, train_size


def rmse(y_true, y_pred) -> float:
    # Среднеквадратическая ошибка
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

# ARIMA
def rolling_arima_forecast(train: np.ndarray, test: np.ndarray, order=(5, 1, 0)) -> np.ndarray:
    """
    Rolling forecasting origin для ARIMA:
    1) модель обучается на текущей истории,
    2) прогнозирует следующий шаг,
    3) фактическое значение добавляется в историю,
    4) процесс повторяется.
    """
    history = list(train.astype(float))
    predictions = []

    for actual in test:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ARIMA(history, order=order)
                fitted_model = model.fit()
                yhat = fitted_model.forecast(steps=1)[0]
            except Exception:
                # Если ARIMA не сошлась на каком-то шаге, используем наивный прогноз.
                yhat = history[-1]

        predictions.append(float(yhat))
        history.append(float(actual))

    return np.array(predictions)

# LSTM
def make_supervised_dataset(values: np.ndarray, lookback: int):
    # Преобразует одномерный временной ряд в обучающую выборку для LSTM
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i])
        y.append(values[i])
    X = np.array(X)
    y = np.array(y)
    return X.reshape((X.shape[0], X.shape[1], 1)), y


def build_lstm_model(lookback: int, neurons: int = 4) -> Sequential:
    # Создает LSTM-модель
    model = Sequential()
    model.add(LSTM(neurons, input_shape=(lookback, 1)))
    model.add(Dense(1))
    model.compile(
        loss="mean_squared_error",
        optimizer=Adam(learning_rate=LEARNING_RATE)
    )
    return model


def lstm_forecast(train: np.ndarray, test: np.ndarray, lookback: int = 4) -> np.ndarray:
    # Прогноз LSTM.
    set_reproducibility(RANDOM_STATE)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train.reshape(-1, 1)).flatten()
    test_scaled = scaler.transform(test.reshape(-1, 1)).flatten()

    X_train, y_train = make_supervised_dataset(train_scaled, lookback)

    model = build_lstm_model(lookback=lookback, neurons=NEURONS)

    early_stop = EarlyStopping(
        monitor="loss",
        patience=10,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        shuffle=False,
        callbacks=[early_stop]
    )

    history_scaled = list(train_scaled)
    predictions_scaled = []

    for actual_scaled in test_scaled:
        x_input = np.array(history_scaled[-lookback:]).reshape((1, lookback, 1))
        yhat_scaled = model.predict(x_input, verbose=0)[0, 0]
        predictions_scaled.append(yhat_scaled)

        # Добавляем фактическое значение, как в walk-forward/rolling origin
        history_scaled.append(actual_scaled)

    predictions = scaler.inverse_transform(
        np.array(predictions_scaled).reshape(-1, 1)
    ).flatten()

    return predictions

# Графики и основной запуск
def save_forecast_plot(
    ticker: str,
    dates: pd.Series,
    close_values: np.ndarray,
    train_size: int,
    arima_pred: np.ndarray,
    lstm_pred: np.ndarray,
) -> None:
    test_dates = dates.iloc[train_size:]

    plt.figure(figsize=(12, 6))
    plt.plot(dates, close_values, label="Фактические значения Close")
    plt.plot(test_dates, arima_pred, label="Прогноз ARIMA")
    plt.plot(test_dates, lstm_pred, label="Прогноз LSTM")
    plt.axvline(dates.iloc[train_size], linestyle="--", label="Начало тестовой выборки")
    plt.title(f"{ticker}: сравнение прогнозов ARIMA и LSTM")
    plt.xlabel("Дата")
    plt.ylabel("Цена закрытия")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{ticker}_forecast.png", dpi=200)
    plt.close()


def process_file(file_path: Path) -> dict:
    # Обрабатывает один CSV-файл: ARIMA, LSTM, RMSE, график
    ticker = get_ticker_from_filename(file_path)
    print(f"\nОбработка {ticker}...")

    df = load_finam_csv(file_path)
    close_values = df["CLOSE"].to_numpy(dtype=float)

    train, test, train_size = train_test_split_series(close_values, TRAIN_RATIO)

    print(f"Период: {df['DATE'].min().date()} — {df['DATE'].max().date()}")
    print(f"Наблюдений: {len(close_values)} | train: {len(train)} | test: {len(test)}")

    arima_pred = rolling_arima_forecast(train, test, order=ARIMA_ORDER)
    lstm_pred = lstm_forecast(train, test, lookback=LOOKBACK)

    arima_rmse = rmse(test, arima_pred)
    lstm_rmse = rmse(test, lstm_pred)

    if arima_rmse != 0:
        rmse_reduction = (arima_rmse - lstm_rmse) / arima_rmse * 100
    else:
        rmse_reduction = np.nan

    save_forecast_plot(
        ticker=ticker,
        dates=df["DATE"],
        close_values=close_values,
        train_size=train_size,
        arima_pred=arima_pred,
        lstm_pred=lstm_pred,
    )

    pred_df = pd.DataFrame({
        "DATE": df["DATE"].iloc[train_size:].values,
        "FACT_CLOSE": test,
        "ARIMA_PRED": arima_pred,
        "LSTM_PRED": lstm_pred,
    })
    pred_df.to_csv(RESULTS_DIR / f"{ticker}_predictions.csv", index=False, encoding="utf-8-sig")

    return {
        "ticker": ticker,
        "start_date": df["DATE"].min().date(),
        "end_date": df["DATE"].max().date(),
        "observations": len(close_values),
        "train_observations": len(train),
        "test_observations": len(test),
        "arima_order": str(ARIMA_ORDER),
        "lstm_lookback": LOOKBACK,
        "lstm_epochs": EPOCHS,
        "lstm_neurons": NEURONS,
        "ARIMA_RMSE": arima_rmse,
        "LSTM_RMSE": lstm_rmse,
        "RMSE_reduction_percent": rmse_reduction,
        "best_model": "LSTM" if lstm_rmse < arima_rmse else "ARIMA",
    }


def main():
    csv_files = sorted(DATA_DIR.glob("*.csv"))

    all_results = []
    for file_path in csv_files:
        # Игнорируем случайно скачанные короткие файлы, если они остались в папке.
        if "260423" in file_path.name or "250101" in file_path.name:
            continue

        result = process_file(file_path)
        all_results.append(result)

    summary = pd.DataFrame(all_results)
    summary = summary.sort_values("ticker")
    summary.to_csv(RESULTS_DIR / "rmse_summary.csv", index=False, encoding="utf-8-sig")

    print("\nИтоговая таблица:")
    print(summary[["ticker", "ARIMA_RMSE", "LSTM_RMSE", "RMSE_reduction_percent", "best_model"]])

if __name__ == "__main__":
    main()