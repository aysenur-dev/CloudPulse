import numpy as np
import pandas as pd
import torch

from .data_loader import (
    MACHINE_IDS,
    HORIZONS,
    HISTORY_SLOTS,
    history_until
)

from .models import (
    FEATURE_NAMES,
    WINDOW,
    CPU_SCALE,
    naive_forecast
)


PREDICTION_COLUMNS = {
    "Naive Forecast": "pred_naive",
    "ARIMA": "pred_arima",
    "LightGBM": "pred_lightgbm",
    "LSTM": "pred_lstm",
    "PatchTST": "pred_patchtst"
}


# ============================================================
# NEDENSEL OZELLIK URETIMI
# ============================================================

def features_at(machine_data, forecast_time):

    origin = pd.Timestamp(forecast_time)

    if origin.tzinfo is None:
        raise ValueError("UTC bilgisi gerekli.")

    origin = origin.tz_convert("UTC")

    # Tahmin anindan sonraki satirlar ayrilir.

    prefix = machine_data.loc[
        machine_data["timestamp"] <= origin
    ].sort_values("timestamp").reset_index(drop=True)

    history = history_until(
        prefix,
        origin,
        slots=HISTORY_SLOTS
    )

    if not history["is_observed"].iloc[-1]:
        raise ValueError(
            "Tahmin aninda gercek olcum gerekli."
        )

    if not np.isfinite(
        history["cpu_usage"].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "289 slotluk ortak gecmis eksik."
        )

    machine_id = str(
        history["machine_id"].iloc[-1]
    )

    if machine_id not in MACHINE_IDS:
        raise ValueError("Gecersiz sunucu.")

    cpu = prefix["cpu_usage"].astype(float)

    features = {}

    features["cpu_usage"] = cpu.iloc[-1]

    # Orijinal gecikmeli ozellikler.

    for lag in (1, 3, 6, 12, 288):

        features[f"lag_{lag}"] = (
            cpu.shift(lag).iloc[-1]
        )

    # Orijinal hareketli istatistikler.
    # Nufus standart sapmasi: ddof=0.

    for window in (3, 6, 12, 288):

        rolling = cpu.rolling(
            window,
            min_periods=window
        )

        features[f"rolling_mean_{window}"] = (
            rolling.mean().iloc[-1]
        )

        features[f"rolling_std_{window}"] = (
            rolling.std(ddof=0).iloc[-1]
        )

        features[f"rolling_min_{window}"] = (
            rolling.min().iloc[-1]
        )

        features[f"rolling_max_{window}"] = (
            rolling.max().iloc[-1]
        )

    # Orijinal UTC takvim ozellikleri.

    hour = origin.hour + origin.minute / 60

    day = origin.dayofweek

    features["hour"] = hour
    features["day_of_week"] = day
    features["is_weekend"] = float(day >= 5)

    features["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    features["day_sin"] = np.sin(
        2 * np.pi * day / 7
    )

    features["day_cos"] = np.cos(
        2 * np.pi * day / 7
    )

    # Orijinal CPU fark ozellikleri.

    for lag in (1, 3, 12):

        features[f"diff_{lag}"] = (
            cpu.diff(lag).iloc[-1]
        )

    # Ham veri eksiklik sayisi.

    missing = prefix[
        "was_missing"
    ].astype(float)

    for window in (24, 288):

        features[f"missing_count_{window}"] = (
            missing.rolling(
                window,
                min_periods=window
            ).sum().iloc[-1]
        )

    frame = pd.DataFrame([features])

    numeric_features = list(
        FEATURE_NAMES[:-1]
    )

    if not np.isfinite(
        frame[numeric_features].to_numpy(dtype=float)
    ).all():

        raise ValueError("Sonlu olmayan ozellik.")

    frame[numeric_features] = frame[
        numeric_features
    ].astype(np.float32)

    frame["machine_id"] = pd.Categorical(
        [machine_id],
        categories=list(MACHINE_IDS)
    )

    return frame[list(FEATURE_NAMES)], history


# ============================================================
# ORIJINAL ARIMA TAHMIN KURALI
# ============================================================

def arima_forecast(
    current,
    previous,
    intercept,
    phi1,
    phi2,
    steps
):

    a = np.float64(current)
    b = np.float64(previous)

    for _ in range(steps):

        new_value = (
            intercept
            + phi1 * a
            + phi2 * b
        )

        b, a = a, new_value

    return float(a)


# ============================================================
# DERIN OGRENME PENCERESI
# ============================================================

def deep_input(history):

    recent = history.tail(WINDOW)

    if len(recent) != WINDOW:
        raise ValueError("Yetersiz derin model gecmisi.")

    cpu = recent[
        "cpu_usage"
    ].to_numpy(dtype=np.float32) / CPU_SCALE

    imputed = recent[
        "is_imputed"
    ].to_numpy(dtype=np.float32)

    array = np.stack(
        [cpu, imputed],
        axis=-1
    )

    array = array.reshape(
        1, WINDOW, 2
    )

    if not np.isfinite(array).all():
        raise ValueError("Gecersiz derin model girdisi.")

    machine_id = str(
        recent["machine_id"].iloc[-1]
    )

    machine_index = MACHINE_IDS.index(
        machine_id
    )

    x = torch.from_numpy(
        np.ascontiguousarray(array)
    )

    machine = torch.tensor(
        [machine_index],
        dtype=torch.long
    )

    return x, machine


# ============================================================
# BES TEMEL MODEL CIKARIMI
# ============================================================

def forecast_at(
    machine_data,
    forecast_time,
    models
):

    features, history = features_at(
        machine_data,
        forecast_time
    )

    origin = history[
        "timestamp"
    ].iloc[-1]

    machine_id = str(
        history["machine_id"].iloc[-1]
    )

    current = np.float64(
        history["cpu_usage"].iloc[-1]
    )

    previous = np.float64(
        history["cpu_usage"].iloc[-2]
    )

    naive = naive_forecast(
        [current]
    )[0]

    arima_parameters = models[
        "ARIMA"
    ].loc[machine_id]

    x, machine = deep_input(history)

    deep_predictions = {}

    with torch.inference_mode():

        for name in ("LSTM", "PatchTST"):

            model = models[name]

            if model.training:
                raise ValueError(
                    "Model eval modunda degil."
                )

            predictions = model(
                x, machine
            ).cpu().numpy()

            predictions = predictions.astype(
                np.float64
            ) * CPU_SCALE

            assert predictions.shape == (1, 4)

            deep_predictions[name] = predictions[0]

    rows = []

    for index, horizon in enumerate(HORIZONS):

        booster = models[
            "LightGBM"
        ][horizon]

        lgb_frame = features.copy()

        lgb_frame["machine_id"] = pd.Categorical(
            [machine_id],
            categories=booster.pandas_categorical[0]
        )

        prediction_lgb = booster.predict(
            lgb_frame,
            num_threads=2
        )[0]

        prediction_arima = arima_forecast(
            current=current,
            previous=previous,
            intercept=arima_parameters["sabit"],
            phi1=arima_parameters["phi1"],
            phi2=arima_parameters["phi2"],
            steps=horizon // 5
        )

        rows.append({
            "machine_id": machine_id,
            "timestamp": origin,
            "hedef_zamani": (
                origin
                + pd.Timedelta(minutes=horizon)
            ),
            "tahmin_dakika": horizon,
            "veri_bolumu": str(
                history["veri_bolumu"].iloc[-1]
            ),
            "mevcut_cpu": float(current),
            "pred_naive": float(naive[index]),
            "pred_arima": float(prediction_arima),
            "pred_lightgbm": float(prediction_lgb),
            "pred_lstm": float(
                deep_predictions["LSTM"][index]
            ),
            "pred_patchtst": float(
                deep_predictions["PatchTST"][index]
            )
        })

    result = pd.DataFrame(rows)

    columns = list(
        PREDICTION_COLUMNS.values()
    )

    if not np.isfinite(
        result[columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Sonlu olmayan tahmin.")

    # Bilimsel protokol geregi clipping uygulanmaz.

    return result
