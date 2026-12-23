
"""CloudPulse kapasite uyarilari ve CSV disa aktarma."""

import math

import numpy as np
import pandas as pd


HORIZONS = (5, 15, 30, 60)

PREDICTION_COLUMNS = {
    "Naive Forecast": "pred_naive",
    "ARIMA": "pred_arima",
    "LightGBM": "pred_lightgbm",
    "LSTM": "pred_lstm",
    "PatchTST": "pred_patchtst",
    "Simple Average Ensemble": "pred_simple",
    "Weighted Ensemble": "pred_weighted",
    "Horizon-Aware Ensemble": "pred_horizon_aware",
    "Regime-Aware Ensemble": "pred_regime_aware",
}

SELECTED_MODEL = "LightGBM"

CAPACITY_THRESHOLDS = {
    "medium": 50.0,
    "high": 80.0,
    "critical": 90.0,
}

STATUS_COLORS = {
    "Normal": "#22c55e",
    "Orta Yuk": "#3b82f6",
    "Yuksek Yuk": "#f59e0b",
    "Kritik Yuk": "#ef4444",
    "Aralik Disi": "#a855f7",
    "Gecersiz": "#64748b",
}


def classify_cpu(value):
    """CPU degerini degistirmeden kapasite sinifi doner."""

    try:
        value = float(value)

    except (TypeError, ValueError):
        return "Gecersiz"

    if not math.isfinite(value):
        return "Gecersiz"

    if value < 0 or value > 100:
        return "Aralik Disi"

    if value >= CAPACITY_THRESHOLDS["critical"]:
        return "Kritik Yuk"

    if value >= CAPACITY_THRESHOLDS["high"]:
        return "Yuksek Yuk"

    if value >= CAPACITY_THRESHOLDS["medium"]:
        return "Orta Yuk"

    return "Normal"


def capacity_message(value):
    """Uyari sinifina uygun kullanici mesaji doner."""

    status = classify_cpu(value)

    messages = {
        "Normal":
            "CPU tahmini normal kapasite araligindadir.",

        "Orta Yuk":
            "CPU yukunun izlenmesi onerilir.",

        "Yuksek Yuk":
            "Yuksek CPU kullanimi beklenmektedir.",

        "Kritik Yuk":
            "Kritik CPU kullanimi beklenmektedir.",

        "Aralik Disi":
            "Tahmin fiziksel CPU araliginin disindadir.",

        "Gecersiz":
            "CPU degeri degerlendirilemiyor.",
    }

    return messages[status]


def build_capacity_alerts(predictions):
    """Dort ufuk icin sabit LightGBM tahminlerini degerlendirir."""

    required = {
        "tahmin_dakika",
        "pred_lightgbm",
    }

    missing = required.difference(predictions.columns)

    if missing:
        raise ValueError(f"Eksik sutunlar: {sorted(missing)}")

    result = predictions.copy(deep=True)

    horizons = tuple(
        sorted(result["tahmin_dakika"].astype(int))
    )

    if horizons != HORIZONS:
        raise ValueError("Dort benzersiz tahmin ufku gereklidir.")

    result = result.sort_values(
        "tahmin_dakika"
    ).reset_index(drop=True)

    result["kapasite_durumu"] = (
        result["pred_lightgbm"].map(classify_cpu)
    )

    result["uyari_mesaji"] = (
        result["pred_lightgbm"].map(capacity_message)
    )

    result["uyari_rengi"] = (
        result["kapasite_durumu"].map(STATUS_COLORS)
    )

    return result


def out_of_range_report(predictions):
    """Dokuz modelde aralik disi tahminleri raporlar."""

    result = []

    for model, column in PREDICTION_COLUMNS.items():

        if column not in predictions.columns:
            raise ValueError(f"Eksik model sutunu: {column}")

        values = pd.to_numeric(
            predictions[column],
            errors="coerce"
        ).to_numpy(dtype=float)

        finite = np.isfinite(values)

        below = int(np.sum(finite & (values < 0)))
        above = int(np.sum(finite & (values > 100)))

        result.append({
            "model": model,
            "tahmin_sayisi": len(values),
            "sifir_altinda": below,
            "yuz_ustunde": above,
            "aralik_disi": below + above,
            "gecersiz": int(np.sum(~finite)),
        })

    return pd.DataFrame(result)


def export_predictions_csv(predictions):
    """Tahminleri degistirmeden UTF-8 CSV olarak hazirlar."""

    required = {
        "machine_id",
        "timestamp",
        "tahmin_dakika",
        *PREDICTION_COLUMNS.values(),
    }

    missing = required.difference(predictions.columns)

    if missing:
        raise ValueError(f"Eksik sutunlar: {sorted(missing)}")

    if tuple(
        sorted(predictions["tahmin_dakika"].astype(int))
    ) != HORIZONS:
        raise ValueError("Dort benzersiz ufuk gerekli.")

    allowed = [
        "machine_id",
        "timestamp",
        "hedef_zamani",
        "veri_bolumu",
        "tahmin_dakika",
        "mevcut_cpu",
        "observed_regime",
        *PREDICTION_COLUMNS.values(),
    ]

    columns = [
        column
        for column in allowed
        if column in predictions.columns
    ]

    result = predictions[columns].copy()

    result = result.sort_values(
        "tahmin_dakika"
    )

    return result.to_csv(
        index=False
    ).encode("utf-8-sig")


def prepare_performance_table(performance, horizon):
    """Kayitli Test metriklerini MAE sirasina dizer."""

    horizon = int(horizon)

    if horizon not in HORIZONS:
        raise ValueError("Gecersiz tahmin ufku.")

    required = {
        "model",
        "tahmin_dakika",
        "MAE",
        "RMSE",
        "MASE",
    }

    missing = required.difference(performance.columns)

    if missing:
        raise ValueError(f"Eksik metrikler: {sorted(missing)}")

    data = performance.copy(deep=True)

    if "veri_bolumu" in data.columns:
        data = data[
            data["veri_bolumu"].astype(str).str.lower()
            == "test"
        ]

    data = data[
        pd.to_numeric(data["tahmin_dakika"]) == horizon
    ].copy()

    if (
        len(data) != 9
        or set(data["model"]) != set(PREDICTION_COLUMNS)
    ):
        raise ValueError("Dokuz benzersiz model kaydi gerekli.")

    for column in ["MAE", "RMSE", "MASE"]:
        data[column] = pd.to_numeric(
            data[column], errors="raise"
        )

        if not np.isfinite(data[column]).all():
            raise ValueError("Sonlu olmayan performans degeri.")

    data = data.sort_values("MAE").reset_index(drop=True)

    data["MAE_sirasi"] = range(1, len(data) + 1)

    data["sabit_secilen_model"] = (
        data["model"] == SELECTED_MODEL
    )

    return data
