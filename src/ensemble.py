import json
import numpy as np
import pandas as pd

from .data_loader import (
    MACHINE_IDS,
    HORIZONS,
    verified_source,
    history_until
)

from .models import (
    model_path,
    ENSEMBLE_FILES
)

from .forecast import (
    forecast_at,
    PREDICTION_COLUMNS
)


REGIMES = (
    "Normal",
    "Ani_Yukselis",
    "Ani_Dusus",
    "Bilinmiyor"
)

BASE_NAMES = tuple(
    PREDICTION_COLUMNS.keys()
)

BASE_COLUMNS = tuple(
    PREDICTION_COLUMNS.values()
)

WEIGHT_COLUMNS = (
    "w_naive",
    "w_arima",
    "w_lightgbm",
    "w_lstm",
    "w_patchtst"
)

ENSEMBLE_COLUMNS = {
    "Simple Average Ensemble": "pred_simple",
    "Weighted Ensemble": "pred_weighted",
    "Horizon-Aware Ensemble": "pred_horizon_aware",
    "Regime-Aware Ensemble": "pred_regime_aware"
}

ALL_PREDICTION_COLUMNS = {
    **PREDICTION_COLUMNS,
    **ENSEMBLE_COLUMNS
}


# ============================================================
# SABIT REJIM ESIKLERI VE MASE OLCEKLERI
# ============================================================

def load_thresholds():

    frame = pd.read_csv(
        verified_source("regime_thresholds"),
        float_precision="round_trip"
    )

    frame = frame.loc[
        frame["fold"].eq("Final")
    ].copy()

    assert len(frame) == 140

    assert not frame.duplicated(
        ["machine_id", "tahmin_dakika"]
    ).any()

    expected = {
        (m, h)
        for m in MACHINE_IDS
        for h in HORIZONS
    }

    actual = set(
        zip(
            frame["machine_id"],
            frame["tahmin_dakika"]
        )
    )

    assert actual == expected

    assert np.isfinite(
        frame[
            ["yukselis_esigi", "dusus_esigi"]
        ].to_numpy(dtype=float)
    ).all()

    assert frame["yukselis_esigi"].gt(0).all()

    assert np.array_equal(
        frame["dusus_esigi"].to_numpy(),
        -frame["yukselis_esigi"].to_numpy()
    )

    return frame.set_index(
        ["machine_id", "tahmin_dakika"]
    ).sort_index()


def load_mase_scales():

    frame = pd.read_csv(
        verified_source("mase_scales"),
        float_precision="round_trip"
    )

    frame = frame.loc[
        frame["fold"].eq("Final")
    ].copy()

    assert len(frame) == 35
    assert frame["machine_id"].is_unique

    assert set(frame["machine_id"]) == set(
        MACHINE_IDS
    )

    assert np.isfinite(
        frame["mase_olcegi"]
    ).all()

    assert frame["mase_olcegi"].gt(0).all()

    return frame.set_index(
        "machine_id"
    )["mase_olcegi"].sort_index()


# ============================================================
# SABIT AGIRLIK DOSYALARI
# ============================================================

def read_json(filename):

    with open(
        model_path(filename),
        encoding="utf-8"
    ) as file:

        return json.load(file)


def select_weight(frame, horizon, regime="Tum"):

    selected = frame.loc[
        frame["tahmin_dakika"].eq(horizon)
        & frame["observed_regime"].eq(regime)
    ]

    if len(selected) != 1:
        raise ValueError(
            f"Agirlik grubu bulunamadi: "
            f"{horizon}, {regime}"
        )

    return selected[
        list(WEIGHT_COLUMNS)
    ].iloc[0].to_numpy(dtype=np.float64)


def load_ensemble_resources():

    simple_json = read_json(
        "OpenStack_Simple_Average_Ensemble.json"
    )

    assert tuple(
        simple_json["base_models"]
    ) == BASE_NAMES

    simple = np.array([
        simple_json["weights"][name]
        for name in BASE_NAMES
    ], dtype=np.float64)

    assert np.allclose(
        simple,
        np.full(5, 0.2),
        atol=1e-12,
        rtol=0
    )

    tables = {}

    definitions = {
        "Weighted Ensemble": ("Weighted", 1),
        "Horizon-Aware Ensemble": ("Horizon_Aware", 4),
        "Regime-Aware Ensemble": ("Regime_Aware", 16)
    }

    for name, (filename, expected_count) in definitions.items():

        source = read_json(
            f"OpenStack_{filename}_Ensemble.json"
        )

        table = pd.DataFrame(
            source["weights"]
        )

        assert len(table) == expected_count
        assert table["fold"].eq("Final").all()

        weights = table[
            list(WEIGHT_COLUMNS)
        ].to_numpy(dtype=float)

        assert np.isfinite(weights).all()
        assert (weights >= 0).all()

        assert np.allclose(
            weights.sum(axis=1),
            1.0,
            atol=1e-12,
            rtol=0
        )

        tables[name] = table

    # JSON kayitlari ile CSV kayitlari karsilastirilir.

    weight_csv = pd.read_csv(
        verified_source("ensemble_weights"),
        float_precision="round_trip"
    )

    assert len(weight_csv) == 21
    assert weight_csv["fold"].eq("Final").all()

    for name, table in tables.items():

        csv_group = weight_csv.loc[
            weight_csv["model"].eq(name)
        ]

        assert len(csv_group) == len(table)

        for _, row in table.iterrows():

            h = int(row["tahmin_dakika"])
            r = row["observed_regime"]

            json_weights = select_weight(
                table, h, r
            )

            csv_weights = select_weight(
                csv_group, h, r
            )

            assert np.allclose(
                json_weights,
                csv_weights,
                atol=1e-12,
                rtol=0
            )

    weighted = select_weight(
        tables["Weighted Ensemble"],
        0,
        "Tum"
    )

    horizon_weights = {}

    regime_weights = {}

    for h in HORIZONS:

        horizon_weights[h] = select_weight(
            tables["Horizon-Aware Ensemble"],
            h,
            "Tum"
        )

        for regime in REGIMES:

            regime_weights[(h, regime)] = select_weight(
                tables["Regime-Aware Ensemble"],
                h,
                regime
            )

        # Orijinal fallback protokolu.

        assert np.allclose(
            regime_weights[(h, "Bilinmiyor")],
            horizon_weights[h],
            atol=1e-12,
            rtol=0
        )

    return {
        "thresholds": load_thresholds(),
        "mase_scales": load_mase_scales(),
        "simple": simple,
        "weighted": weighted,
        "horizon": horizon_weights,
        "regime": regime_weights,
        "weight_table": weight_csv
    }


# ============================================================
# NEDENSEL REJIM HESABI
# ============================================================

def label_regime(delta, threshold):

    if not np.isfinite(delta):

        return "Bilinmiyor"

    if delta > threshold:

        return "Ani_Yukselis"

    if delta < -threshold:

        return "Ani_Dusus"

    return "Normal"


def regime_at(
    machine_data,
    origin,
    horizon,
    resources
):

    if horizon not in HORIZONS:
        raise ValueError("Gecersiz tahmin ufku.")

    # Rejim icin gelecekteki gozlemler kullanilmaz.

    history = history_until(
        machine_data,
        origin,
        slots=horizon // 5 + 1
    )

    machine_id = str(
        history["machine_id"].iloc[-1]
    )

    threshold = float(
        resources["thresholds"].loc[
            (machine_id, horizon),
            "yukselis_esigi"
        ]
    )

    # Doldurulmus olcumler rejim hesabina girmez.

    raw = history[
        "cpu_original"
    ].where(
        history["is_observed"].astype(bool)
    ).to_numpy(dtype=float)

    delta = float(
        raw[-1] - raw[0]
    )

    regime = label_regime(
        delta,
        threshold
    )

    return {
        "observed_regime": regime,
        "regime_delta": delta,
        "regime_threshold": threshold
    }


# ============================================================
# DORT ENSEMBLE TAHMINI
# ============================================================

def combine_predictions(
    base_predictions,
    horizon,
    observed_regime,
    resources
):

    if horizon not in HORIZONS:
        raise ValueError("Gecersiz tahmin ufku.")

    if observed_regime not in REGIMES:
        raise ValueError("Gecersiz rejim.")

    prediction = np.asarray(
        base_predictions,
        dtype=np.float64
    )

    assert prediction.shape == (5,)
    assert np.isfinite(prediction).all()

    w_simple = resources["simple"]
    w_weighted = resources["weighted"]

    w_horizon = resources["horizon"][horizon]

    w_regime = resources["regime"][
        (horizon, observed_regime)
    ]

    return {
        "pred_simple": float(
            prediction @ w_simple
        ),
        "pred_weighted": float(
            prediction @ w_weighted
        ),
        "pred_horizon_aware": float(
            prediction @ w_horizon
        ),
        "pred_regime_aware": float(
            prediction @ w_regime
        ),
        **dict(
            zip(
                WEIGHT_COLUMNS,
                w_regime
            )
        )
    }


# ============================================================
# DOKUZ MODEL ORTAK TAHMIN MOTORU
# ============================================================

def add_ensembles(
    base_frame,
    machine_data,
    resources
):

    assert len(base_frame) == 4

    assert set(
        base_frame["tahmin_dakika"]
    ) == set(HORIZONS)

    assert base_frame["machine_id"].nunique() == 1
    assert base_frame["timestamp"].nunique() == 1

    rows = []

    for _, row in base_frame.iterrows():

        h = int(row["tahmin_dakika"])

        origin = row["timestamp"]

        machine_id = str(
            row["machine_id"]
        )

        regime_info = regime_at(
            machine_data,
            origin,
            h,
            resources
        )

        regime = regime_info[
            "observed_regime"
        ]

        predictions = row[
            list(BASE_COLUMNS)
        ].to_numpy(dtype=float)

        ensembles = combine_predictions(
            predictions,
            h,
            regime,
            resources
        )

        result = row.to_dict()

        result.update(regime_info)

        result.update(ensembles)

        result["mase_olcegi"] = float(
            resources["mase_scales"].loc[
                machine_id
            ]
        )

        result["regime_fallback"] = (
            regime == "Bilinmiyor"
        )

        rows.append(result)

    result = pd.DataFrame(rows)

    assert np.isfinite(
        result[
            list(ALL_PREDICTION_COLUMNS.values())
        ].to_numpy(dtype=float)
    ).all()

    return result.sort_values(
        "tahmin_dakika"
    ).reset_index(drop=True)


def forecast_all_at(
    machine_data,
    origin,
    models,
    resources
):

    # Tahmin motoruna yalnizca gecmis veri verilir.

    prefix = machine_data.loc[
        machine_data["timestamp"] <= pd.Timestamp(origin)
    ].copy()

    base = forecast_at(
        prefix,
        origin,
        models
    )

    return add_ensembles(
        base,
        prefix,
        resources
    )
