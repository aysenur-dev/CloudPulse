import numpy as np
import pandas as pd
import torch
from torch import nn
import lightgbm as lgb

from .data_loader import (
    MACHINE_IDS,
    HORIZONS,
    verified_source
)


DEVICE = "cpu"
WINDOW = 24
CPU_SCALE = 100.0

FEATURE_NAMES = (
    "cpu_usage",
    "lag_1",
    "lag_3",
    "lag_6",
    "lag_12",
    "lag_288",
    "rolling_mean_3",
    "rolling_std_3",
    "rolling_min_3",
    "rolling_max_3",
    "rolling_mean_6",
    "rolling_std_6",
    "rolling_min_6",
    "rolling_max_6",
    "rolling_mean_12",
    "rolling_std_12",
    "rolling_min_12",
    "rolling_max_12",
    "rolling_mean_288",
    "rolling_std_288",
    "rolling_min_288",
    "rolling_max_288",
    "hour",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "diff_1",
    "diff_3",
    "diff_12",
    "missing_count_24",
    "missing_count_288",
    "machine_id",
)

BASE_MODEL_FILES = (
    "ARIMA_Final_Parametreler.csv",
    "LightGBM_Final_5dk.txt",
    "LightGBM_Final_15dk.txt",
    "LightGBM_Final_30dk.txt",
    "LightGBM_Final_60dk.txt",
    "LSTM_Final.pt",
    "PatchTST_Final.pt",
)

ENSEMBLE_FILES = (
    "OpenStack_Simple_Average_Ensemble.json",
    "OpenStack_Weighted_Ensemble.json",
    "OpenStack_Horizon_Aware_Ensemble.json",
    "OpenStack_Regime_Aware_Ensemble.json",
)


def model_path(filename):

    return verified_source(
        f"model:{filename}"
    )


# ============================================================
# NAIVE FORECAST
# ============================================================

def naive_forecast(current_cpu):

    values = np.asarray(
        current_cpu,
        dtype=np.float64
    ).reshape(-1)

    if not np.isfinite(values).all():
        raise ValueError("Gecersiz CPU girdisi.")

    return np.repeat(
        values[:, None],
        len(HORIZONS),
        axis=1
    )


# ============================================================
# ARIMA
# ============================================================

def load_arima():

    path = model_path(
        "ARIMA_Final_Parametreler.csv"
    )

    frame = pd.read_csv(path)

    required = {
        "machine_id",
        "sabit",
        "phi1",
        "phi2",
        "spektral_yaricap",
        "p", "d", "q",
        "fold"
    }

    if not required.issubset(frame.columns):
        raise ValueError("ARIMA semasi hatali.")

    assert len(frame) == 35
    assert frame["machine_id"].is_unique

    assert set(frame["machine_id"]) == set(
        MACHINE_IDS
    )

    assert frame["p"].eq(2).all()
    assert frame["d"].eq(0).all()
    assert frame["q"].eq(0).all()
    assert frame["fold"].eq("Final").all()

    assert frame["spektral_yaricap"].lt(1).all()

    assert np.isfinite(
        frame[["sabit", "phi1", "phi2"]]
        .to_numpy(dtype=float)
    ).all()

    return frame.set_index(
        "machine_id"
    ).sort_index()


# ============================================================
# LIGHTGBM
# ============================================================

def load_lightgbm():

    models = {}

    for horizon in HORIZONS:

        path = model_path(
            f"LightGBM_Final_{horizon}dk.txt"
        )

        model = lgb.Booster(
            model_file=str(path)
        )

        assert tuple(
            model.feature_name()
        ) == FEATURE_NAMES

        assert model.num_feature() == 35
        assert model.num_trees() == 150

        categories = model.pandas_categorical

        assert categories is not None
        assert len(categories) == 1

        assert set(categories[0]) == set(
            MACHINE_IDS
        )

        models[horizon] = model

    return models


# ============================================================
# ORIJINAL LSTM MIMARISI
# ============================================================

class CloudPulseOpenStackLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=2,
            hidden_size=24,
            num_layers=1,
            batch_first=True
        )

        self.embedding = nn.Embedding(
            num_embeddings=35,
            embedding_dim=8
        )

        self.head = nn.Sequential(
            nn.Linear(24 + 8, 32),
            nn.ReLU(),
            nn.Linear(32, 4)
        )

    def forward(self, x, machine):

        cikti, _ = self.lstm(x)

        gizli = cikti[:, -1, :]

        makine = self.embedding(machine)

        birlesik = torch.cat(
            [gizli, makine],
            dim=1
        )

        fark = self.head(birlesik)

        mevcut_cpu = x[:, -1, 0:1]

        return mevcut_cpu + fark


# ============================================================
# ORIJINAL PATCHTST MIMARISI
# ============================================================

class CloudPulseOpenStackPatchTST(nn.Module):

    def __init__(self):

        super().__init__()

        self.patch_length = 6
        self.stride = 3
        self.patch_count = 7
        self.d_model = 16

        self.patch_embedding = nn.Linear(
            self.patch_length,
            self.d_model
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                self.patch_count,
                self.d_model
            )
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=4,
            dim_feedforward=32,
            dropout=0.0,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        self.machine_embedding = nn.Embedding(
            num_embeddings=35,
            embedding_dim=8
        )

        self.head = nn.Sequential(
            nn.Linear(2 * 7 * 16 + 8, 32),
            nn.GELU(),
            nn.Linear(32, 4)
        )

    def forward(self, x, machine):

        batch_size = x.shape[0]

        z = x.transpose(1, 2)

        z = z.unfold(
            dimension=2,
            size=self.patch_length,
            step=self.stride
        )

        z = z.reshape(
            batch_size * 2,
            self.patch_count,
            self.patch_length
        )

        z = self.patch_embedding(z)

        z = z + self.position_embedding

        z = self.encoder(z)

        z = z.reshape(
            batch_size, -1
        )

        machine_info = self.machine_embedding(
            machine
        )

        z = torch.cat(
            [z, machine_info],
            dim=1
        )

        fark = self.head(z)

        mevcut_cpu = x[:, -1, 0:1]

        return mevcut_cpu + fark


# ============================================================
# DERIN OGRENME CHECKPOINT YUKLEME
# ============================================================

def load_deep_model(model_name):

    if model_name == "LSTM":

        filename = "LSTM_Final.pt"
        model_class = CloudPulseOpenStackLSTM
        expected_parameters = 4156

    elif model_name == "PatchTST":

        filename = "PatchTST_Final.pt"
        model_class = CloudPulseOpenStackPatchTST
        expected_parameters = 10316

    else:

        raise ValueError(
            f"Gecersiz model: {model_name}"
        )

    checkpoint = torch.load(
        model_path(filename),
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["window"] == WINDOW

    assert tuple(
        checkpoint["horizons"]
    ) == HORIZONS

    assert tuple(
        checkpoint["machine_ids"]
    ) == MACHINE_IDS

    assert checkpoint["cpu_scale"] == CPU_SCALE

    assert list(
        checkpoint["input_features"]
    ) == [
        "cpu_usage_scaled",
        "is_imputed"
    ]

    assert checkpoint["fold"] == "Final"

    if model_name == "LSTM":

        assert checkpoint["hidden_size"] == 24

    else:

        expected_config = {
            "patch_length": 6,
            "stride": 3,
            "patch_count": 7,
            "d_model": 16,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 32
        }

        for key, value in expected_config.items():
            assert checkpoint[key] == value

    # Yeni egitim yapilmadan mimari ve agirlik yuklenir.

    with torch.random.fork_rng(devices=[]):
        model = model_class().to(DEVICE)

    state_info = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    assert not state_info.missing_keys
    assert not state_info.unexpected_keys

    for name, tensor in model.state_dict().items():

        assert torch.equal(
            tensor,
            checkpoint["model_state_dict"][name]
        )

        assert torch.isfinite(tensor).all()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    assert parameter_count == expected_parameters

    # Uygulamada egitim devre disi.

    model.eval()
    model.requires_grad_(False)

    return model


def load_base_models():

    return {
        "Naive Forecast": naive_forecast,
        "ARIMA": load_arima(),
        "LightGBM": load_lightgbm(),
        "LSTM": load_deep_model("LSTM"),
        "PatchTST": load_deep_model("PatchTST")
    }


def synthetic_deep_input():

    x = torch.zeros(
        (2, WINDOW, 2),
        dtype=torch.float32
    )

    x[:, :, 0] = 0.10

    machines = torch.tensor(
        [0, 34],
        dtype=torch.long
    )

    return x, machines


def synthetic_lightgbm_input(booster):

    frame = pd.DataFrame(
        np.zeros((2, 34)),
        columns=FEATURE_NAMES[:-1]
    )

    categories = booster.pandas_categorical[0]

    frame["machine_id"] = pd.Categorical(
        ["OS_001", "OS_035"],
        categories=categories
    )

    return frame[list(FEATURE_NAMES)]
