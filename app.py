from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.data_loader import (
    MACHINE_IDS,
    load_machine_data,
)

from src.models import load_base_models

from src.ensemble import (
    load_ensemble_resources,
    forecast_all_at,
)


# ------------------------------------------------------------
# Sayfa yapilandirmasi
# ------------------------------------------------------------

st.set_page_config(
    page_title="CloudPulse | CPU Forecasting",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

HORIZONS = [5, 15, 30, 60]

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

REGIME_LABELS = {
    "Normal": "Normal",
    "Ani_Yukselis": "Ani yükseliş",
    "Ani_Dusus": "Ani düşüş",
    "Bilinmiyor": "Bilinmiyor",
}


# ------------------------------------------------------------
# Gorsel tasarim
# ------------------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0B1220;
    }

    [data-testid="stSidebar"] {
        background-color: #111C30;
    }

    [data-testid="stMetric"] {
        background-color: #142136;
        border: 1px solid #263954;
        border-radius: 14px;
        padding: 18px;
    }

    div.stButton > button {
        background-color: #0284C7;
        border: 1px solid #38BDF8;
        color: white;
        border-radius: 10px;
        font-weight: 600;
        min-height: 45px;
    }

    div.stButton > button:hover {
        background-color: #0369A1;
        color: white;
    }

    .cloudpulse-title {
        font-size: 40px;
        font-weight: 750;
        color: #38BDF8;
        margin-bottom: 0;
    }

    .cloudpulse-subtitle {
        color: #A9BBD0;
        font-size: 17px;
        margin-bottom: 25px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Onbellek ve kaynak yukleme
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_models():
    return load_base_models()


@st.cache_resource(show_spinner=False)
def get_ensemble_resources():
    return load_ensemble_resources()


@st.cache_data(
    show_spinner=False,
    max_entries=3,
)
def get_machine_data(machine_id):
    return load_machine_data(machine_id)


def eligible_times(data, split='Test'):

    df = data.sort_values("timestamp").reset_index(
        drop=True
    )

    cpu = pd.to_numeric(
        df["cpu_usage"],
        errors="coerce",
    )

    finite = pd.Series(
        np.isfinite(cpu.to_numpy()),
        index=df.index,
    )

    valid_history = (
        finite.astype(int)
        .rolling(289, min_periods=289)
        .sum()
        .eq(289)
    )

    valid = (
        valid_history
        & df["is_observed"].fillna(False).astype(bool)
        & df["veri_bolumu"].eq(split)
    )

    times = pd.to_datetime(
        df.loc[valid, "timestamp"],
        utc=True,
    )

    if split == "Validation":

        validation_end = pd.to_datetime(
            df.loc[
                df["veri_bolumu"].eq("Validation"),
                "timestamp"
            ],
            utc=True,
        ).max()

        times = times.loc[
            times + pd.Timedelta(minutes=60)
            <= validation_end
        ]

    return times.drop_duplicates().sort_values()


# ------------------------------------------------------------
# Uygulama basligi
# ------------------------------------------------------------

st.markdown(
    '<div class="cloudpulse-title">☁ CloudPulse</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="cloudpulse-subtitle">
    Sunucu CPU Kullanımı Tahmin ve Analiz Sistemi
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "OpenStack 2024–2025 • Tarihsel veri üzerinden tahmin"
)


# ------------------------------------------------------------
# Sol kontrol paneli
# ------------------------------------------------------------

with st.sidebar:

    st.header("Tahmin Ayarları")

    # CLOUDPULSE_17_8B

    split = st.selectbox(
        "Veri bölümü",
        options=["Train", "Validation", "Test"],
        index=2,
        format_func=lambda value: {
            "Train": "Train - Eğitim dönemi",
            "Validation": "Validation - Doğrulama dönemi",
            "Test": "Test - Bağımsız test dönemi",
        }[value],
        key="split_selector",
    )

    if split == "Train":

        st.caption(
            "Geçmiş CPU inceleme modu"
        )

    elif split == "Validation":

        st.caption(
            "Doğrulama modu - bağımsız Test değildir"
        )

    else:

        st.caption(
            "Bağımsız Test tahmin modu"
        )

    machine_id = st.selectbox(
        "Sanal sunucu",
        options=list(MACHINE_IDS),
        key="machine_selector",
    )

    horizon = st.selectbox(
        "Tahmin ufku",
        options=HORIZONS,
        format_func=lambda h: f"{h} dakika",
        key="horizon_selector",
        disabled=(split == "Train"),
    )

    with st.spinner("Sunucu verileri yükleniyor..."):

        machine_data = get_machine_data(machine_id)

        if split == "Train":

            times = pd.to_datetime(
                machine_data.loc[
                    machine_data["veri_bolumu"].eq("Train"),
                    "timestamp",
                ],
                utc=True,
            ).drop_duplicates().sort_values()

        else:

            times = eligible_times(
                machine_data,
                split=split,
            )

    if times.empty:
        st.warning(
            "Bu sunucu için uygun tahmin penceresi yok."
        )
        st.stop()

    dates = sorted(times.dt.date.unique().tolist())

    selected_date = st.selectbox(
        "Tahmin tarihi (UTC)",
        options=dates,
        index=len(dates) // 2,
        key=f"date_{split}_{machine_id}",
    )

    daily_times = times[
        times.dt.date == selected_date
    ]

    clock_options = (
        daily_times.dt.strftime("%H:%M")
        .drop_duplicates()
        .tolist()
    )

    selected_time = st.selectbox(
        "Tahmin saati (UTC)",
        options=clock_options,
        index=len(clock_options) // 2,
        key=f"time_{split}_{machine_id}_{selected_date}",
    )

    origin = pd.Timestamp(
        f"{selected_date} {selected_time}",
        tz="UTC",
    )

    run_forecast = st.button(
        "Tahmin Oluştur",
        key="run_forecast",
        disabled=(split == "Train"),
        width="stretch",
        type="primary",
    )

    st.divider()

    st.caption(
        "9 tahmin modeli · 35 sanal sunucu"
    )

    st.caption(
        "Geçmiş pencere: 289 zaman slotu"
    )

    st.caption(
        "Çalıştırma cihazı: CPU"
    )

    st.info(
        "Bu uygulama gerçek tarihsel verilerle "
        "çalışır. Canlı sunucu bağlantısı içermez."
    )


# ------------------------------------------------------------
# Train gecmis inceleme ekrani

if split == "Train":

    from src.history_view import training_history

    # Onceki tahmin seciminin Train ekranina tasinmasini onle.
    st.session_state.pop("forecast_result", None)
    st.session_state.pop("forecast_selection", None)

    st.subheader("Eğitim Dönemi CPU Geçmişi")

    st.info(
        "Eğitim dönemi yalnızca geçmiş veri incelemesi "
        "için kullanılmaktadır. Bu modda kayıtlı "
        "modellerle tahmin üretilmez."
    )

    history_fig, train_history, train_summary = (
        training_history(
            machine_data,
            origin,
        )
    )

    st.caption(
        f"Sunucu: {machine_id} | "
        f"Seçilen zaman: {origin}"
    )

    tc1, tc2, tc3 = st.columns(3)

    tc1.metric(
        "Geçmiş zaman slotu",
        train_summary["slots"],
    )

    tc2.metric(
        "Gerçek CPU ölçümü",
        train_summary["observed"],
    )

    tc3.metric(
        "Doldurulmuş gözlem",
        train_summary["imputed"],
    )

    st.plotly_chart(
        history_fig,
        width="stretch",
        key="training_history_chart",
    )

    st.caption(
        f'Eksik CPU gözlemi: {train_summary["missing"]}'
    )

    st.caption(
        "Yalnızca seçilen zamana kadar olan "
        "eğitim gözlemleri görüntülenmektedir."
    )

    st.stop()


# Validation bilgilendirmesi

if split == "Validation":

    st.warning(
        "Validation sonuçları bağımsız Test sonucu değildir. "
        "Nihai model seçimi bu dönem kullanılarak yapılmıştır."
    )


# Tahmin motorunu calistir
# ------------------------------------------------------------

selection = (
    machine_id,
    str(origin),
)

if run_forecast:

    try:

        with st.spinner(
            "Dokuz model CPU tahminlerini oluşturuyor..."
        ):

            started = time.perf_counter()

            models = get_models()

            resources = get_ensemble_resources()

            result = forecast_all_at(
                machine_data,
                origin,
                models,
                resources,
            )

            result = (
                result.sort_values("tahmin_dakika")
                .reset_index(drop=True)
            )

            assert len(result) == 4

            assert result[
                "veri_bolumu"
            ].eq(split).all()

            assert (
                result["tahmin_dakika"].tolist()
                == HORIZONS
            )

            pred_cols = list(
                PREDICTION_COLUMNS.values()
            )

            assert np.isfinite(
                result[pred_cols].to_numpy(dtype=float)
            ).all()

            elapsed = (
                time.perf_counter() - started
            )

            st.session_state["forecast_result"] = result

            st.session_state["forecast_selection"] = (
                selection
            )

            st.session_state["forecast_elapsed"] = (
                elapsed
            )

    except Exception as exc:

        st.session_state.pop(
            "forecast_result", None
        )

        st.session_state.pop(
            "forecast_selection", None
        )

        st.error(
            f"Tahmin oluşturulamadı: {exc}"
        )

        st.stop()


# ------------------------------------------------------------
# Baslangic ekrani
# ------------------------------------------------------------

if (
    "forecast_result" not in st.session_state
    or st.session_state.get(
        "forecast_selection"
    ) != selection
):

    st.subheader("CPU Tahmin Paneli")

    col1, col2, col3 = st.columns(3)

    col1.metric("Sanal sunucu", len(MACHINE_IDS))
    col2.metric("Tahmin modeli", 9)
    col3.metric("Tahmin ufku", 4)

    st.info(
        "Sol menüden sunucu, tarih ve saat seçerek "
        "Tahmin Oluştur düğmesine basınız."
    )

    st.caption(
        "Nihai seçilen model: LightGBM"
    )

    st.caption(
        "Araştırma modeli: Regime-Aware Ensemble"
    )

    st.stop()


# ------------------------------------------------------------
# Tahmin sonuclari
# ------------------------------------------------------------

result = st.session_state[
    "forecast_result"
].copy()

selected = result.loc[
    result["tahmin_dakika"].eq(horizon)
].iloc[0]

regime = REGIME_LABELS.get(
    selected["observed_regime"],
    str(selected["observed_regime"]),
)

st.success(
    f"{machine_id} için tahminler hazır."
)

st.caption(
    f"Tahmin başlangıcı: {origin} | "
    f"Seçilen ufuk: {horizon} dakika"
)

st.subheader("CPU Kullanım Özeti")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Mevcut CPU",
    f'%{selected["mevcut_cpu"]:.2f}',
)

c2.metric(
    "LightGBM Tahmini",
    f'%{selected["pred_lightgbm"]:.2f}',
)

c3.metric(
    "Regime-Aware Tahmini",
    f'%{selected["pred_regime_aware"]:.2f}',
)

c4.metric(
    "Gözlenen Rejim",
    regime,
)

st.caption(
    "LightGBM, Validation MAE sonucuna göre "
    "seçilmiş sabit nihai modeldir. "
    "Regime-Aware Ensemble araştırma modelidir."
)


# ------------------------------------------------------------
# Dokuz model ve dort ufuk karsilastirmasi
# ------------------------------------------------------------

st.divider()

st.subheader("Çok Ufuklu CPU Tahminleri (%)")

comparison = result[
    list(PREDICTION_COLUMNS.values())
].copy()

comparison.columns = list(
    PREDICTION_COLUMNS.keys()
)

comparison.index = [
    f"{int(h)} dk"
    for h in result["tahmin_dakika"]
]

st.dataframe(
    comparison.round(4),
    width="stretch",
)


# ------------------------------------------------------------
# Secilen tahmin ufku
# ------------------------------------------------------------

st.subheader(
    f"{horizon} Dakikalık Model Karşılaştırması"
)

single_horizon = pd.DataFrame({
    "Model": list(PREDICTION_COLUMNS.keys()),
    "CPU Tahmini (%)": [
        float(selected[column])
        for column in PREDICTION_COLUMNS.values()
    ],
})

st.dataframe(
    single_horizon.round(4),
    hide_index=True,
    width="stretch",
)


# ------------------------------------------------------------
# Regime-Aware model agirliklari
# ------------------------------------------------------------

st.subheader("Regime-Aware Ensemble Ağırlıkları")

weight_columns = {
    "Naive Forecast": "w_naive",
    "ARIMA": "w_arima",
    "LightGBM": "w_lightgbm",
    "LSTM": "w_lstm",
    "PatchTST": "w_patchtst",
}

weights = pd.DataFrame({
    "Temel Model": list(weight_columns.keys()),
    "Ağırlık (%)": [
        float(selected[column]) * 100
        for column in weight_columns.values()
    ],
})

st.dataframe(
    weights.round(4),
    hide_index=True,
    width="stretch",
)

st.caption(
    "Ağırlıklar yalnızca önceden öğrenilmiş "
    "Train OOF sonuçlarına dayanmaktadır."
)

if bool(selected.get("regime_fallback", False)):

    st.warning(
        "Rejim bilinmediği için Horizon-Aware "
        "ağırlıkları kullanılmıştır."
    )


# CLOUDPULSE_17_8_START

from src.charts import (
    history_forecast_figure,
    model_comparison_figure,
    regime_weights_figure,
)

st.divider()

st.subheader("CPU Kullanım ve Tahmin Analizi")

graph_col1, graph_col2 = st.columns([3, 1])

with graph_col1:

    chart_models = st.multiselect(
        "Grafikte gösterilecek tahmin modelleri",
        options=list(
            PREDICTION_COLUMNS.keys()
        ),
        default=[
            "LightGBM",
            "Regime-Aware Ensemble",
        ],
        key="chart_model_selection",
    )

with graph_col2:

    show_real_targets = st.checkbox(
        "Gerçekleşen CPU değerleri",
        value=True,
        key="chart_show_actual",
    )

history_fig = history_forecast_figure(
    machine_data,
    origin,
    result,
    selected_models=chart_models,
    show_actual=show_real_targets,
)

st.plotly_chart(
    history_fig,
    width="stretch",
    key="cpu_history_forecast_chart",
)

st.caption(
    "Son 24 saatlik CPU geçmişi ve dört tahmin noktası. "
    "Gerçekleşen gelecek değerler yalnızca değerlendirme "
    "amacıyla gösterilir; model girdisi değildir."
)

chart_left, chart_right = st.columns(
    [3, 2],
    gap="large",
)

with chart_left:

    st.subheader(
        f"{horizon} dk Model Tahminleri"
    )

    st.plotly_chart(
        model_comparison_figure(selected),
        width="stretch",
        key="nine_model_comparison_chart",
    )

    st.caption(
        "Çubuklar tahmin edilen CPU kullanımını gösterir; "
        "model doğruluk sıralaması değildir."
    )

with chart_right:

    st.subheader(
        "Ensemble Ağırlıkları"
    )

    st.plotly_chart(
        regime_weights_figure(selected),
        width="stretch",
        key="regime_weights_chart",
    )

    st.caption(
        f"Gözlenen rejim: {regime} | "
        f"Tahmin ufku: {horizon} dakika"
    )

# CLOUDPULSE_17_8_END

# ------------------------------------------------------------
# Fiziksel aralik uyarisi
# ------------------------------------------------------------

values = result[
    list(PREDICTION_COLUMNS.values())
].to_numpy(dtype=float)

outside_count = int(
    ((values < 0) | (values > 100)).sum()
)

if outside_count:

    st.warning(
        f"{outside_count} tahmin fiziksel CPU "
        "aralığının dışındadır. Bilimsel deney "
        "protokolü gereği tahminler değiştirilmemiştir."
    )


# ------------------------------------------------------------
# Alt bilgi
# ------------------------------------------------------------

st.divider()

st.caption(
    "Uygulama tahmin oluşturma süresi "
    "(hazırlık ve gerekli ilk yüklemeler dahil): "
    f'{st.session_state["forecast_elapsed"]:.3f} saniye'
)

st.caption(
    "CloudPulse • OpenStack CPU Forecasting "
    "• 9 Model • 4 Tahmin Ufku"
)


# CLOUDPULSE_DECISION_PANEL_179B
from src.decision_panel import render_decision_panel

if "forecast_result" in st.session_state:

    render_decision_panel(
        st.session_state["forecast_result"]
    )

# CLOUDPULSE_DECISION_PANEL_179B_END

