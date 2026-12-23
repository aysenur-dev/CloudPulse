import numpy as np
import pandas as pd

import plotly.graph_objects as go


MODEL_COLORS = {
    "Naive Forecast": "#94A3B8",
    "ARIMA": "#64748B",
    "LightGBM": "#38BDF8",
    "LSTM": "#F59E0B",
    "PatchTST": "#10B981",
    "Simple Average Ensemble": "#64748B",
    "Weighted Ensemble": "#94A3B8",
    "Horizon-Aware Ensemble": "#818CF8",
    "Regime-Aware Ensemble": "#C084FC",
}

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

WEIGHT_COLUMNS = {
    "Naive Forecast": "w_naive",
    "ARIMA": "w_arima",
    "LightGBM": "w_lightgbm",
    "LSTM": "w_lstm",
    "PatchTST": "w_patchtst",
}


# ------------------------------------------------------------
# Ortak grafik tasarimi
# ------------------------------------------------------------

def apply_theme(fig, height=430):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        font=dict(
            color="#E2E8F0",
            size=13,
        ),
        height=height,
        margin=dict(
            l=35,
            r=25,
            t=45,
            b=40,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        hoverlabel=dict(
            bgcolor="#142136",
            font_color="#FFFFFF",
        ),
    )

    return fig


# ------------------------------------------------------------
# Gecmis CPU ve gelecek tahmin noktalari
# ------------------------------------------------------------

def history_forecast_figure(
    data,
    origin,
    result,
    selected_models=None,
    show_actual=True,
):

    origin = pd.to_datetime(
        origin,
        utc=True,
    )

    df = data.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
    )

    df = df.sort_values("timestamp")

    start = origin - pd.Timedelta(
        minutes=5 * 288
    )

    history = df.loc[
        df["timestamp"].between(
            start,
            origin,
            inclusive="both",
        )
    ].copy()

    if len(history) != 289:

        raise ValueError(
            "Geçmiş grafik penceresi 289 slot olmalıdır."
        )

    assert history["timestamp"].max() == origin
    assert history["timestamp"].le(origin).all()

    result = result.sort_values(
        "tahmin_dakika"
    ).copy()

    if result["tahmin_dakika"].tolist() != [
        5, 15, 30, 60
    ]:

        raise ValueError(
            "Beklenmeyen tahmin ufukları."
        )

    targets = pd.to_datetime(
        result["hedef_zamani"],
        utc=True,
    )

    expected_targets = (
        origin
        + pd.to_timedelta(
            result["tahmin_dakika"],
            unit="min",
        )
    )

    assert (
        targets.to_numpy()
        == expected_targets.to_numpy()
    ).all()

    assert targets.gt(origin).all()

    fig = go.Figure()

    # Gercek gecmis gozlemler

    observed = history["is_observed"].fillna(
        False
    ).astype(bool)

    imputed = history["is_imputed"].fillna(
        False
    ).astype(bool)

    observed_cpu = history["cpu_usage"].where(
        observed
    )

    fig.add_trace(
        go.Scatter(
            x=history["timestamp"],
            y=observed_cpu,
            mode="lines",
            name="Gerçek CPU geçmişi",
            connectgaps=False,
            line=dict(
                color="#22D3EE",
                width=2,
            ),
            hovertemplate=(
                "%{x}<br>"
                "CPU: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    # Doldurulmus gecmis noktalar

    filled = history.loc[imputed]

    fig.add_trace(
        go.Scatter(
            x=filled["timestamp"],
            y=filled["cpu_usage"],
            mode="markers",
            name="Doldurulmuş geçmiş",
            marker=dict(
                color="#F59E0B",
                size=7,
                symbol="diamond-open",
            ),
            hovertemplate=(
                "%{x}<br>"
                "Doldurulmuş: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    if selected_models is None:

        selected_models = [
            "LightGBM",
            "Regime-Aware Ensemble",
        ]

    symbols = [
        "circle",
        "diamond",
        "square",
        "triangle-up",
        "triangle-down",
        "cross",
        "x",
        "star",
        "hexagon",
    ]

    # Yalnizca dort desteklenen tahmin noktasi

    for i, model in enumerate(selected_models):

        if model not in PREDICTION_COLUMNS:

            raise ValueError(
                "Bilinmeyen model: " + str(model)
            )

        col = PREDICTION_COLUMNS[model]

        fig.add_trace(
            go.Scatter(
                x=targets,
                y=result[col].to_numpy(dtype=float),
                mode="markers",
                name=model + " tahmini",
                marker=dict(
                    color=MODEL_COLORS[model],
                    size=12,
                    symbol=symbols[i % len(symbols)],
                    line=dict(
                        color="#FFFFFF",
                        width=0.7,
                    ),
                ),
                hovertemplate=(
                    "%{x}<br>"
                    "Tahmin: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    # Gelecek gercek degerleri yalnizca degerlendirme icin
    # kullan. Tahmin motoruna geri gonderilmez.

    if show_actual:

        target_rows = df.loc[
            df["timestamp"].isin(targets)
            & df["target_eligible"].fillna(False).astype(bool)
            & df["is_observed"].fillna(False).astype(bool)
            & df["timestamp"].gt(origin)
        ].copy()

        if not target_rows.empty:

            fig.add_trace(
                go.Scatter(
                    x=target_rows["timestamp"],
                    y=target_rows["cpu_usage"],
                    mode="markers",
                    name="Gerçekleşen CPU (değerlendirme)",
                    marker=dict(
                        color="#F8FAFC",
                        size=12,
                        symbol="x",
                    ),
                    hovertemplate=(
                        "%{x}<br>"
                        "Gerçekleşen CPU: %{y:.2f}%"
                        "<extra></extra>"
                    ),
                )
            )

    # Tahmin anini ayir

    fig.add_shape(
        type="line",
        x0=origin,
        x1=origin,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(
            color="#F8FAFC",
            width=1,
            dash="dash",
        ),
    )

    fig.add_annotation(
        x=origin,
        y=1,
        yref="paper",
        text="Tahmin anı",
        showarrow=False,
        xanchor="right",
        bgcolor="#142136",
        font=dict(size=12),
    )

    fig.add_vrect(
        x0=origin,
        x1=targets.max(),
        fillcolor="#38BDF8",
        opacity=0.07,
        line_width=0,
        layer="below",
    )

    fig.update_xaxes(
        title="Zaman (UTC)",
        rangeslider_visible=True,
        gridcolor="#263954",
    )

    fig.update_yaxes(
        title="CPU Kullanımı (%)",
        gridcolor="#263954",
        rangemode="tozero",
        zeroline=True,
    )

    fig.update_layout(
        hovermode="closest",
    )

    return apply_theme(fig, height=520)


# ------------------------------------------------------------
# Dokuz model tahmin karsilastirmasi
# ------------------------------------------------------------

def model_comparison_figure(selected):

    models = list(
        PREDICTION_COLUMNS.keys()
    )

    values = [
        float(selected[column])
        for column in PREDICTION_COLUMNS.values()
    ]

    if not np.isfinite(values).all():

        raise ValueError(
            "Sonlu olmayan model tahmini."
        )

    colors = [
        MODEL_COLORS[m]
        for m in models
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=models,
            orientation="h",
            marker_color=colors,
            text=[
                f"{v:.2f}%"
                for v in values
            ],
            textposition="auto",
            hovertemplate=(
                "%{y}<br>"
                "CPU tahmini: %{x:.4f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_yaxes(
        autorange="reversed",
    )

    fig.update_xaxes(
        title="Tahmin Edilen CPU (%)",
        gridcolor="#263954",
        rangemode="tozero",
    )

    fig.update_layout(
        showlegend=False,
        margin=dict(
            l=175,
            r=45,
            t=20,
            b=40,
        ),
    )

    fig = apply_theme(
        fig,
        height=440,
    )

    fig.update_layout(
        margin=dict(
            l=175,
            r=45,
            t=20,
            b=40,
        )
    )

    return fig


# ------------------------------------------------------------
# Regime-Aware Ensemble agirlik grafigi
# ------------------------------------------------------------

def regime_weights_figure(selected):

    names = list(
        WEIGHT_COLUMNS.keys()
    )

    raw = np.asarray(
        [
            float(selected[c])
            for c in WEIGHT_COLUMNS.values()
        ],
        dtype=float,
    )

    assert np.isfinite(raw).all()
    assert (raw >= 0).all()

    assert np.isclose(
        raw.sum(),
        1.0,
        atol=1e-5,
        rtol=0,
    )

    fig = go.Figure(
        go.Pie(
            labels=names,
            values=raw * 100,
            hole=0.62,
            sort=False,
            marker=dict(
                colors=[
                    MODEL_COLORS[m]
                    for m in names
                ],
                line=dict(
                    color="#0B1220",
                    width=2,
                ),
            ),
            textinfo="percent",
            hovertemplate=(
                "%{label}<br>"
                "Ağırlık: %{value:.4f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.add_annotation(
        x=0.5,
        y=0.5,
        text="100%",
        showarrow=False,
        font=dict(
            size=24,
            color="#F8FAFC",
        ),
    )

    fig = apply_theme(
        fig,
        height=400,
    )

    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.12,
            x=0.5,
            xanchor="center",
        )
    )

    return fig
