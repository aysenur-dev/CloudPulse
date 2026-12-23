import pandas as pd
import plotly.graph_objects as go

from src.charts import apply_theme


def training_history(data, origin):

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

    start = origin - pd.Timedelta(hours=24)

    history = df.loc[
        df["veri_bolumu"].eq("Train")
        & df["timestamp"].between(
            start,
            origin,
            inclusive="both",
        )
    ].copy()

    if history.empty:

        raise ValueError(
            "Seçilen eğitim döneminde geçmiş veri yok."
        )

    assert len(history) <= 289

    assert history["timestamp"].le(origin).all()

    assert history["veri_bolumu"].eq("Train").all()

    observed = history["is_observed"].fillna(
        False
    ).astype(bool)

    imputed = history["is_imputed"].fillna(
        False
    ).astype(bool)

    observed_cpu = history["cpu_usage"].where(
        observed
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["timestamp"],
            y=observed_cpu,
            mode="lines",
            name="Gerçek CPU gözlemi",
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

    filled = history.loc[imputed]

    fig.add_trace(
        go.Scatter(
            x=filled["timestamp"],
            y=filled["cpu_usage"],
            mode="markers",
            name="Geçmişle doldurulmuş değer",
            marker=dict(
                color="#F59E0B",
                size=8,
                symbol="diamond-open",
            ),
        )
    )

    fig.update_xaxes(
        title="Zaman (UTC)",
        rangeslider_visible=True,
        gridcolor="#263954",
    )

    fig.update_yaxes(
        title="CPU Kullanımı (%)",
        rangemode="tozero",
        gridcolor="#263954",
    )

    fig = apply_theme(
        fig,
        height=500,
    )

    summary = {
        "slots": int(len(history)),
        "observed": int(observed.sum()),
        "imputed": int(imputed.sum()),
        "missing": int(
            history["cpu_usage"].isna().sum()
        ),
    }

    return fig, history, summary
