
"""CloudPulse karar destek arayuzu."""

import pandas as pd
import streamlit as st

from src.alerts import (
    HORIZONS,
    PREDICTION_COLUMNS,
    classify_cpu,
    build_capacity_alerts,
    export_predictions_csv,
    out_of_range_report,
    prepare_performance_table,
)

from src.data_loader import load_test_performance


def find_forecast_frame(result):
    """Mevcut tahmin sonucundaki dokuz model tablosunu bulur."""

    required = {
        "machine_id",
        "timestamp",
        "tahmin_dakika",
        *PREDICTION_COLUMNS.values(),
    }

    found = []
    visited = set()

    def search(item):

        if id(item) in visited:
            return

        visited.add(id(item))

        if isinstance(item, pd.DataFrame):

            if required.issubset(item.columns):

                horizons = tuple(sorted(
                    item["tahmin_dakika"].astype(int)
                ))

                if horizons == HORIZONS:
                    found.append(item)

        elif isinstance(item, dict):

            for value in item.values():
                search(value)

        elif isinstance(item, (list, tuple)):

            for value in item:
                search(value)

    search(result)

    if len(found) != 1:
        raise ValueError(
            "Benzersiz dokuz model tahmin tablosu "
            f"bulunamadi. Bulunan: {len(found)}"
        )

    return found[0].copy(deep=True)


def render_decision_panel(result):
    """Dogrulanmis tahmin sonuclari icin karar destek paneli."""

    predictions = find_forecast_frame(result)

    alerts = build_capacity_alerts(predictions)

    st.divider()

    st.header("CPU Kapasite Değerlendirmesi")

    st.caption(
        "Nihai model: LightGBM | "
        "Kapasite eşikleri: %50, %80 ve %90"
    )

    display_labels = {
        "Normal": "Normal yük",
        "Orta Yuk": "Orta yük",
        "Yuksek Yuk": "Yüksek yük",
        "Kritik Yuk": "Kritik yük",
        "Aralik Disi": "Fiziksel aralık dışı",
        "Gecersiz": "Geçersiz tahmin",
    }

    cards = st.columns(4)

    for card, (_, row) in zip(
        cards,
        alerts.iterrows()
    ):

        horizon = int(row["tahmin_dakika"])
        value = float(row["pred_lightgbm"])
        status = row["kapasite_durumu"]

        with card:

            st.metric(
                label=f"{horizon} dakika sonra",
                value=f"%{value:.2f}"
            )

            label = display_labels[status]

            if status == "Normal":
                st.success(label)

            elif status == "Orta Yuk":
                st.info(label)

            elif status == "Yuksek Yuk":
                st.warning(label)

            else:
                st.error(label)

    critical = alerts[
        alerts["kapasite_durumu"] == "Kritik Yuk"
    ]

    high = alerts[
        alerts["kapasite_durumu"] == "Yuksek Yuk"
    ]

    invalid = alerts[
        alerts["kapasite_durumu"].isin(
            ["Aralik Disi", "Gecersiz"]
        )
    ]

    if not invalid.empty:

        st.error(
            "Bir veya daha fazla nihai model tahmini "
            "kapasite değerlendirmesine uygun değil."
        )

    if not critical.empty:

        minutes = ", ".join(
            str(int(h))
            for h in critical["tahmin_dakika"]
        )

        st.error(
            f"Kritik CPU yükü uyarısı: "
            f"{minutes} dakika sonraki tahminler "
            "%90 veya üzerinde."
        )

    if not high.empty:

        minutes = ", ".join(
            str(int(h))
            for h in high["tahmin_dakika"]
        )

        st.warning(
            f"Yüksek CPU yükü uyarısı: "
            f"{minutes} dakika sonrası için yük izlenmelidir."
        )

    if critical.empty and high.empty and invalid.empty:

        st.success(
            "Dört tahmin ufkunda yüksek veya kritik "
            "CPU yükü öngörülmüyor."
        )

    st.caption(
        "Kapasite uyarıları model tahminlerine dayanır; "
        "gelecekteki CPU kullanımını garanti etmez. "
        "Bu eşikler bilimsel rejim eşiklerinden bağımsızdır."
    )

    # ========================================================
    # FIZIKSEL ARALIK KONTROLU
    # ========================================================

    st.subheader("Tahmin Kalite Kontrolü")

    quality = out_of_range_report(predictions)

    total_invalid = int(
        quality["aralik_disi"].sum()
    )

    total_nonfinite = int(
        quality["gecersiz"].sum()
    )

    total_predictions = len(predictions) * len(
        PREDICTION_COLUMNS
    )

    q1, q2, q3 = st.columns(3)

    q1.metric(
        "Toplam model tahmini",
        total_predictions
    )

    q2.metric(
        "Aralık dışı tahmin",
        total_invalid
    )

    q3.metric(
        "Geçersiz tahmin",
        total_nonfinite
    )

    if total_invalid or total_nonfinite:

        st.warning(
            "Bazı tahminler fiziksel CPU aralığının "
            "dışında veya geçersiz. "
            "Orijinal tahmin değerleri korunmuştur."
        )

    else:

        st.success(
            "Tüm model tahminleri sonlu ve "
            "%0–100 fiziksel aralığındadır."
        )

    with st.expander("Model bazında kalite kontrolü"):

        st.dataframe(
            quality,
            hide_index=True,
            width="stretch"
        )

    # ========================================================
    # KAYITLI TEST PERFORMANSI
    # ========================================================

    st.divider()

    st.header("Bağımsız Test Performansı")

    st.caption(
        "Bu tablo daha önce tamamlanan bağımsız "
        "OpenStack Test deneylerinden alınmıştır. "
        "Anlık tahmin hatası değildir."
    )

    performance_horizon = st.selectbox(
        "Test performansı tahmin ufku",
        options=list(HORIZONS),
        format_func=lambda h: f"{h} dakika",
        key="decision_performance_horizon"
    )

    performance = load_test_performance()

    ranked = prepare_performance_table(
        performance,
        performance_horizon
    )

    selected = ranked[
        ranked["sabit_secilen_model"]
    ].iloc[0]

    research = ranked[
        ranked["model"] == "Regime-Aware Ensemble"
    ].iloc[0]

    p1, p2 = st.columns(2)

    p1.metric(
        "LightGBM MAE",
        f"{selected['MAE']:.6f}"
    )

    p2.metric(
        "Regime-Aware MAE",
        f"{research['MAE']:.6f}"
    )

    columns = [
        "MAE_sirasi",
        "model",
        "MAE",
        "RMSE",
        "MASE",
        "Bias",
        "naive_iyilesme_yuzde"
    ]

    columns = [
        c for c in columns
        if c in ranked.columns
    ]

    table = ranked[columns].copy()

    numeric_columns = table.select_dtypes(
        include="number"
    ).columns

    table[numeric_columns] = table[
        numeric_columns
    ].round(6)

    st.dataframe(
        table,
        hide_index=True,
        width="stretch"
    )

    st.info(
        "LightGBM nihai model olarak Validation "
        "aşamasında sabitlenmiştir. "
        "Regime-Aware Ensemble araştırma modelidir. "
        "Test sonuçları model seçimini değiştirmez."
    )

    # ========================================================
    # CSV DISA AKTARMA
    # ========================================================

    st.divider()

    st.header("Tahmin Sonuçlarını İndir")

    machine = str(
        predictions["machine_id"].iloc[0]
    )

    timestamp = pd.Timestamp(
        predictions["timestamp"].iloc[0]
    )

    filename = (
        "CloudPulse_"
        + machine
        + "_"
        + timestamp.strftime("%Y%m%d_%H%M")
        + ".csv"
    )

    st.caption(
        "CSV dosyası seçilen sunucu ve tahmin anı için "
        "dokuz modelin dört ufuktaki tahminlerini içerir. "
        "Gelecekte gerçekleşen CPU hedefleri dahil edilmez."
    )

    st.download_button(
        label="Tahmin sonuçlarını CSV olarak indir",
        data=export_predictions_csv(predictions),
        file_name=filename,
        mime="text/csv",
        key="cloudpulse_prediction_download"
    )

    st.caption(
        f"Sunucu: {machine} | "
        "9 model | 4 tahmin ufku | 36 tahmin"
    )
