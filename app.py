"""
app.py
======
Entry point Streamlit – IDR/USD Exchange Rate Forecasting & Analysis AI Agent.

Jalankan dengan:
    streamlit run app.py

Arsitektur UI:
  ┌─────────────────┬────────────────────────────────────────────────────┐
  │   Sidebar       │            Main Panel                              │
  │  • Sumber data  │  Tab 1: Grafik & Proyeksi (baseline + hybrid)      │
  │  • Horizon      │  Tab 2: Statistik Ringkasan                        │
  │  • Sentimen     │  Tab 3: Berita Terkini & Katalis                   │
  │  • Tombol run   │  Tab 4: Chat RupiahAI                              │
  └─────────────────┴────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from modules.ai_agent import (
    analyze_news_sentiment,
    get_groq_model,
    get_welcome_message,
    stream_chat_response,
)
from modules.data_fetcher import fetch_from_csv, fetch_from_yfinance
from modules.forecaster import (
    ForecastResult,
    apply_news_adjustment,
    format_forecast_for_agent,
    run_forecast,
)
from modules.news_loader import fetch_news
from modules.preprocessor import build_summary_stats, preprocess

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="RupiahAI – USD/IDR Forecasting",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------

_STATE_DEFAULTS: dict = {
    "chat_history": [],
    "forecast_context": "",
    "df_processed": None,
    "forecast_result": None,
    "summary_stats": None,
    "welcome_shown": False,
    "news_list": [],
    "sentiment_data": None,
}
for _k, _v in _STATE_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("💱 RupiahAI")
    st.caption("USD/IDR Forecasting & Analysis")
    st.divider()

    # --- Sumber Data ---
    st.subheader("📥 Sumber Data")
    data_source = st.radio(
        "Pilih sumber data historis:",
        ["Yahoo Finance (otomatis)", "Upload CSV"],
        index=0,
    )

    uploaded_file = None
    period_days = 730

    if data_source == "Yahoo Finance (otomatis)":
        period_days = st.slider(
            "Rentang data historis (hari):",
            min_value=180,
            max_value=1825,
            value=730,
            step=90,
            help="Minimal 180 hari untuk model yang stabil.",
        )
    else:
        st.caption(
            "Format CSV: kolom `Date` (tanggal) dan `Close`/`Price`/`Rate` (kurs)."
        )
        uploaded_file = st.file_uploader(
            "Upload file CSV kurs USD/IDR",
            type=["csv"],
            accept_multiple_files=False,
        )

    st.divider()

    # --- Horizon Forecasting ---
    st.subheader("🔭 Horizon Prediksi")
    horizon_label_map = {
        "7 hari": 7,
        "14 hari": 14,
        "30 hari": 30,
        "60 hari": 60,
        "90 hari": 90,
    }
    horizon_label = st.select_slider(
        "Pilih horizon prediksi:",
        options=list(horizon_label_map.keys()),
        value="14 hari",
    )
    horizon = horizon_label_map[horizon_label]

    st.divider()

    # --- Sentimen Berita ---
    st.subheader("📰 Penyesuaian Sentimen Berita")
    enable_sentiment = st.toggle(
        "Aktifkan Penyesuaian Sentimen Berita",
        value=False,
        help=(
            "Jika diaktifkan, berita ekonomi terkini akan diambil dan dianalisis "
            "sentimen-nya oleh AI, lalu hasilnya digunakan untuk menyesuaikan "
            "prediksi numerik (Hybrid Forecast)."
        ),
    )
    sensitivity_weight = 0.5
    if enable_sentiment:
        sensitivity_weight = st.slider(
            "Bobot Sensitivitas Berita:",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help=(
                "0.0 = abaikan berita sepenuhnya, "
                "1.0 = berita memiliki pengaruh penuh terhadap prediksi."
            ),
        )

    st.divider()

    # --- Tombol Run ---
    run_button = st.button("🚀 Jalankan Analisis", type="primary", width="stretch")

    st.divider()
    st.caption(
        "⚠️ Hasil prediksi bersifat informatif dan bukan rekomendasi investasi."
    )

# ---------------------------------------------------------------------------
# Pipeline eksekusi (dipicu tombol Run)
# ---------------------------------------------------------------------------

if run_button:
    # 1. Ambil & proses data
    with st.spinner("Mengambil & memproses data historis..."):
        try:
            if data_source == "Yahoo Finance (otomatis)":
                raw_df = fetch_from_yfinance(period_days=period_days)
            else:
                if uploaded_file is None:
                    st.error("⚠️ Silakan upload file CSV terlebih dahulu.")
                    st.stop()
                raw_df = fetch_from_csv(uploaded_file)

            df_proc = preprocess(raw_df)
            st.session_state.df_processed = df_proc
            st.session_state.summary_stats = build_summary_stats(df_proc)
        except ValueError as e:
            st.error(f"❌ Gagal memuat data: {e}")
            st.stop()

    # 2. Jalankan forecasting baseline
    with st.spinner(f"Menjalankan model forecasting ({horizon} hari)..."):
        try:
            result = run_forecast(st.session_state.df_processed, horizon)
            if result.error_message:
                st.warning(f"⚠️ {result.error_message}")
        except ValueError as e:
            st.error(f"❌ Forecasting gagal: {e}")
            st.stop()

    # 3. Ambil berita & analisis sentimen (opsional)
    news_list: list[dict] = []
    sentiment_data: dict | None = None

    if enable_sentiment:
        with st.spinner("Mengambil berita ekonomi terkini..."):
            news_list = fetch_news()
            if not news_list:
                st.warning(
                    "⚠️ Gagal mengambil berita (koneksi mungkin bermasalah). "
                    "Forecasting tetap berjalan dalam mode numerik."
                )

        if news_list:
            with st.spinner("Menganalisis sentimen berita dengan AI..."):
                sentiment_data = analyze_news_sentiment(news_list)
                # Tempel label sentimen per berita ke list
                per_sent = sentiment_data.get("per_news_sentiment", [])
                for i, item in enumerate(news_list):
                    item["sentiment"] = per_sent[i] if i < len(per_sent) else "Netral"

            # 4. Terapkan hybrid adjustment
            stats = st.session_state.summary_stats
            # Gunakan rata-rata volatilitas 7 hari sebagai proxy volatilitas harian
            vol_daily = stats["volatility_7d"]
            result = apply_news_adjustment(
                result,
                sentiment_score=sentiment_data["sentiment_score"],
                volatility_daily=vol_daily,
                sensitivity_weight=sensitivity_weight,
            )

    # Simpan ke session state
    st.session_state.forecast_result = result
    st.session_state.news_list = news_list
    st.session_state.sentiment_data = sentiment_data
    st.session_state.forecast_context = format_forecast_for_agent(
        result, st.session_state.summary_stats, sentiment_data
    )

    # Reset riwayat chat
    st.session_state.chat_history = []
    st.session_state.welcome_shown = False

    model_label = result.model_name
    hybrid_label = " + Hybrid Sentimen Berita" if result.is_hybrid else ""
    st.success(f"✅ Analisis selesai! Model: **{model_label}{hybrid_label}**")

# ---------------------------------------------------------------------------
# Main Panel
# ---------------------------------------------------------------------------

st.title("💱 IDR/USD Exchange Rate Forecasting & Analysis")
st.caption("Didukung oleh SARIMA · Holt-Winters · Groq LLM · Google News RSS")

if st.session_state.df_processed is None:
    st.info(
        "👈 **Mulai di sini:** Pilih sumber data dan klik **Jalankan Analisis** di panel kiri."
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Utama", "SARIMA(1,1,1)")
    col2.metric("Fallback", "Holt-Winters")
    col3.metric("LLM (Groq)", get_groq_model())
    col4.metric("Sumber Berita", "Google News RSS")
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_chart, tab_stats, tab_news, tab_chat = st.tabs(
    ["📈 Grafik & Proyeksi", "📊 Statistik Ringkasan", "📰 Berita & Katalis", "🤖 Chat RupiahAI"]
)

# =================================
# TAB 1 – Grafik & Proyeksi
# =================================

with tab_chart:
    df = st.session_state.df_processed
    result: ForecastResult = st.session_state.forecast_result
    sentiment_data = st.session_state.sentiment_data

    # Metric cards sentimen (hanya jika hybrid)
    if result.is_hybrid and sentiment_data:
        score = sentiment_data["sentiment_score"]
        label = sentiment_data["sentiment_label"]
        score_color = (
            "🔴" if score > 0.15 else ("🟢" if score < -0.15 else "🟡")
        )
        c1, c2, c3 = st.columns([1, 1, 2])
        c1.metric(
            "Skor Sentimen Berita",
            f"{score:+.3f}",
            delta="Rupiah Tertekan" if score > 0.15 else ("Rupiah Menguat" if score < -0.15 else "Netral"),
            delta_color="inverse" if score > 0.15 else "normal",
        )
        c2.metric("Label Sentimen", f"{score_color} {label}")
        drivers = sentiment_data.get("key_drivers", [])
        with c3:
            st.caption("**Katalis Utama:**")
            for d in drivers:
                st.caption(f"• {d}")
        st.divider()

    # Grafik
    cutoff = df.index[-1] - pd.DateOffset(years=1)
    df_plot = df[df.index >= cutoff]

    fig = go.Figure()

    # Data historis
    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["Close"],
            name="Kurs Aktual",
            line=dict(color="#1f77b4", width=1.5),
        )
    )

    # MA7
    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["MA7"],
            name="MA 7 Hari",
            line=dict(color="#aec7e8", width=1, dash="dot"),
            visible="legendonly",
        )
    )

    # MA30
    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["MA30"],
            name="MA 30 Hari",
            line=dict(color="#2ca02c", width=1, dash="dash"),
            visible="legendonly",
        )
    )

    if result is not None:
        fdf = result.forecast_df

        # Confidence band (baseline)
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fdf["Date"], fdf["Date"].iloc[::-1]]),
                y=pd.concat([fdf["Upper"], fdf["Lower"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(255,127,14,0.12)",
                line=dict(color="rgba(255,255,255,0)"),
                name=f"CI {result.conf_level*100:.0f}% (Baseline)",
                showlegend=True,
            )
        )

        # Garis Baseline
        fig.add_trace(
            go.Scatter(
                x=fdf["Date"],
                y=fdf["Baseline_Forecast"],
                name=f"Prediksi Numerik / Baseline ({result.model_name})",
                line=dict(color="#ff7f0e", width=2),
            )
        )

        # Garis Hybrid (hanya jika hybrid aktif)
        if result.is_hybrid:
            fig.add_trace(
                go.Scatter(
                    x=fdf["Date"],
                    y=fdf["Adjusted_Forecast"],
                    name="Prediksi Gabungan / Hybrid (Numerik + Berita)",
                    line=dict(color="#9467bd", width=2, dash="dashdot"),
                )
            )

    fig.update_layout(
        title="Kurs USD/IDR – Historis & Proyeksi",
        xaxis_title="Tanggal",
        yaxis_title="IDR per 1 USD",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
        margin=dict(l=20, r=20, t=70, b=20),
    )

    st.plotly_chart(fig, width="stretch")

    # Tabel proyeksi
    if result is not None:
        st.subheader(f"Tabel Proyeksi {len(result.forecast_df)} Hari")
        display_df = result.forecast_df.copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%d %b %Y")
        rename_map = {
            "Baseline_Forecast": "Prediksi Baseline",
            "Lower": "Batas Bawah",
            "Upper": "Batas Atas",
        }
        if result.is_hybrid:
            rename_map["Adjusted_Forecast"] = "Prediksi Hybrid"
        display_df = display_df.rename(columns=rename_map)

        fmt_cols = ["Prediksi Baseline", "Batas Bawah", "Batas Atas"]
        if result.is_hybrid:
            fmt_cols.append("Prediksi Hybrid")
        for col in fmt_cols:
            if col in display_df.columns:
                display_df[col] = display_df[col].map("Rp {:,.2f}".format)

        # Drop kolom Forecast (sama dengan Baseline, sudah ada alias)
        drop_cols = [c for c in ["Forecast"] if c in display_df.columns]
        display_df = display_df.drop(columns=drop_cols)

        st.dataframe(display_df, width="stretch", hide_index=True)

# =================================
# TAB 2 – Statistik
# =================================

with tab_stats:
    stats = st.session_state.summary_stats
    if stats is None:
        st.info("Jalankan analisis terlebih dahulu.")
    else:
        st.subheader("Kondisi Pasar Terkini")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Kurs Terakhir",
            f"Rp {stats['latest_rate']:,.2f}",
            delta=f"{stats['pct_change_7d']:+.2f}% (7h)",
        )
        col2.metric("MA 7 Hari", f"Rp {stats['ma7']:,.2f}")
        col3.metric("MA 30 Hari", f"Rp {stats['ma30']:,.2f}")
        vol_color = {"rendah": "🟢", "sedang": "🟡", "tinggi": "🔴"}.get(
            stats["volatility_level"], "⚪"
        )
        col4.metric(
            "Volatilitas (7h)",
            f"{stats['volatility_7d']:.3f}%",
            delta=stats["volatility_level"],
        )

        st.divider()
        col5, col6, col7 = st.columns(3)
        col5.metric("Perubahan 30 Hari", f"{stats['pct_change_30d']:+.2f}%")
        col6.metric("Perubahan YTD", f"{stats['pct_change_ytd']:+.2f}%")
        col7.metric(
            "Rentang 1 Tahun",
            f"Rp {stats['min_1y']:,.2f} – Rp {stats['max_1y']:,.2f}",
        )

        st.divider()
        st.subheader("Sinyal Tren")
        st.info(f"**{stats['trend_signal'].upper()}** {vol_color}")

        st.subheader("Data Mentah (200 baris terakhir)")
        df_disp = st.session_state.df_processed.tail(200).copy()
        df_disp.index = df_disp.index.strftime("%d %b %Y")
        for col in ["Close", "MA7", "MA30"]:
            df_disp[col] = df_disp[col].map("Rp {:,.2f}".format)
        df_disp["Daily_Return"] = df_disp["Daily_Return"].map("{:+.3f}%".format)
        df_disp["Volatility_7d"] = df_disp["Volatility_7d"].map("{:.4f}%".format)
        df_disp["Volatility_30d"] = df_disp["Volatility_30d"].map("{:.4f}%".format)
        # Drop kolom Baseline/Adjusted yang tidak relevan di tabel historis
        for _col in ["Baseline_Forecast", "Adjusted_Forecast"]:
            if _col in df_disp.columns:
                df_disp = df_disp.drop(columns=[_col])
        st.dataframe(df_disp, width="stretch")

# =================================
# TAB 3 – Berita & Katalis
# =================================

with tab_news:
    st.subheader("📰 Berita Terkini & Katalis Pasar")

    news_list = st.session_state.news_list
    sentiment_data = st.session_state.sentiment_data

    if not news_list:
        if not enable_sentiment:
            st.info(
                "Aktifkan **Penyesuaian Sentimen Berita** di sidebar dan jalankan "
                "analisis untuk mengambil berita terkini."
            )
        else:
            st.warning(
                "Tidak ada berita yang berhasil diambil. "
                "Periksa koneksi internet dan coba lagi."
            )
    else:
        # Ringkasan sentimen keseluruhan
        if sentiment_data:
            score = sentiment_data["sentiment_score"]
            label = sentiment_data["sentiment_label"]
            drivers = sentiment_data.get("key_drivers", [])

            score_color = "🔴" if score > 0.15 else ("🟢" if score < -0.15 else "🟡")
            c1, c2 = st.columns(2)
            c1.metric(
                "Skor Sentimen Keseluruhan",
                f"{score:+.3f}",
                delta=label,
                delta_color="inverse" if score > 0.15 else "normal",
            )
            with c2:
                st.markdown(f"**Label:** {score_color} {label}")
                st.markdown("**3 Katalis Utama:**")
                for d in drivers:
                    st.markdown(f"- {d}")

            st.divider()

        # Daftar berita
        st.markdown(f"**{len(news_list)} berita terkini** (sumber: Google News RSS)")
        st.caption("Klik judul untuk membuka artikel.")

        # Badge warna per sentimen
        _BADGE_COLOR = {
            "negatif": "#dc2626",    # merah – IDR tertekan
            "positif": "#16a34a",    # hijau – IDR menguat
        }

        for item in news_list:
            sent_raw = item.get("sentiment", "").lower()
            if "negatif" in sent_raw:
                badge_bg = "#dc2626"
                badge_text = "⬆ USD"
            elif "positif" in sent_raw:
                badge_bg = "#16a34a"
                badge_text = "⬆ IDR"
            else:
                badge_bg = "#6b7280"
                badge_text = "Netral"

            badge_html = (
                f'<span style="background:{badge_bg};color:white;'
                f'padding:2px 8px;border-radius:4px;font-size:0.75rem;">'
                f'{badge_text}</span>'
            )

            with st.container(border=True):
                col_badge, col_content = st.columns([1, 10])
                with col_badge:
                    st.markdown(badge_html, unsafe_allow_html=True)
                with col_content:
                    link = item.get("link", "#")
                    title = item.get("title", "(tanpa judul)")
                    source = item.get("source", "")
                    pub_date = item.get("pub_date", "")
                    st.markdown(f"**[{title}]({link})**")
                    st.caption(f"📌 {source}  ·  🕐 {pub_date}")

# =================================
# TAB 4 – Chatbot RupiahAI
# =================================

with tab_chat:
    st.subheader("🤖 Chat dengan RupiahAI")

    if st.session_state.forecast_context == "":
        st.warning(
            "⚠️ Belum ada data forecasting. "
            "Silakan jalankan analisis terlebih dahulu agar RupiahAI dapat memberikan jawaban berbasis data."
        )
    else:
        # Pesan selamat datang (hanya sekali)
        if not st.session_state.welcome_shown:
            welcome = get_welcome_message()
            st.session_state.chat_history.append(
                {"role": "assistant", "content": welcome}
            )
            st.session_state.welcome_shown = True

        # Render riwayat percakapan
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Input pengguna
        user_input = st.chat_input(
            "Tanyakan sesuatu tentang kurs USD/IDR...",
            key="chat_input",
        )

        if user_input:
            st.session_state.chat_history.append(
                {"role": "user", "content": user_input}
            )
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                full_response = ""

                try:
                    for chunk in stream_chat_response(
                        user_message=user_input,
                        forecast_context=st.session_state.forecast_context,
                        chat_history=st.session_state.chat_history[:-1],
                    ):
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")

                    response_placeholder.markdown(full_response)

                except RuntimeError as e:
                    full_response = f"❌ **Error:** {e}"
                    response_placeholder.error(full_response)

                st.session_state.chat_history.append(
                    {"role": "assistant", "content": full_response}
                )

        if st.session_state.chat_history:
            if st.button("🗑️ Bersihkan Riwayat Chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.session_state.welcome_shown = False
                st.rerun()
