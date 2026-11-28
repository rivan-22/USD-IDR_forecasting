"""
modules/forecaster.py
=====================
Modul 2 – Kalkulasi numerik proyeksi kurs USD/IDR.

Strategi model (urutan prioritas):
  1. SARIMA via statsmodels – model statistik klasik yang robust untuk
     deret waktu univariat dengan musiman.
  2. ExponentialSmoothing (Holt-Winters) – fallback cepat jika SARIMA
     gagal atau data terlalu pendek.

Output: ForecastResult dataclass berisi:
    forecast_df  : DataFrame (Date, Forecast, Lower, Upper,
                              Baseline_Forecast, Adjusted_Forecast)
    model_name   : str
    conf_level   : float (0.95)

Hybrid Forecast:
    apply_news_adjustment(result, sentiment_score, volatility_daily,
                          sensitivity_weight)
    → menambahkan kolom Adjusted_Forecast ke forecast_df dengan rumus:
      delta_i = sentiment_score * vol_daily * sensitivity_weight
                * decay^(i-1)
      capped at ±2% kumulatif dari baseline.

CATATAN: Modul ini TIDAK mengandung logika bahasa / interpretasi naratif.
Semua angka yang dihasilkan di sini dikirim ke ai_agent.py untuk dianalisis.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

logger = logging.getLogger(__name__)

CONF_LEVEL = 0.95

# Batas maksimum deviasi kumulatif adjusted vs baseline (persen)
MAX_CUMULATIVE_DEVIATION_PCT = 2.0
# Faktor peluruhan efek berita per hari (semakin kecil, semakin cepat memudar)
DEFAULT_DECAY = 0.90


@dataclass
class ForecastResult:
    forecast_df: pd.DataFrame          # kolom: Date, Forecast, Lower, Upper
    model_name: str = "SARIMA"
    conf_level: float = CONF_LEVEL
    error_message: str = ""            # diisi jika fallback dipakai
    is_hybrid: bool = False            # True jika sudah diterapkan penyesuaian berita


def _run_sarima(series: pd.Series, horizon: int) -> ForecastResult:
    """
    Fit SARIMA(1,1,1) tanpa komponen musiman (m=1) sebagai baseline cepat.
    Untuk data harian kurs, musiman mingguan sering tidak signifikan,
    sehingga order sederhana sudah cukup andal.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            series,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 0, 0),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=200)

    forecast_obj = fit.get_forecast(steps=horizon)
    pred_mean = forecast_obj.predicted_mean
    ci = forecast_obj.conf_int(alpha=1 - CONF_LEVEL)

    last_date = series.index[-1]
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1), periods=horizon, freq="D"
    )

    df = pd.DataFrame(
        {
            "Date": future_dates,
            "Forecast": pred_mean.values,
            "Lower": ci.iloc[:, 0].values,
            "Upper": ci.iloc[:, 1].values,
        }
    )
    # Simpan baseline sebelum penyesuaian apapun
    df["Baseline_Forecast"] = df["Forecast"].copy()
    df["Adjusted_Forecast"] = df["Forecast"].copy()
    return ForecastResult(forecast_df=df, model_name="SARIMA(1,1,1)")


def _run_holt_winters(series: pd.Series, horizon: int) -> ForecastResult:
    """
    Holt-Winters Exponential Smoothing – fallback jika SARIMA gagal.
    Interval kepercayaan dihitung secara bootstrap sederhana dari residual.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)

    forecast_values = fit.forecast(horizon)

    # Estimasi interval dari std residual
    residuals = series - fit.fittedvalues
    sigma = float(residuals.std())
    z = 1.96  # ~95%

    last_date = series.index[-1]
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1), periods=horizon, freq="D"
    )

    df = pd.DataFrame(
        {
            "Date": future_dates,
            "Forecast": forecast_values.values,
            "Lower": forecast_values.values - z * sigma,
            "Upper": forecast_values.values + z * sigma,
        }
    )
    df["Baseline_Forecast"] = df["Forecast"].copy()
    df["Adjusted_Forecast"] = df["Forecast"].copy()
    return ForecastResult(forecast_df=df, model_name="Holt-Winters (fallback)")


def run_forecast(df: pd.DataFrame, horizon: int) -> ForecastResult:
    """
    Jalankan forecasting pada DataFrame yang sudah dipreprocess.

    Parameters
    ----------
    df : pd.DataFrame
        Harus memiliki kolom 'Close' dengan DatetimeIndex frekuensi harian.
    horizon : int
        Jumlah hari ke depan yang ingin diprediksi (1–90).

    Returns
    -------
    ForecastResult
    """
    if horizon < 1 or horizon > 90:
        raise ValueError("Horizon harus antara 1 dan 90 hari.")

    series = df["Close"].asfreq("D").ffill().dropna()

    # Butuh minimal 60 titik data untuk SARIMA yang stabil
    if len(series) < 60:
        raise ValueError(
            f"Data terlalu pendek ({len(series)} baris). "
            "Butuh minimal 60 hari data historis untuk forecasting."
        )

    # --- Coba SARIMA dulu ---
    try:
        result = _run_sarima(series, horizon)
        logger.info("Forecasting berhasil dengan SARIMA, horizon=%d", horizon)
        return result
    except Exception as sarima_err:
        logger.warning("SARIMA gagal: %s — beralih ke Holt-Winters", sarima_err)

    # --- Fallback ke Holt-Winters ---
    try:
        result = _run_holt_winters(series, horizon)
        result.error_message = (
            f"Model utama SARIMA gagal ({sarima_err}). "
            "Menggunakan Holt-Winters sebagai fallback."
        )
        logger.info("Forecasting berhasil dengan Holt-Winters (fallback)")
        return result
    except Exception as hw_err:
        raise ValueError(
            f"Semua model forecasting gagal. SARIMA: {sarima_err}. "
            f"Holt-Winters: {hw_err}."
        ) from hw_err


def apply_news_adjustment(
    result: ForecastResult,
    sentiment_score: float,
    volatility_daily: float,
    sensitivity_weight: float = 0.5,
    decay: float = DEFAULT_DECAY,
    max_dev_pct: float = MAX_CUMULATIVE_DEVIATION_PCT,
) -> ForecastResult:
    """
    Hitung News-Adjusted Forecast dan tambahkan kolom ke forecast_df.

    Rumus penyesuaian per hari ke-i (1-indexed):
        daily_delta_i = sentiment_score * volatility_daily * sensitivity_weight
                        * decay^(i-1)
        adjusted_i    = baseline_i + baseline_i * cumulative_delta_i / 100

    Di mana cumulative_delta_i = Σ daily_delta_j untuk j=1..i,
    dibatasi (clipped) ke interval [-max_dev_pct, +max_dev_pct].

    Parameter
    ----------
    result            : ForecastResult dari run_forecast()
    sentiment_score   : float dalam [-1.0, +1.0] dari analyze_news_sentiment()
    volatility_daily  : rata-rata persentase volatilitas harian (dari stats)
    sensitivity_weight: bobot pengguna [0.0, 1.0], default 0.5
    decay             : faktor peluruhan per hari, default 0.90
    max_dev_pct       : batas deviasi kumulatif ±%, default 2.0

    Returns
    -------
    ForecastResult yang sama dengan kolom Adjusted_Forecast diperbarui
    dan is_hybrid=True.
    """
    df = result.forecast_df.copy()
    n = len(df)

    baseline = df["Baseline_Forecast"].values.copy()

    # Hitung delta harian dengan peluruhan eksponen
    daily_deltas = np.array(
        [sentiment_score * volatility_daily * sensitivity_weight * (decay ** i)
         for i in range(n)]
    )

    # Akumulasi delta (kumulatif)
    cumulative_deltas = np.cumsum(daily_deltas)

    # Clamp ke ±max_dev_pct
    cumulative_deltas = np.clip(cumulative_deltas, -max_dev_pct, max_dev_pct)

    # Terapkan penyesuaian persen ke baseline
    df["Adjusted_Forecast"] = baseline * (1 + cumulative_deltas / 100.0)

    result.forecast_df = df
    result.is_hybrid = True
    logger.info(
        "Hybrid adjustment applied: sentiment=%.3f, vol=%.4f%%, weight=%.2f, "
        "cum_delta range=[%.4f%%, %.4f%%]",
        sentiment_score, volatility_daily, sensitivity_weight,
        float(cumulative_deltas.min()), float(cumulative_deltas.max()),
    )
    return result


def format_forecast_for_agent(
    result: ForecastResult,
    stats: dict,
    sentiment_data: dict | None = None,
) -> str:
    """
    Serialisasi hasil numerik forecasting (baseline + hybrid jika ada)
    menjadi teks terstruktur yang siap dikirim ke AI Agent (LLM).

    LLM hanya menerima teks ini — tidak melakukan kalkulasi sendiri.

    Parameters
    ----------
    result         : ForecastResult
    stats          : dict dari build_summary_stats()
    sentiment_data : dict dari analyze_news_sentiment() atau None
    """
    df = result.forecast_df
    horizon = len(df)

    first_day = df.iloc[0]
    last_day  = df.iloc[-1]
    mid_idx   = horizon // 2
    mid_day   = df.iloc[mid_idx]

    lines = [
        "=== DATA NUMERIK HASIL FORECASTING (JANGAN DIMODIFIKASI LLM) ===",
        f"Model         : {result.model_name}",
        f"Confidence    : {result.conf_level * 100:.0f}%",
        f"Horizon       : {horizon} hari ke depan",
        "",
        "--- Statistik Historis Terkini ---",
        f"Kurs terakhir : Rp {stats['latest_rate']:,.2f} (per {stats['latest_date']})",
        f"MA 7 hari     : Rp {stats['ma7']:,.2f}",
        f"MA 30 hari    : Rp {stats['ma30']:,.2f}",
        f"Volatilitas 7 hari  : {stats['volatility_7d']:.3f}% (level: {stats['volatility_level']})",
        f"Volatilitas 30 hari : {stats['volatility_30d']:.3f}%",
        f"Perubahan 7 hari    : {stats['pct_change_7d']:+.2f}%",
        f"Perubahan 30 hari   : {stats['pct_change_30d']:+.2f}%",
        f"Perubahan YTD       : {stats['pct_change_ytd']:+.2f}%",
        f"Rentang 1 tahun     : Rp {stats['min_1y']:,.2f} – Rp {stats['max_1y']:,.2f}",
        f"Sinyal tren         : {stats['trend_signal']}",
        "",
        "--- Proyeksi Baseline (Numerik Murni) ---",
        f"Hari 1   ({first_day['Date'].strftime('%d %b %Y')}): "
        f"Rp {first_day['Baseline_Forecast']:,.2f}  "
        f"[Rp {first_day['Lower']:,.2f} – Rp {first_day['Upper']:,.2f}]",
        f"Tengah   ({mid_day['Date'].strftime('%d %b %Y')}): "
        f"Rp {mid_day['Baseline_Forecast']:,.2f}  "
        f"[Rp {mid_day['Lower']:,.2f} – Rp {mid_day['Upper']:,.2f}]",
        f"Hari {horizon}  ({last_day['Date'].strftime('%d %b %Y')}): "
        f"Rp {last_day['Baseline_Forecast']:,.2f}  "
        f"[Rp {last_day['Lower']:,.2f} – Rp {last_day['Upper']:,.2f}]",
    ]

    # Tambahkan bagian Hybrid Forecast jika tersedia
    if result.is_hybrid and sentiment_data:
        score  = sentiment_data.get("sentiment_score", 0.0)
        label  = sentiment_data.get("sentiment_label", "Netral")
        drivers = sentiment_data.get("key_drivers", [])

        lines += [
            "",
            "--- Proyeksi Gabungan / Hybrid (Numerik + Berita) ---",
            f"Skor Sentimen Berita : {score:+.3f}  ({label})",
            f"Hari 1   ({first_day['Date'].strftime('%d %b %Y')}): "
            f"Rp {first_day['Adjusted_Forecast']:,.2f}",
            f"Tengah   ({mid_day['Date'].strftime('%d %b %Y')}): "
            f"Rp {mid_day['Adjusted_Forecast']:,.2f}",
            f"Hari {horizon}  ({last_day['Date'].strftime('%d %b %Y')}): "
            f"Rp {last_day['Adjusted_Forecast']:,.2f}",
            "",
            "Katalis Berita Utama:",
        ]
        for i, d in enumerate(drivers[:3], 1):
            lines.append(f"  {i}. {d}")

    if result.error_message:
        lines += ["", f"[PERINGATAN MODEL]: {result.error_message}"]

    return "\n".join(lines)
