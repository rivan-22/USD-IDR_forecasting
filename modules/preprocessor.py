"""
modules/preprocessor.py
========================
Modul 1b – Pembersihan data & kalkulasi metrik pendukung.

Fungsi utama:
    preprocess(df)  →  DataFrame yang sudah bersih + kolom turunan
    build_summary_stats(df)  →  dict statistik ringkasan

Kolom output dari `preprocess`:
    Close          : harga penutupan asli (forward-filled)
    MA7            : moving average 7 hari
    MA30           : moving average 30 hari
    Daily_Return   : persentase perubahan harian
    Volatility_7d  : rolling std 7 hari (persen)
    Volatility_30d : rolling std 30 hari (persen)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan dan perkaya DataFrame kurs USD/IDR.

    - Resample ke frekuensi harian, forward-fill hari libur bursa
    - Hitung MA7, MA30
    - Hitung daily return & rolling volatilitas

    Parameters
    ----------
    df : pd.DataFrame
        Harus memiliki kolom 'Close' dengan DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        DataFrame terproses dengan kolom tambahan.
    """
    df = df.copy()
    df.index = pd.to_datetime(df.index)

    # Pastikan frekuensi harian, isi hari libur dengan nilai terakhir
    df = df.asfreq("D").ffill()

    # Pindahkan ke business-day jika diinginkan – tetapi ffill sudah cukup
    # untuk model statistik.

    df["MA7"] = df["Close"].rolling(window=7, min_periods=1).mean()
    df["MA30"] = df["Close"].rolling(window=30, min_periods=1).mean()

    df["Daily_Return"] = df["Close"].pct_change() * 100  # dalam persen
    df["Volatility_7d"] = df["Daily_Return"].rolling(window=7, min_periods=1).std()
    df["Volatility_30d"] = df["Daily_Return"].rolling(window=30, min_periods=1).std()

    df = df.dropna(subset=["Close"])
    return df


def build_summary_stats(df: pd.DataFrame) -> dict:
    """
    Hitung statistik ringkasan untuk konteks AI Agent.

    Returns
    -------
    dict dengan kunci:
        latest_rate, latest_date,
        ma7, ma30,
        volatility_7d, volatility_30d,
        pct_change_7d, pct_change_30d, pct_change_ytd,
        min_1y, max_1y,
        trend_signal        : 'bullish' | 'bearish' | 'sideways'
        volatility_level    : 'rendah' | 'sedang' | 'tinggi'
    """
    close = df["Close"]
    latest_rate = float(close.iloc[-1])
    latest_date = df.index[-1].strftime("%d %B %Y")

    ma7 = float(df["MA7"].iloc[-1])
    ma30 = float(df["MA30"].iloc[-1])

    vol7 = float(df["Volatility_7d"].iloc[-1])
    vol30 = float(df["Volatility_30d"].iloc[-1])

    # Persentase perubahan dalam berbagai horizon
    def _pct(n_days: int) -> float:
        if len(close) < n_days + 1:
            return 0.0
        return float((close.iloc[-1] / close.iloc[-n_days - 1] - 1) * 100)

    pct_7d = _pct(7)
    pct_30d = _pct(30)

    # YTD: dari awal tahun berjalan
    year_start = close[close.index.year == close.index[-1].year]
    pct_ytd = float((close.iloc[-1] / year_start.iloc[0] - 1) * 100) if len(year_start) > 1 else 0.0

    # 1-year window
    cutoff_1y = df.index[-1] - pd.DateOffset(years=1)
    df_1y = df[df.index >= cutoff_1y]
    min_1y = float(df_1y["Close"].min())
    max_1y = float(df_1y["Close"].max())

    # Sinyal tren sederhana berdasarkan posisi harga vs MA
    if latest_rate > ma7 > ma30:
        trend_signal = "bullish (USD menguat / IDR melemah)"
    elif latest_rate < ma7 < ma30:
        trend_signal = "bearish (USD melemah / IDR menguat)"
    else:
        trend_signal = "sideways / mixed"

    # Level volatilitas (threshold empiris untuk pasangan USD/IDR)
    if vol7 < 0.3:
        vol_level = "rendah"
    elif vol7 < 0.7:
        vol_level = "sedang"
    else:
        vol_level = "tinggi"

    return {
        "latest_rate": latest_rate,
        "latest_date": latest_date,
        "ma7": ma7,
        "ma30": ma30,
        "volatility_7d": vol7,
        "volatility_30d": vol30,
        "pct_change_7d": pct_7d,
        "pct_change_30d": pct_30d,
        "pct_change_ytd": pct_ytd,
        "min_1y": min_1y,
        "max_1y": max_1y,
        "trend_signal": trend_signal,
        "volatility_level": vol_level,
    }
