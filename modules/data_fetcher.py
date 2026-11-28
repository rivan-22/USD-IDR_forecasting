"""
modules/data_fetcher.py
=======================
Modul 1a – Pengambilan data historis kurs USD/IDR.

Sumber utama : yfinance  (ticker: USDIDR=X)
Fallback     : file CSV lokal yang diunggah pengguna

Semua fungsi mengembalikan pd.DataFrame dengan kolom minimal:
    Date (index, DatetimeIndex), Close (float)
"""

from __future__ import annotations

import io
import logging
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

TICKER = "USDIDR=X"
DEFAULT_PERIOD_DAYS = 365 * 2  # 2 tahun data historis


def fetch_from_yfinance(
    start: date | None = None,
    end: date | None = None,
    period_days: int = DEFAULT_PERIOD_DAYS,
) -> pd.DataFrame:
    """
    Ambil data harga penutupan USD/IDR dari Yahoo Finance.

    Parameters
    ----------
    start : date, optional
        Tanggal mulai. Jika None, dihitung dari `end - period_days`.
    end   : date, optional
        Tanggal akhir. Default hari ini.
    period_days : int
        Jendela mundur jika `start` tidak diberikan.

    Returns
    -------
    pd.DataFrame
        Kolom: ['Close'], index: DatetimeIndex bernama 'Date'

    Raises
    ------
    ValueError
        Jika data kosong atau tidak dapat diunduh.
    """
    if end is None:
        end = date.today()
    if start is None:
        start = end - timedelta(days=period_days)

    try:
        raw = yf.download(
            TICKER,
            start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        raise ValueError(
            f"Gagal mengunduh data dari Yahoo Finance: {exc}"
        ) from exc

    if raw.empty:
        raise ValueError(
            "Data kurs USD/IDR tidak tersedia untuk rentang tanggal yang dipilih. "
            "Coba perluas rentang tanggal atau gunakan file CSV."
        )

    # Flatten MultiIndex kolom jika ada (yfinance v0.2+)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Close"]].copy()
    df.index.name = "Date"
    df = df.sort_index()
    logger.info("yfinance: %d baris berhasil diunduh (%s → %s)", len(df), start, end)
    return df


def fetch_from_csv(file_like: io.BytesIO | str) -> pd.DataFrame:
    """
    Muat data kurs dari file CSV yang diunggah pengguna.

    Format yang diharapkan: minimal dua kolom – satu kolom tanggal
    dan satu kolom harga (Close / Price / Rate).

    Parameters
    ----------
    file_like : BytesIO atau path string

    Returns
    -------
    pd.DataFrame
        Kolom: ['Close'], index: DatetimeIndex bernama 'Date'

    Raises
    ------
    ValueError
        Jika CSV tidak bisa diparsing atau kolom wajib tidak ditemukan.
    """
    try:
        df = pd.read_csv(file_like)
    except Exception as exc:
        raise ValueError(f"Gagal membaca file CSV: {exc}") from exc

    # Normalisasi nama kolom
    df.columns = df.columns.str.strip().str.lower()

    # Deteksi kolom tanggal
    date_candidates = [c for c in df.columns if any(k in c for k in ("date", "tanggal", "time", "waktu"))]
    if not date_candidates:
        raise ValueError(
            "Kolom tanggal tidak ditemukan di CSV. "
            "Pastikan terdapat kolom bernama 'Date' atau 'Tanggal'."
        )
    date_col = date_candidates[0]

    # Deteksi kolom harga
    price_candidates = [c for c in df.columns if any(k in c for k in ("close", "price", "rate", "harga", "kurs", "nilai"))]
    if not price_candidates:
        raise ValueError(
            "Kolom harga tidak ditemukan di CSV. "
            "Pastikan terdapat kolom bernama 'Close', 'Price', atau 'Rate'."
        )
    price_col = price_candidates[0]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.set_index(date_col)
    df.index.name = "Date"

    df["Close"] = pd.to_numeric(df[price_col], errors="coerce")
    df = df[["Close"]].dropna().sort_index()

    if df.empty:
        raise ValueError("CSV tidak mengandung data valid setelah pembersihan.")

    logger.info("CSV: %d baris berhasil dimuat", len(df))
    return df
