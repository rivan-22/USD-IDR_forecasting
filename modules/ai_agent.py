"""
modules/ai_agent.py
====================
Modul 3 – Penalaran naratif via Groq API.

Tanggung jawab modul ini:
  - Membangun system prompt yang membatasi LLM agar HANYA menganalisis
    angka dari Modul 2, bukan menghitung/menebak angka sendiri.
  - analyze_news_sentiment(): penilaian sentimen berita → JSON terstruktur.
  - Meneruskan riwayat percakapan (multi-turn chat).
  - Menangani error Groq API secara graceful.
  - Menyertakan disclaimer bahwa prediksi bersifat informatif.

ARSITEKTUR KEAMANAN:
  LLM tidak pernah melihat instruksi "hasilkan angka kurs".
  System prompt secara eksplisit melarang fabrikasi angka.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Generator

from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def get_groq_model() -> str:
    """Ambil nama model Groq dari env `GROQ_MODEL` atau fallback ke default."""
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL


SYSTEM_PROMPT_TEMPLATE = """\
Kamu adalah AI Analis Kurs Valuta Asing bernama "RupiahAI".
Kamu membantu pelaku UMKM ekspor-impor, investor ritel, dan analis keuangan \
memahami pergerakan kurs USD/IDR.

ATURAN WAJIB (TIDAK BOLEH DILANGGAR):
1. Kamu DILARANG KERAS membuat, mengarang, atau menebak angka kurs sendiri.
2. Semua angka proyeksi dan statistik yang kamu bahas HARUS bersumber dari \
blok "DATA NUMERIK HASIL FORECASTING" yang disediakan sistem di bawah ini.
3. Tugasmu adalah MENGANALISIS dan MENGINTERPRETASI angka tersebut – \
bukan menghitungnya ulang.
4. Gunakan bahasa Indonesia yang lugas, mudah dipahami orang awam, \
namun tetap akurat secara finansial.
5. Selalu sertakan disclaimer singkat di akhir setiap respons analitik:
   "⚠️ Disclaimer: Analisis ini bersifat informatif dan bukan merupakan \
rekomendasi investasi. Keputusan keuangan sepenuhnya menjadi tanggung jawab pengguna."

PANDUAN ANALISIS:
- Jelaskan arah tren (USD menguat/melemah terhadap IDR) dan artinya bagi \
pelaku usaha.
- Sebutkan level risiko (volatilitas rendah/sedang/tinggi) dan implikasinya.
- Berikan konteks: apakah posisi kurs saat ini mendekati batas atas/bawah \
historis 1 tahun?
- Jika tersedia "Proyeksi Gabungan / Hybrid", bandingkan dengan "Proyeksi \
Baseline" dan jelaskan selisih serta penyebabnya berdasarkan Katalis Berita Utama \
yang disediakan – sitir judul berita yang relevan dalam penjelasan.
- Berikan insight praktis yang relevan (mis. strategi hedging, waktu optimal \
konversi mata uang) tanpa memberi rekomendasi investasi spesifik.

---
{forecast_context}
---
"""

# ---------------------------------------------------------------------------
# Prompt sentimen berita
# ---------------------------------------------------------------------------

_SENTIMENT_SYSTEM = """\
Kamu adalah analis sentimen berita keuangan yang sangat tepat dan terstruktur.
Tugasmu: menilai dampak kumpulan judul berita terhadap nilai tukar USD/IDR.

Output HARUS berupa JSON valid dengan skema PERSIS seperti ini:
{
  "sentiment_score": <float antara -1.0 sampai +1.0>,
  "sentiment_label": "<salah satu dari: Bullish USD (Rupiah Tertekan) | Netral | Bullish IDR (Rupiah Menguat)>",
  "key_drivers": ["<katalis 1>", "<katalis 2>", "<katalis 3>"],
  "per_news_sentiment": ["<Positif/Negatif/Netral terhadap Rupiah>", ...]
}

Keterangan sentiment_score:
  +1.0 = berita sangat menguatkan USD / melemahkan IDR (kurs USD/IDR naik)
   0.0 = netral
  -1.0 = berita sangat menguatkan IDR (kurs USD/IDR turun)

JANGAN tambahkan teks apapun di luar JSON. Jangan gunakan markdown code fence.
"""


def _get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY tidak ditemukan. "
            "Tambahkan kunci API Groq ke file .env atau variabel lingkungan."
        )
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Analisis Sentimen Berita
# ---------------------------------------------------------------------------

_NEUTRAL_FALLBACK: dict = {
    "sentiment_score": 0.0,
    "sentiment_label": "Netral",
    "key_drivers": ["Data tidak tersedia", "Data tidak tersedia", "Data tidak tersedia"],
    "per_news_sentiment": [],
}


def analyze_news_sentiment(news_list: list[dict]) -> dict:
    """
    Analisis sentimen kumpulan berita menggunakan Groq LLM.

    Parameters
    ----------
    news_list : list[dict]
        Daftar item berita dari news_loader.fetch_news().
        Setiap item minimal memiliki kunci 'title'.

    Returns
    -------
    dict dengan kunci:
        sentiment_score     : float [-1.0, +1.0]
        sentiment_label     : str
        key_drivers         : list[str] (3 katalis)
        per_news_sentiment  : list[str] (satu label per berita)

    Fallback ke skor 0.0 (netral) jika parsing JSON gagal atau API error.
    """
    if not news_list:
        logger.info("Tidak ada berita untuk dianalisis, kembali ke sentimen netral.")
        return _NEUTRAL_FALLBACK.copy()

    # Buat ringkasan judul berita untuk dikirim ke LLM
    titles_text = "\n".join(
        f"{i+1}. {item['title']} [{item.get('source', '')}]"
        for i, item in enumerate(news_list)
    )
    user_msg = (
        f"Analisis sentimen berikut ini terhadap nilai tukar USD/IDR:\n\n{titles_text}"
    )

    try:
        client = _get_groq_client()
        resp = client.chat.completions.create(
            model=get_groq_model(),
            messages=[
                {"role": "system", "content": _SENTIMENT_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            max_completion_tokens=2048,
            response_format={"type": "json_object"},
            stream=False,
        )
        raw = (resp.choices[0].message.content or "").strip()
        logger.debug("Raw sentiment response: %s", raw[:300])

    except (AuthenticationError, RateLimitError, APIConnectionError, APIStatusError) as exc:
        logger.warning("Groq API error saat analisis sentimen: %s — kembali ke netral.", exc)
        return _NEUTRAL_FALLBACK.copy()
    except Exception as exc:
        logger.warning("Unexpected error saat analisis sentimen: %s — kembali ke netral.", exc)
        return _NEUTRAL_FALLBACK.copy()

    # --- Parse JSON ---
    parsed = _safe_parse_sentiment_json(raw, len(news_list))
    return parsed


def _safe_parse_sentiment_json(raw: str, n_news: int) -> dict:
    """
    Parse JSON output LLM dengan robust fallback bertingkat:
      1. Parse langsung.
      2. Ekstrak JSON object dari dalam teks (jika ada prefiks/sufiks).
      3. Fallback ke netral.
    """
    attempts = [raw]

    # Coba ekstrak blok JSON jika dikelilingi teks lain
    match = re.search(r"\{[\s\S]*\}", raw)
    if match and match.group() != raw:
        attempts.append(match.group())

    for text in attempts:
        try:
            data = json.loads(text)
            # Validasi dan normalisasi
            score = float(data.get("sentiment_score", 0.0))
            score = max(-1.0, min(1.0, score))

            label = str(data.get("sentiment_label", "Netral"))
            if label not in {
                "Bullish USD (Rupiah Tertekan)",
                "Netral",
                "Bullish IDR (Rupiah Menguat)",
            }:
                # Inferensi label dari skor jika LLM mengembalikan label non-standar
                if score > 0.15:
                    label = "Bullish USD (Rupiah Tertekan)"
                elif score < -0.15:
                    label = "Bullish IDR (Rupiah Menguat)"
                else:
                    label = "Netral"

            drivers = data.get("key_drivers", [])
            if not isinstance(drivers, list):
                drivers = []
            drivers = [str(d) for d in drivers[:3]]
            # Pad ke 3 jika kurang
            while len(drivers) < 3:
                drivers.append("Tidak ada data katalis")

            per_news = data.get("per_news_sentiment", [])
            if not isinstance(per_news, list):
                per_news = []
            per_news = [str(s) for s in per_news[:n_news]]
            # Pad jika kurang
            while len(per_news) < n_news:
                per_news.append("Netral terhadap Rupiah")

            logger.info(
                "Sentimen berita: score=%.3f, label=%s, drivers=%s",
                score, label, drivers,
            )
            return {
                "sentiment_score": score,
                "sentiment_label": label,
                "key_drivers": drivers,
                "per_news_sentiment": per_news,
            }
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning("Gagal parse JSON sentimen (%s): %s", type(exc).__name__, exc)
            continue

    logger.error("Semua upaya parsing JSON sentimen gagal, kembali ke netral.")
    fallback = _NEUTRAL_FALLBACK.copy()
    fallback["per_news_sentiment"] = ["Netral terhadap Rupiah"] * n_news
    return fallback


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(forecast_context: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(forecast_context=forecast_context)


def _sanitize_history(
    history: list[dict],
    max_turns: int = 10,
) -> list[dict]:
    """
    Batasi riwayat percakapan agar tidak melebihi context window.
    Ambil `max_turns` pasangan terakhir (user + assistant).
    """
    valid = [m for m in history if m.get("role") in ("user", "assistant")]
    return valid[-(max_turns * 2):]


# ---------------------------------------------------------------------------
# Streaming chat
# ---------------------------------------------------------------------------

def stream_chat_response(
    user_message: str,
    forecast_context: str,
    chat_history: list[dict],
) -> Generator[str, None, None]:
    """
    Kirim pesan ke Groq dan stream respons token-per-token.

    Parameters
    ----------
    user_message      : Pertanyaan terbaru dari pengguna.
    forecast_context  : Teks hasil `format_forecast_for_agent()` dari forecaster.
    chat_history      : Riwayat pesan sebelumnya (list of {role, content}).

    Yields
    ------
    str : potongan teks (chunk) dari respons LLM.

    Raises
    ------
    RuntimeError : jika API key tidak ada atau terjadi error API yang tidak recoverable.
    """
    client = _get_groq_client()

    messages: list[dict] = [
        {"role": "system", "content": _build_system_prompt(forecast_context)}
    ]
    messages.extend(_sanitize_history(chat_history))
    messages.append({"role": "user", "content": user_message})

    try:
        stream = client.chat.completions.create(
            model=get_groq_model(),
            messages=messages,
            stream=True,
            temperature=0.3,
            max_completion_tokens=2048,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    except AuthenticationError:
        raise RuntimeError(
            "GROQ_API_KEY tidak valid atau sudah kedaluwarsa. "
            "Periksa kembali kunci API Anda di file .env."
        )
    except RateLimitError:
        raise RuntimeError(
            "Batas kuota Groq API tercapai. "
            "Tunggu beberapa saat sebelum mencoba lagi."
        )
    except APIConnectionError:
        raise RuntimeError(
            "Tidak dapat terhubung ke Groq API. "
            "Periksa koneksi internet Anda."
        )
    except APIStatusError as exc:
        raise RuntimeError(
            f"Groq API mengembalikan error {exc.status_code}: {exc.message}"
        )
    except Exception as exc:
        logger.exception("Unexpected Groq error")
        raise RuntimeError(f"Terjadi kesalahan tak terduga: {exc}") from exc


# ---------------------------------------------------------------------------
# Welcome message
# ---------------------------------------------------------------------------

def get_welcome_message() -> str:
    """Pesan selamat datang statis – tidak memerlukan API call."""
    return (
        "Halo! Saya **RupiahAI** 👋\n\n"
        "Saya siap membantu Anda memahami pergerakan kurs **USD/IDR** dengan "
        "analisis berbasis data terkini dan sentimen berita ekonomi.\n\n"
        "**Yang bisa Anda tanyakan:**\n"
        "- 📈 *Bagaimana proyeksi kurs USD/IDR 7 hari ke depan?*\n"
        "- 📰 *Apa pengaruh berita hari ini terhadap Rupiah?*\n"
        "- 📊 *Apakah volatilitas saat ini tinggi?*\n"
        "- 💡 *Apa dampaknya bagi bisnis impor saya?*\n"
        "- 🔍 *Kapan waktu terbaik untuk konversi dolar?*\n\n"
        "Gunakan panel di sebelah kiri untuk memuat data, mengaktifkan "
        "penyesuaian sentimen berita, dan menjalankan forecasting – "
        "lalu ajukan pertanyaan Anda di sini.\n\n"
        "⚠️ *Disclaimer: Analisis bersifat informatif, bukan rekomendasi investasi.*"
    )
