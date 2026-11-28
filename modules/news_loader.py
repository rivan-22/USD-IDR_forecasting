"""
modules/news_loader.py
======================
Modul pengambilan berita ekonomi terkini terkait kurs IDR/USD.

Sumber  : Google News RSS feed (gratis, tanpa API key).
Parsing : xml.etree.ElementTree (stdlib) sebagai parser utama;
          feedparser sebagai parser sekunder jika tersedia.

Struktur tiap item berita yang dikembalikan:
    {
        "title"    : str,
        "source"   : str,
        "pub_date" : str,   # tanggal dalam format asli RSS
        "link"     : str,
        "sentiment": str,   # diisi oleh ai_agent.analyze_news_sentiment(), default ""
    }

Fallback: jika koneksi gagal, kembalikan list kosong sehingga aplikasi
tetap berjalan dalam mode numerik saja.
"""

from __future__ import annotations

import logging
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import TypedDict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"

# Query cakupan luas: berita makro, bank sentral, kurs, komoditas IDR-relevan
NEWS_QUERY = (
    "kurs rupiah dolar OR Bank Indonesia suku bunga OR The Fed interest rate "
    "OR inflasi Indonesia OR nilai tukar IDR USD"
)

MAX_ITEMS = 10
REQUEST_TIMEOUT = 10  # detik


# ---------------------------------------------------------------------------
# Tipe data
# ---------------------------------------------------------------------------

class NewsItem(TypedDict):
    title: str
    source: str
    pub_date: str
    link: str
    sentiment: str   # diisi setelah analisis LLM; kosong saat pertama kali fetch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_rss_url(query: str, lang: str = "id", country: str = "ID") -> str:
    params = urllib.parse.urlencode(
        {"q": query, "hl": lang, "gl": country, "ceid": f"{country}:{lang}"}
    )
    return f"{GOOGLE_NEWS_RSS}?{params}"


def _parse_rss_xml(xml_bytes: bytes) -> list[NewsItem]:
    """Parse raw RSS XML dan ekstrak item berita."""
    root = ET.fromstring(xml_bytes)
    channel = root.find("channel")
    if channel is None:
        return []

    items: list[NewsItem] = []
    for item in channel.findall("item")[:MAX_ITEMS]:
        title_el   = item.find("title")
        link_el    = item.find("link")
        pubdate_el = item.find("pubDate")
        source_el  = item.find("source")

        title    = title_el.text.strip()   if title_el   is not None and title_el.text   else "(tanpa judul)"
        link     = link_el.text.strip()    if link_el    is not None and link_el.text    else ""
        pub_date = pubdate_el.text.strip() if pubdate_el is not None and pubdate_el.text else ""
        source   = source_el.text.strip()  if source_el  is not None and source_el.text  else "Google News"

        # Normalisasi tanggal ke format lebih ringkas
        pub_date = _normalize_date(pub_date)

        items.append(
            NewsItem(title=title, source=source, pub_date=pub_date, link=link, sentiment="")
        )

    return items


def _normalize_date(raw: str) -> str:
    """
    Coba parsing tanggal RFC 2822 (format standar RSS) ke string Indonesia.
    Contoh input: "Thu, 27 Nov 2025 14:30:00 GMT"
    """
    if not raw:
        return ""
    formats = [
        "%a, %d %b %Y %H:%M:%S %Z",
        "%a, %d %b %Y %H:%M:%S %z",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.strftime("%d %b %Y, %H:%M")
        except ValueError:
            continue
    # Fallback: kembalikan apa adanya (potong 25 karakter pertama)
    return raw[:25]


def _fetch_via_feedparser(url: str) -> list[NewsItem]:
    """
    Parser sekunder menggunakan feedparser (opsional).
    Hanya dipanggil jika feedparser tersedia dan ET gagal.
    """
    import feedparser  # type: ignore
    feed = feedparser.parse(url)
    items: list[NewsItem] = []
    for entry in feed.entries[:MAX_ITEMS]:
        pub_date = ""
        if hasattr(entry, "published"):
            pub_date = _normalize_date(entry.published)
        source = ""
        if hasattr(entry, "source") and isinstance(entry.source, dict):
            source = entry.source.get("title", "Google News")
        elif hasattr(entry, "tags") and entry.tags:
            source = entry.tags[0].get("term", "Google News")
        else:
            source = "Google News"

        items.append(
            NewsItem(
                title=entry.get("title", "(tanpa judul)").strip(),
                source=source,
                pub_date=pub_date,
                link=entry.get("link", ""),
                sentiment="",
            )
        )
    return items


# ---------------------------------------------------------------------------
# Fungsi publik
# ---------------------------------------------------------------------------

def fetch_news(query: str = NEWS_QUERY) -> list[NewsItem]:
    """
    Ambil berita ekonomi terkini dari Google News RSS.

    Mengembalikan list kosong (bukan raise) jika terjadi kegagalan jaringan
    agar aplikasi tetap berjalan dalam mode numerik saja.

    Parameters
    ----------
    query : str
        Query pencarian berita.

    Returns
    -------
    list[NewsItem]
        Maksimal MAX_ITEMS item berita, atau list kosong jika gagal.
    """
    url = _build_rss_url(query)
    logger.info("Mengambil berita dari: %s", url)

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; RupiahAI/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            xml_bytes = resp.read()

        items = _parse_rss_xml(xml_bytes)
        if items:
            logger.info("Berhasil mengambil %d berita.", len(items))
            return items

        # Jika ET menghasilkan list kosong, coba feedparser
        logger.warning("ET parser menghasilkan 0 item, mencoba feedparser...")
        raise ValueError("ET empty")

    except Exception as exc:
        logger.warning("ET/urllib gagal (%s), mencoba feedparser fallback...", exc)
        try:
            items = _fetch_via_feedparser(url)
            logger.info("feedparser berhasil mengambil %d berita.", len(items))
            return items
        except Exception as fp_exc:
            logger.error(
                "Semua metode pengambilan berita gagal. "
                "Aplikasi berjalan tanpa data berita. Error: %s", fp_exc
            )
            return []
