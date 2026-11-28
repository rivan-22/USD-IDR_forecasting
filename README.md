# 💱 RupiahAI – USD/IDR Exchange Rate Forecasting & Analysis AI Agent

An AI-powered prototype for forecasting and analyzing **USD/IDR** exchange rate movements, built for export-import SMEs, retail investors, and financial analysts.

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         app.py (Streamlit UI)                        │
├───────────────┬───────────────────┬──────────────────┬───────────────┤
│   Module 1a   │     Module 1b     │     Module 1c    │    Module 2   │
│ data_fetcher  │   preprocessor    │   news_loader    │  forecaster   │
│ (yfinance /   │ (MA7, MA30,       │ (Google News RSS │ (SARIMA →     │
│  CSV)         │  volatility)      │  + feedparser)   │  Holt-Winters │
│               │                   │                  │  + Hybrid)    │
└───────┬───────┴─────────┬─────────┴────────┬─────────┴───────┬───────┘
        └─────────────────┴──────────────────┼─────────────────┘
                                             │ numeric forecast + news sentiment
                                     ┌───────▼───────────┐
                                     │     Module 3      │
                                     │     ai_agent      │
                                     │ (Groq LLM:        │
                                     │  JSON sentiment & │
                                     │  narrative chat)  │
                                     └───────────────────┘
```

**Core Design Principle:** The LLM (Groq) only interprets computed numerical results and news headlines—it is never asked to calculate or fabricate exchange rate figures on its own.

---

## Project Structure

```
USD-IDR_forecasting/
├── app.py                    # Streamlit entry point (4-tab UI + chatbot)
├── modules/
│   ├── __init__.py
│   ├── data_fetcher.py       # Historical FX data via yfinance or CSV upload
│   ├── preprocessor.py       # Cleaning, MA7/MA30, daily returns, volatility
│   ├── news_loader.py        # Economic & macro news via Google News RSS
│   ├── forecaster.py         # SARIMA + Holt-Winters + Hybrid News Adjustment
│   └── ai_agent.py           # Groq LLM (news sentiment & narrative reasoning)
├── .env.example              # Environment variable template
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Prerequisites

- **Python 3.10+** (Python 3.11+ compiled with OpenSSL 1.1.1+ is recommended on macOS to avoid `NotOpenSSLWarning`).
- **Groq API Key** from [Groq Console](https://console.groq.com) for News Sentiment Analysis and the RupiahAI Chatbot.

---

## Installation & Quick Start

### 1. Navigate to the project directory

```bash
cd USD-IDR_forecasting
```

### 2. Create and activate a virtual environment (Python 3.10+)

Verify that `python3 --version` reports **3.10 or higher** before creating `.venv`:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows (PowerShell/CMD)
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> `requirements.txt` includes `feedparser` (secondary RSS parser fallback) and `watchdog` (improved Streamlit file-watching performance).

### 4. Configure environment variables (`.env`)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` and set your Groq API key:

```env
GROQ_API_KEY=gsk_your_api_key_here
# Optional: override the Groq model without editing code (default: openai/gpt-oss-120b)
GROQ_MODEL=openai/gpt-oss-120b
```

### 5. Run the application

With `.venv` activated:

```bash
streamlit run app.py
```

Or run directly without activating the shell environment:

```bash
.venv/bin/streamlit run app.py
```

The app will be available at `http://localhost:8501`.

---

## Usage

1. **Sidebar Controls:**
   - **Data Source:** Choose *Yahoo Finance (automatic)* with a historical window (`180–1825` days), or *Upload CSV*.
   - **Forecast Horizon:** Select `7`, `14`, `30`, `60`, or `90` days.
   - **News Sentiment Adjustment (optional):** Enable the toggle to fetch live macro/FX headlines from Google News RSS, score sentiment via Groq LLM, and tune the **News Sensitivity Weight** (`0.0–1.0`).
   - Click **Run Analysis**.

2. **Tab 1 — Chart & Forecast:**
   - Interactive chart displaying the past 1 year of historical rates, 7-day & 30-day moving averages, 95% confidence interval, **Baseline Forecast (Numeric)**, and **Hybrid Forecast (Numeric + News)** when sentiment mode is enabled.
   - Sentiment score summary, top 3 market catalysts (when Hybrid mode is active), and a daily projection table.

3. **Tab 2 — Summary Statistics:**
   - Latest exchange rate, 7-day & 30-day MA, 7-day volatility, 7-day/30-day/YTD changes, 1-year min–max range, trend signal, and the last 200 processed records.

4. **Tab 3 — News & Catalysts:**
   - Displays up to 10 recent economic headlines from Google News RSS with per-article sentiment badges (`⬆ USD`, `⬆ IDR`, or `Neutral`), overall sentiment score, top 3 key drivers, and source links.

5. **Tab 4 — RupiahAI Chat:**
   - Multi-turn conversational analysis grounded in the computed forecast numbers, historical statistics, and news catalysts.

---

## CSV Format (Manual Upload)

Provide at least two columns—a date column and a rate/price column:

| Date       | Close    |
|------------|----------|
| 2024-01-02 | 15560.00 |
| 2024-01-03 | 15575.50 |

- Supported date column names: `Date`, `Time` (case-insensitive substring match)
- Supported rate column names: `Close`, `Price`, `Rate` (case-insensitive substring match)

---

## Forecasting Models & Hybrid Adjustment

| Mode / Model | Description |
|---|---|
| **SARIMA(1,1,1)** | Primary univariate statistical forecasting model |
| **Holt-Winters** | Automatic fallback if SARIMA fails to converge |
| **Hybrid News Adjustment** | Optional layer adjusting baseline projections using LLM sentiment score `[-1.0, +1.0]`, 7-day daily volatility, and user sensitivity weight |

Key parameters:
- Baseline confidence interval: **95%**
- Forecast horizon: **1–90 days** (requires at least **60 days** of historical data)
- Daily sentiment decay factor: **0.90**, with cumulative deviation capped at **±2.0%** from the baseline forecast.

---

## Tech Stack

- **Python 3.10+**
- **Streamlit** – Interactive web UI
- **yfinance** – Historical `USDIDR=X` market data
- **statsmodels** – SARIMA & Holt-Winters time-series forecasting
- **Google News RSS (`xml.etree` + `feedparser`)** – Live economic & macro news retrieval (no API key required)
- **Groq** (`openai/gpt-oss-120b`, configurable via `GROQ_MODEL`) – Structured JSON sentiment scoring & narrative analysis
- **Plotly** – Interactive financial charting
- **python-dotenv** – Environment variable management (`.env`)
- **watchdog** – Fast file watching for Streamlit hot-reload

---

## Troubleshooting

- **`NotOpenSSLWarning` or `TypeError: unsupported operand type(s) for |` on macOS:**
  Make sure you run Streamlit from a **Python 3.10+** `.venv` rather than macOS's system Python 3.9 (`/usr/bin/python3`, built with LibreSSL). Check with `which streamlit` or run `.venv/bin/streamlit run app.py`.
- **Groq API `404 model_not_found` error:**
  Check active models in [Groq Console Models](https://console.groq.com/docs/models) and set `GROQ_MODEL` in `.env` (for example, `GROQ_MODEL=openai/gpt-oss-20b`) without modifying source code.
- **News feed fails to load:**
  The app gracefully falls back to pure numeric forecasting mode with neutral sentiment.

---

## Disclaimer

> Forecasts and analyses generated by this application are **for informational purposes only** and **do not constitute financial or investment advice**. All financial decisions remain solely the responsibility of the user.
