# AI Trading Bot for NSE

Production-oriented Python intraday signal system for NSE symbols using yfinance data, deterministic EMA/RSI/volume scoring, Gemini-assisted news filtering and explanations, Telegram alerts, and a Flask dashboard.

## Environment Variables

Set these in Replit Secrets, Render Environment, or your shell:

```bash
TELEGRAM_TOKEN=your_telegram_bot_token
CHAT_ID=your_telegram_chat_id
GEMINI_API_KEY=your_google_gemini_api_key
```

Optional:

```bash
PORT=5000
DISABLE_ENGINE=false
```

## Local Run

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`.

## Render

Use Python environment, set the environment variables, and use:

```bash
gunicorn app:app --workers 1 --threads 4 --timeout 120
```

The included `Procfile` already defines this command.

## Replit

Set secrets for the environment variables and press Run. The included `.replit` runs `python app.py`.

## Important Risk Note

This project generates structured signals only. It does not promise profit, does not claim fixed accuracy, and should be reviewed before any real-money use.
