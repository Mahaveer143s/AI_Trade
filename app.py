from __future__ import annotations

import os

from flask import Flask, jsonify, render_template

from engine import TradingEngine
from logger import get_logger


logger = get_logger(__name__)

app = Flask(__name__)
engine = TradingEngine()
if os.getenv("DISABLE_ENGINE", "false").lower() != "true":
    engine.start()


@app.before_request
def ensure_engine_started() -> None:
    if os.getenv("DISABLE_ENGINE", "false").lower() != "true":
        engine.start()


@app.route("/")
def index():
    return render_template(
        "index.html",
        signals=engine.get_signals(),
        candidates=engine.get_candidates(),
        status=engine.get_status(),
    )


@app.route("/api/signals")
def api_signals():
    return jsonify(
        {
            **engine.get_status(),
            "signals": engine.get_signals(),
            "candidates": engine.get_candidates(),
        }
    )


@app.route("/api/intraday")
def api_intraday():
    return jsonify(engine.get_intraday_focus())


@app.route("/api/report")
def api_report():
    report = engine.generate_eod_report(force=True)
    return jsonify(report or {"status": "empty", "message": "No recommendations to report yet."})


@app.route("/api/performance")
def api_performance():
    return jsonify(engine.get_performance())


@app.route("/health")
def health():
    return jsonify({"status": "ok", **engine.get_status()})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    logger.info("Starting Flask app on port %s", port)
    engine.start()
    app.run(host="0.0.0.0", port=port)
