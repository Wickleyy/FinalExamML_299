from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.inference import FraudInference, build_presets

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder="static", template_folder="templates")
engine = None


def get_engine() -> FraudInference:
    global engine
    if engine is None:
        engine = FraudInference(ROOT)
    return engine


def read_csv(name: str) -> list[dict]:
    path = ROOT / "model" / name
    if not path.is_file():
        return []
    return json.loads(pd.read_csv(path).to_json(orient="records"))


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/assets/<path:filename>")
def assets(filename: str):
    return send_from_directory(ROOT / "assets", filename)


@app.get("/api/metadata")
def metadata():
    item = get_engine()
    return jsonify({
        "features": item.feature_names,
        "options": item.prep["vocab"],
        "dataset": {
            "source": "kartik2112/fraud-detection",
            "rows": 1852394,
            "raw_columns": 14,
            "train": {"rows": 1102173, "fraud_rate": 0.005782},
            "validation": {"rows": 194502, "fraud_rate": 0.005825},
            "test": {"rows": 555719, "fraud_rate": 0.003860},
            "split": "time-based: 85% fraudTrain untuk train, 15% fraudTrain untuk validation, fraudTest untuk test",
        },
        "presets": build_presets(item.prep),
        "models": {
            "FFNN": {"config": item.ffnn_config, "metrics": item.ffnn_metrics},
            "TabNet": {"config": item.tabnet_config, "metrics": item.tabnet_metrics},
        },
        "experiments": {
            "balancing": read_csv("balancing.csv"), "capacity_test": read_csv("capacity_test.csv"),
            "signal_test": read_csv("signal_test.csv"), "finetuning_log": read_csv("finetuning_log.csv"),
            "comparison": read_csv("comparison.csv"),
        },
    })


@app.get("/api/experiments")
def experiments():
    return jsonify({name.removesuffix(".csv"): read_csv(name) for name in [
        "balancing.csv", "capacity_test.csv", "signal_test.csv", "finetuning_log.csv", "comparison.csv"
    ]})


@app.get("/api/assets")
def asset_index():
    files = sorted(path.name for path in (ROOT / "assets").iterdir() if path.is_file())
    return jsonify({"assets": [{"name": name, "url": f"/assets/{name}"} for name in files]})


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    try:
        return jsonify(get_engine().predict(body.get("transaction", body), body.get("threshold", 0.5)))
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify({"error": f"Input transaksi tidak valid: {exc}"}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Model belum dapat memproses transaksi: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
