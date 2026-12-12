import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
META_PATH = BASE_DIR / "model_meta.json"
DATA_PATH = BASE_DIR / "cars_cleaned.csv"

PRICE_UNIT = "₹ (INR)"

NUM_FEATURES = [
    "Power_bhp",
    "Torque_Nm",
    "Kerb_Weight",
    "Displacement",
    "ARAI_Certified_Mileage",
    "Boot_Space",
]
CAT_FEATURES = ["Make", "Model", "Fuel_Type"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

FEATURE_META_UI = {
    "Power_bhp": {"label": "Power", "unit": "bhp"},
    "Torque_Nm": {"label": "Torque", "unit": "Nm"},
    "Kerb_Weight": {"label": "Kerb weight", "unit": "kg"},
    "Displacement": {"label": "Displacement", "unit": "cc"},
    "ARAI_Certified_Mileage": {"label": "Mileage", "unit": "km/l"},
    "Boot_Space": {"label": "Boot space", "unit": "litres"},
}

app = Flask(__name__)

model = None
model_meta = None
make_models = {}
startup_error = None


def _clean_cat(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    s = str(value).strip().lower()
    if s == "" or s == "nan":
        return None
    return s


def load_artifacts():
    global model, model_meta, make_models, startup_error
    try:
        with META_PATH.open("r", encoding="utf-8") as f:
            model_meta = json.load(f)

        model = joblib.load(MODEL_PATH)

        # Read cars_cleaned.csv ONLY to derive the Make -> Models mapping
        df_cars = pd.read_csv(DATA_PATH, usecols=["Make", "Model"])
        mapping = {}
        for _, row in df_cars.iterrows():
            mk = _clean_cat(row["Make"])
            md = _clean_cat(row["Model"])
            if mk and md:
                mapping.setdefault(mk, set()).add(md)
        make_models = {mk: sorted(mds) for mk, mds in sorted(mapping.items())}
        startup_error = None
    except Exception as exc:
        model = None
        startup_error = f"Failed to load model artifacts: {exc}"


load_artifacts()


def _parse_numeric(raw_value, field_name):
    if raw_value is None:
        return np.nan
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped == "":
            return np.nan
        raw_value = stripped
    if isinstance(raw_value, bool):
        raise ValueError(f"{FEATURE_META_UI[field_name]['label']} must be a valid number.")
    try:
        val = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{FEATURE_META_UI[field_name]['label']} must be a valid number.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{FEATURE_META_UI[field_name]['label']} must be a finite number.")
    return val


def _validate_numeric_range(val, field_name):
    if np.isnan(val):
        return
    bounds = model_meta.get("num_features", {}).get(field_name)
    meta_ui = FEATURE_META_UI[field_name]
    label = meta_ui["label"]
    unit = meta_ui["unit"]

    if val <= 0:
        raise ValueError(f"{label} must be greater than 0 {unit}.")

    if not bounds or len(bounds) != 2:
        return
    min_val, max_val = float(bounds[0]), float(bounds[1])
    span = max_val - min_val

    # Slightly outside min/max is allowed; reject values outside by a large margin
    allowed_low = min_val * 0.5
    allowed_high = max_val + 0.25 * span

    if val < allowed_low or val > allowed_high:
        raise ValueError(
            f"{label} ({val:g} {unit}) is outside the expected range "
            f"({min_val:g}–{max_val:g} {unit}) by too large a margin."
        )


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/options", methods=["GET"])
def get_options():
    if startup_error or model_meta is None:
        return jsonify({"error": startup_error or "Model metadata is unavailable."}), 500
    payload = dict(model_meta)
    payload["make_models"] = make_models
    payload["unit"] = PRICE_UNIT
    payload["model_type"] = "Gradient Boosting (HistGradientBoostingRegressor)"
    return jsonify(payload)


@app.route("/predict", methods=["POST"])
def predict():
    if startup_error or model is None or model_meta is None:
        return jsonify({"error": startup_error or "Model is not loaded."}), 500

    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    row = {}
    try:
        for col in NUM_FEATURES:
            val = _parse_numeric(data.get(col), col)
            _validate_numeric_range(val, col)
            row[col] = val

        for col in CAT_FEATURES:
            cleaned = _clean_cat(data.get(col))
            row[col] = cleaned if cleaned is not None else np.nan
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    all_blank = all(
        (isinstance(row[c], float) and math.isnan(row[c]))
        for c in ALL_FEATURES
    )
    if all_blank:
        return jsonify({"error": "Please enter at least one car specification to get a price estimate."}), 400

    input_df = pd.DataFrame([row], columns=ALL_FEATURES)
    try:
        pred = model.predict(input_df)[0]
        price = float(pred)
        if not math.isfinite(price):
            raise ValueError("Model returned a non-finite prediction.")
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    return jsonify({"price": round(price, 2), "unit": PRICE_UNIT})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
