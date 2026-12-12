# Ex-Showroom Car Price Predictor

A web application that predicts Indian car ex-showroom prices in **₹ (INR)** using the pre-trained `scikit-learn` pipeline in `model.joblib`. Every input field is optional—users enter whatever specs they know and leave the rest blank.

## Project Files

- `app.py` — Flask backend serving the UI (`/`), metadata & Make→Model options (`/options`), and predictions (`/predict`).
- `templates/index.html` — Responsive single-page UI with grouped specifications, live result card, and an About the Model section.
- `static/styles.css` — Layout and responsive styling.
- `static/app.js` — Client-side options loading, searchable Model combobox filtered by Make, INR digit-grouping formatting, loading/error states, and reset handling.
- `requirements.txt` — Python dependencies pinned to the exact `scikit-learn==1.9.0` version recorded in `model_meta.json`.
- Read-only model/data artifacts (untouched): `Ml.py`, `train_app_model.py`, `model.joblib`, `model_meta.json`, `cars_cleaned.csv`.

## Setup & Run

1. **Create and activate a virtual environment** (recommended, using Python compatible with `scikit-learn==1.9.0`):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   pip install -r requirements.txt
   ```

3. **Start the Flask server**:

   ```powershell
   python app.py
   ```

   Or, if using an existing Anaconda environment where the dependencies are already installed:

   ```powershell
   C:\Users\Superstar\anaconda3\python.exe app.py
   ```

4. **Open in your browser**:

   Navigate to `http://127.0.0.1:5000`.

## API Endpoints

- `GET /options` — Returns `model_meta.json` fields (`num_features`, `cat_options`, `metrics`, `n_rows`, `sklearn_version`), `make_models` (derived from `cars_cleaned.csv`), `unit`, and `model_type`.
- `POST /predict` — Accepts JSON with any subset of:
  - Numeric: `Power_bhp`, `Torque_Nm`, `Kerb_Weight`, `Displacement`, `ARAI_Certified_Mileage`, `Boot_Space`
  - Categorical: `Make`, `Model`, `Fuel_Type`
  - Returns `{"price": <number>, "unit": "₹ (INR)"}` or HTTP `400`/`500` with `{"error": "..."}`.

## Suggestions

Without modifying the existing model or training scripts, here are potential improvements for a future iteration:

1. **Clean mileage outliers in `cars_cleaned.csv` before training**: `model_meta.json` shows `ARAI_Certified_Mileage` max at `1449.0` km/l (caused by source CSV typos such as `1449 km/litre` and `142 km/litre`). Filtering or correcting impossible mileage values would tighten numeric range validation and prevent distortion.
2. **Log-transform the target variable**: `Ex-Showroom_Price` spans from roughly ₹2.36 lakh to over ₹21 crore, producing a large gap between MAE (~₹11.83 lakh) and RMSE (~₹72.70 lakh). Wrapping the regressor in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` would reduce relative error on mainstream vehicles.
3. **Add `Body_Type` or `Gears` / `Drivetrain` features**: When `Model` is left blank, body style and drivetrain carry strong pricing signal that the current 9-feature subset omits.
