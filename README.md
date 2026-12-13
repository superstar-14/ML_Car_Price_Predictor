# Ex-Showroom Car Price Predictor

A Flask web app that predicts the **ex-showroom price of Indian cars in ₹ (INR)** from whatever specifications you know. Every input is optional: fill in what you have, leave the rest blank, and the model estimates the price.

The prediction comes from a scikit-learn `HistGradientBoostingRegressor` pipeline trained on 1,276 cars and saved as `model.joblib`.

## Features

- **All fields optional.** Enter any subset of the nine inputs and get a prediction.
- **Searchable Make → Model selector.** The Model list filters automatically based on the chosen Make.
- **Indian digit grouping.** Prices are shown in the lakh/crore style (for example, ₹12,34,567).
- **Responsive single-page UI.** Grouped specification sections, a live result card, loading and error states, a reset button, and an "About the Model" section.
- **Simple JSON API** for use outside the web UI.

## Tech Stack

- **Backend:** Python, Flask
- **ML:** scikit-learn (`HistGradientBoostingRegressor` in a preprocessing pipeline), pandas, joblib
- **Frontend:** HTML, CSS, vanilla JavaScript
- **Deployment:** gunicorn (for example, on Render)

## Project Structure

```
.
├── app.py                # Flask backend: UI (/), options (/options), predictions (/predict)
├── templates/
│   └── index.html        # Single-page UI
├── static/
│   ├── styles.css        # Layout and responsive styling
│   └── app.js            # Options loading, Make→Model combobox, formatting, form handling
├── Ml.py                 # Data cleaning and model experiments
├── train_app_model.py    # Trains the model and writes model.joblib + model_meta.json
├── cars_cleaned.csv      # Cleaned training dataset (1,276 cars)
├── model.joblib          # Trained scikit-learn pipeline
├── model_meta.json       # Feature lists, category options, metrics, sklearn version
└── requirements.txt      # Python dependencies
```

## Inputs

| Type | Fields |
|---|---|
| Numeric | `Power_bhp`, `Torque_Nm`, `Kerb_Weight`, `Displacement`, `ARAI_Certified_Mileage`, `Boot_Space` |
| Categorical | `Make`, `Model`, `Fuel_Type` |

## Getting Started

### Prerequisites

- Python version compatible with `scikit-learn==1.9.0`
- `pip`

`requirements.txt` pins scikit-learn to the exact version recorded in `model_meta.json`. The saved `model.joblib` should be loaded with the same version it was trained with.

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Create and activate a virtual environment (recommended)

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## API

### `GET /options`

Returns the data the UI needs to build its form:

- `num_features`, `cat_options`, `metrics`, `n_rows`, `sklearn_version` (from `model_meta.json`)
- `make_models`: the Make → Model mapping derived from `cars_cleaned.csv`
- `unit` and `model_type`

### `POST /predict`

Accepts JSON containing any subset of the input fields.

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"Make": "Maruti Suzuki", "Fuel_Type": "Petrol", "Power_bhp": 103}'
```

Success response:

```json
{ "price": 1234567.0, "unit": "₹ (INR)" }
```

Errors return HTTP `400` or `500` with `{ "error": "..." }`.

## About the Model

| | |
|---|---|
| Algorithm | `HistGradientBoostingRegressor` (scikit-learn) |
| Training data | 1,276 cars (`cars_cleaned.csv`) |
| Features | 9 (6 numeric, 3 categorical) |
| Target | `Ex-Showroom_Price` in ₹ |
| MAE | about ₹11.83 lakh |
| RMSE | about ₹72.70 lakh |

The large gap between MAE and RMSE comes from the wide price range in the data, from roughly ₹2.36 lakh to over ₹21 crore. A small number of very expensive cars inflates the squared error, while typical mainstream predictions are much closer.

### Retraining

To retrain after changing the data or features:

```bash
python train_app_model.py
```

This regenerates `model.joblib` and `model_meta.json`. Commit both so the app and the recorded sklearn version stay in sync.

## Deployment (Render)

The app can be hosted as a free Render **Web Service**:

1. Push the repository to GitHub.
2. Create a new Web Service on Render and connect the repository.
3. Set the following:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:app`
4. Make sure `gunicorn` is listed in `requirements.txt`.

Free-tier services spin down when idle, so the first request after a pause can take a while.

## Known Limitations

- **Sparse inputs can give inflated estimates.** When most fields are blank, the pipeline fills the missing values automatically, and the resulting prediction can be higher than expected. The more specs you provide, the more reliable the estimate.
- **Estimates only.** Predictions are statistical estimates from a small dataset and are not official prices.
- **Rare and high-end cars** have little training data, so their predictions are the least reliable.

## Future Improvements

1. **Clean mileage outliers before training.** `ARAI_Certified_Mileage` has a recorded maximum of `1449.0` km/l, caused by source typos such as `1449 km/litre` and `142 km/litre`. Correcting or filtering impossible values would tighten range validation and remove distortion.
2. **Log-transform the target.** Wrapping the regressor in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` would reduce relative error on mainstream vehicles and narrow the MAE/RMSE gap.
3. **Add more features.** `Body_Type`, `Gears`, or `Drivetrain` carry strong pricing signal, especially when `Model` is left blank.
4. **Handle blank inputs explicitly.** Treat missing values more carefully (or show a confidence hint) so sparse queries do not produce misleadingly high prices.