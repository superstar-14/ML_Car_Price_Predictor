import json, joblib, sklearn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("cars_cleaned.csv")
target = "Ex-Showroom_Price"
df = df.dropna(subset=[target])

num_feats = ["Power_bhp", "Torque_Nm", "Kerb_Weight", "Displacement",
             "ARAI_Certified_Mileage", "Boot_Space"]
cat_feats = ["Make", "Model", "Fuel_Type"]   # swap Fuel_Type if your column is named differently

# Stop early if a column name is wrong
missing = [c for c in num_feats + cat_feats + [target] if c not in df.columns]
if missing:
    print("These columns don't exist in cars_cleaned.csv:", missing)
    print("Text columns you do have:")
    print(df.select_dtypes(exclude="number").nunique().sort_values())
    raise SystemExit

for c in cat_feats:
    df[c] = df[c].astype(str).str.strip().str.lower().replace("nan", np.nan)

X, y = df[num_feats + cat_feats], df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pre = ColumnTransformer([
    ("num", "passthrough", num_feats),    # HistGBR handles NaN on its own
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat_feats),
])

model = Pipeline([
    ("pre", pre),
    ("reg", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                          min_samples_leaf=15, random_state=42)),
])

model.fit(X_train, y_train)
preds = model.predict(X_test)
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f"Test R2 {r2:.3f} | MAE {mae:.4f} | RMSE {rmse:.4f}")

model.fit(X, y)    # final refit on all the data, after you've seen the honest test score
joblib.dump(model, "model.joblib")

meta = {
    "num_features": {c: [float(df[c].min()), float(df[c].max())] for c in num_feats},
    "cat_options": {c: sorted(df[c].dropna().unique().tolist()) for c in cat_feats},
    "metrics": {"r2": float(r2), "mae": float(mae), "rmse": float(rmse)},
    "n_rows": int(len(df)),
    "sklearn_version": sklearn.__version__,
}
json.dump(meta, open("model_meta.json", "w"), indent=2)
print("Saved model.joblib and model_meta.json")