import json, joblib, sklearn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

SEED = 42
COPIES = 6          # randomly-blanked copies added per training car

df = pd.read_csv("cars_cleaned.csv")
target = "Ex-Showroom_Price"
df = df.dropna(subset=[target])
df = df[df[target] > 0]

num_feats = ["Power_bhp", "Torque_Nm", "Kerb_Weight", "Displacement",
             "ARAI_Certified_Mileage", "Boot_Space"]
cat_feats = ["Make", "Model", "Fuel_Type"]
all_feats = num_feats + cat_feats

missing = [c for c in all_feats + [target] if c not in df.columns]
if missing:
    print("These columns don't exist in cars_cleaned.csv:", missing)
    print(df.select_dtypes(exclude="number").nunique().sort_values())
    raise SystemExit

for c in cat_feats:
    df[c] = df[c].astype(str).str.strip().str.lower().replace("nan", np.nan)

X, y = df[all_feats], df[target]


# 1) Real gaps in the training data are filled (by Make, then overall median), so
#    "missing" stops being a hint that a car is an exotic.
def fill_real_gaps(X_):
    X_ = X_.copy()
    for c in num_feats:
        by_make = X_.groupby("Make")[c].transform("median")
        X_[c] = X_[c].fillna(by_make).fillna(X_[c].median())
    return X_


# 2) Teach the model what partly-filled forms look like. Each copy keeps a random
#    number of fields (0..all). Like the real form, Make is usually filled first and
#    Model is only possible once a Make is chosen.
def blank_rows(X_, seed, make_prob=0.7):
    r = np.random.default_rng(seed)
    n, m = X_.shape
    k = r.integers(0, m + 1, size=n)
    keep = r.random((n, m)).argsort(1).argsort(1) < k[:, None]
    i_make, i_model = all_feats.index("Make"), all_feats.index("Model")
    keep[:, i_make] |= r.random(n) < make_prob
    keep[:, i_model] &= keep[:, i_make]
    return X_.where(keep)


def augment(X_, y_, copies, seed):
    parts = [X_] + [blank_rows(X_, seed + i) for i in range(copies)]
    return pd.concat(parts, ignore_index=True), np.tile(np.asarray(y_), copies + 1)


# 3) Predict log(price) so errors are relative, and let the trees split on Make /
#    Model / Fuel natively. That lets rare makes (Ferrari, Rolls-Royce...) be grouped
#    with similar makes instead of needing their own leaf.
def build_model():
    pre = ColumnTransformer([
        ("num", "passthrough", num_feats),            # HistGBR handles NaN natively
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   min_frequency=2, max_categories=200)),   # HistGBR allows <=255
        ]), cat_feats),
    ])
    n_num = len(num_feats)
    reg = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, min_samples_leaf=5,
        categorical_features=list(range(n_num, n_num + len(cat_feats))),
        early_stopping=False,          # augmented copies would leak into an internal validation split
        random_state=SEED)
    return TransformedTargetRegressor(Pipeline([("pre", pre), ("reg", reg)]),
                                      func=np.log1p, inverse_func=np.expm1)


def score(model, X_, y_):
    p = model.predict(X_)
    return {
        "r2": float(r2_score(y_, p)),
        "mae": float(mean_absolute_error(y_, p)),
        "rmse": float(np.sqrt(mean_squared_error(y_, p))),
        "median_ape": float(np.median(np.abs(p - y_) / y_) * 100),
    }


# Split FIRST, augment only the training part, so the test set is untouched.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

X_aug, y_aug = augment(fill_real_gaps(X_train), y_train, COPIES, SEED)
model = build_model()
model.fit(X_aug, y_aug)

clean = score(model, X_test, y_test)
blanked = score(model, blank_rows(X_test, 999), y_test)
print(f"Clean test   | R2 {clean['r2']:.3f} | MAE {clean['mae']:,.0f} | median error {clean['median_ape']:.1f}%")
print(f"Blanked test | R2 {blanked['r2']:.3f} | MAE {blanked['mae']:,.0f} | median error {blanked['median_ape']:.1f}%")

# Final refit on all the data, after seeing the honest test scores.
X_all, y_all = augment(fill_real_gaps(X), y, COPIES, SEED)
model = build_model()
model.fit(X_all, y_all)
joblib.dump(model, "model.joblib")

# Sanity check: Make-only predictions vs the real median price of each make.
print("\nMake-only check (prediction vs real median price in your data):")
medians = df.groupby("Make")[target].median()
for mk in ["maruti suzuki", "hyundai", "bmw", "mercedes-benz", "ferrari", "lamborghini", "rolls-royce"]:
    if mk in medians.index:
        row = pd.DataFrame([{c: np.nan for c in all_feats} | {"Make": mk}])
        print(f"  {mk:15s} predicted {model.predict(row)[0]:>14,.0f} | real median {medians[mk]:>14,.0f}")

meta = {
    "num_features": {c: [float(df[c].min()), float(df[c].max())] for c in num_feats},
    "cat_options": {c: sorted(df[c].dropna().unique().tolist()) for c in cat_feats},
    "metrics": {
        "r2": clean["r2"], "mae": clean["mae"], "rmse": clean["rmse"],
        "median_ape": clean["median_ape"],
        "r2_blanked": blanked["r2"], "median_ape_blanked": blanked["median_ape"],
    },
    "n_rows": int(len(df)),
    "sklearn_version": sklearn.__version__,
}
json.dump(meta, open("model_meta.json", "w"), indent=2)
print("\nSaved model.joblib and model_meta.json")