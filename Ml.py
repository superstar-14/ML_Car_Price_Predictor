#Reading the Dataset and importing
import numpy as np
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

#Reading the Dataset
df= pd.read_csv(r"D:\Datasets\archive (1)\cars.csv")

#Replacing strings with NAN
placeholder = "missing_value"

counts = (df == placeholder).sum()                 # how many cells equal the placeholder, per column?
counts = counts[counts > 0].sort_values(ascending=False)
df = df.replace(placeholder, np.nan)

#Dropping Columns with more than half NAN values (1276 Rows)
nan_counts= df.isna().sum()
cols_to_drop = nan_counts[nan_counts>df.shape[0]//2].index
df = df.drop(columns=cols_to_drop)

#Cleaning output Column (From string to actual Numbers)
target = "Ex-Showroom_Price"
df[target] = (
    df[target]
    .astype(str)
    .str.replace(r"[^\d]", "", regex=True)  # remove ₹, Rs., commas, spaces, text
    .replace("", np.nan)
    .astype(float)
)

#Encoding Numeric Text(['Displacement', 'Fuel_Tank_Capacity', 'Height', 'Length', 'Width', 'ARAI_Certified_Mileage', 'Gears', 'Wheelbase'])

#Converting All columns to Numbers(1st loop) and converting m to mm in Height, width and Length (2nd loop)

for col in ["Height", "Length", "Width","Displacement","Fuel_Tank_Capacity","Gears","Wheelbase","Kerb_Weight","Ground_Clearance", "Minimum_Turning_Radius", "Boot_Space"]:
    df[col] = (df[col].astype(str)                       
                      .str.replace(",", "", regex=False) 
                      .str.extract(r"(\d+\.?\d*)")[0]    
                      .astype(float))
for col in ["Height", "Length", "Width"]: 
    in_meters = df[col] < 100
    df.loc[in_meters, col] = df.loc[in_meters, col] * 1000

for col in ["ARAI_Certified_Mileage", "City_Mileage"]:
    df[col] = (df[col].astype(str)
                      .str.replace(",", ".", regex=False)
                      .str.extract(r"(\d+\.?\d*)")[0]
                      .astype(float))

#Power and Torque unit conversions
p_unit = df["Power"].astype(str).str.extract(r"\d\s*([A-Za-z]+)")[0].str.lower()
power = df["Power"].astype(str).str.extract(r"(\d+\.?\d*)")[0].astype(float)
df["Power_bhp"] = power * p_unit.map({"ps": 0.9863, "bhp": 1.0, "hp": 1.0, "kw": 1.341})

t = df["Torque"].astype(str)
t_unit = t.str.extract(r"\d\s*([A-Za-z]+)")[0].str.lower()
torque = t.str.extract(r"(\d+\.?\d*)")[0].astype(float)
df["Torque_Nm"] = torque * t_unit.map({"nm": 1.0, "kgm":9.81})

rpm = t.str.extract(r"@\s*(\d+)\s*-?\s*(\d+)?").astype(float)
df["Torque_rpm"] = rpm.mean(axis=1)
df.loc[df["Torque_Nm"].isna(), "Torque_rpm"] = np.nan 

print(df[["Power_bhp", "Torque_Nm", "Torque_rpm"]].describe())
print(df[["Power_bhp", "Torque_Nm", "Torque_rpm"]].isna().sum())

df = df.drop(columns=["Power", "Torque", "Gross_Vehicle_Weight"])
df.to_csv("cars_cleaned.csv", index=False)
new_cols = ["Power_bhp", "Torque_Nm", "Torque_rpm", "City_Mileage", "Kerb_Weight",
            "Ground_Clearance", "Minimum_Turning_Radius", "Boot_Space"]
print(df[new_cols].dtypes)
print(df[new_cols].describe())

#train test split
target = "Ex-Showroom_Price"          
X = df.drop(columns=[target])
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Distributing Numerical and Categorical Columns
num_cols = X_train.select_dtypes(include="number").columns
cat_cols = X_train.select_dtypes(exclude="number").columns

#Separating Categorical Columns for encoding
numeric_text, binary_cols, onehot_cols, others = [], [], [], []

for col in cat_cols:
    vals = X_train[col].dropna().astype(str)
    n_unique = vals.nunique()
    simple_share = vals.str.fullmatch(r"\s*\d+\.?\d*\s*[A-Za-z%/]*\s*").mean()

    if simple_share > 0.9:             #"number + optional unit"
        numeric_text.append(col)
    elif n_unique <= 2:               #2 or fewer distinct values
        binary_cols.append(col)
    elif n_unique <= 20:              #small number of categories
        onehot_cols.append(col)
    else:
        others.append(col)

#Binary Columns
for col in binary_cols:
    for df_part in (X_train, X_test):
        cleaned = df_part[col].astype(str).str.strip().str.lower()
        mapped = pd.Series(
            np.where(cleaned.isin(["yes", "1", "true"]), "Yes", "No"),
            index=df_part.index,
            dtype=object,
        )
        df_part[col] = mapped.where(df_part[col].notna(), np.nan)

# 3. One Hot Columns
for col in onehot_cols:
    for df_part in (X_train, X_test):
        s = df_part[col].astype(str).str.strip().str.lower()
        is_missing = df_part[col].isna() | s.isin(["", "nan", "none", "missing_value"])
        df_part[col] = np.where(is_missing, "unknown", s)

#filling Numerical Columns #Use median for all skewness near 1
num_all = [
    c for c in dict.fromkeys(list(num_cols) + numeric_text)
    if c in X_train.columns and pd.api.types.is_numeric_dtype(X_train[c])
]
skew = X_train[num_all].skew().sort_values()
num_imputer = SimpleImputer(strategy="median")
X_train[num_all] = num_imputer.fit_transform(X_train[num_all])   
X_test[num_all]  = num_imputer.transform(X_test[num_all])

#Encoding Categorical Data
preprocessor = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), num_all),
        (
            "bin",
            OrdinalEncoder(
                categories=[["No", "Yes"]] * len(binary_cols),
                encoded_missing_value=0,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
            binary_cols,
        ),
        (
            "ohe",
            OneHotEncoder(
                drop="if_binary",
                handle_unknown="ignore",
                sparse_output=False,
            ),
            onehot_cols,
        ),
    ],
    remainder="drop",
)

X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc = preprocessor.transform(X_test)

candidates = {
    "Ridge": Ridge(alpha=10.0),
    "Lasso": Lasso(alpha=0.001, max_iter=5000),
    "DecisionTree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=42),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    ),
    "HistGBR": HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=15, random_state=42
    ),
    "KNN": KNeighborsRegressor(n_neighbors=7),
}

# Optional: include XGBoost if installed
try:
    from xgboost import XGBRegressor

    candidates["XGBoost"] = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
except ImportError:
    pass

for name, model in candidates.items():
    cv_r2 = cross_val_score(model, X_train_enc, y_train, cv=5, scoring="r2")
    model.fit(X_train_enc, y_train)
    preds = model.predict(X_test_enc)

    print(
        f"{name:14s} | CV R2: {cv_r2.mean():.3f} | "
        f"Test R2: {r2_score(y_test, preds):.3f} | "
        f"Test MAE: {mean_absolute_error(y_test, preds):.4f} | "
        f"Test RMSE: {np.sqrt(mean_squared_error(y_test, preds)):.4f}"
    )

#Training
print(df.columns.tolist())
print(df.select_dtypes(exclude="number").nunique().sort_values())