
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# =====================================
# MEMBACA SELURUH DATA
# =====================================

df = pd.read_csv("data/ML_Features.csv")

features = [
    "DayNumber",
    "DayOfWeek",
    "Month",
    "Day",
    "IsWeekend",
    "Lag_1",
    "Lag_7",
    "RollingMean_7"
]

X = df[features]
y = df["Revenue"]

# =====================================
# MELATIH MODEL FINAL
# =====================================

linear_model = LinearRegression()

random_forest_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

linear_model.fit(X, y)
random_forest_model.fit(X, y)

# =====================================
# MENYIMPAN MODEL FINAL
# =====================================

joblib.dump(
    linear_model,
    "data/linear_regression_final.pkl"
)

joblib.dump(
    random_forest_model,
    "data/random_forest_final.pkl"
)

print("Model final berhasil dilatih menggunakan seluruh data.")
print("Jumlah data training:", len(df))
print("Tanggal awal:", df["Date"].iloc[0])
print("Tanggal akhir:", df["Date"].iloc[-1])
print("Model berhasil disimpan.")
