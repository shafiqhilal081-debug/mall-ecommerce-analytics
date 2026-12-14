
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# 1. Membaca data training
train = pd.read_csv("data/Train.csv")

# 2. Menentukan fitur dan target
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

X_train = train[features]
y_train = train["Revenue"]

# 3. Membuat model Linear Regression
linear_model = LinearRegression()

# 4. Membuat model Random Forest
random_forest_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# 5. Melatih kedua model
print("Sedang melatih Linear Regression...")
linear_model.fit(X_train, y_train)

print("Sedang melatih Random Forest Regressor...")
random_forest_model.fit(X_train, y_train)

# 6. Menyimpan model
joblib.dump(linear_model, "data/linear_regression.pkl")
joblib.dump(random_forest_model, "data/random_forest.pkl")

# 7. Menampilkan hasil
print("\n===== HASIL TRAINING MODEL =====")
print("Jumlah data training:", len(X_train))
print("Jumlah fitur:", len(features))

print("\nModel berhasil dilatih dan disimpan:")
print("- data/linear_regression.pkl")
print("- data/random_forest.pkl")

print("\nProses training selesai!")
