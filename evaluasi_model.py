
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Membaca data testing
test = pd.read_csv("data/Test.csv")

# 2. Menentukan fitur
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

X_test = test[features]
y_test = test["Revenue"]

# 3. Memuat model yang sudah dilatih
linear_model = joblib.load("data/linear_regression.pkl")
random_forest_model = joblib.load("data/random_forest.pkl")

# 4. Melakukan prediksi
linear_predictions = linear_model.predict(X_test)
rf_predictions = random_forest_model.predict(X_test)

# 5. Membuat fungsi evaluasi
def evaluasi(nama_model, aktual, prediksi):

    mae = mean_absolute_error(aktual, prediksi)
    mse = mean_squared_error(aktual, prediksi)
    rmse = np.sqrt(mse)
    r2 = r2_score(aktual, prediksi)

    return {
        "Model": nama_model,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }

# 6. Menghitung metrik kedua model
hasil_linear = evaluasi(
    "Linear Regression",
    y_test,
    linear_predictions
)

hasil_rf = evaluasi(
    "Random Forest",
    y_test,
    rf_predictions
)

# 7. Membandingkan hasil
hasil = pd.DataFrame([
    hasil_linear,
    hasil_rf
])

# 8. Menampilkan hasil evaluasi
print("===== HASIL EVALUASI MACHINE LEARNING =====")
print("Jumlah data testing:", len(X_test))

print("\nPerbandingan Performa Model:")
print(hasil.to_string(index=False))

# 9. Menyimpan hasil prediksi
hasil_prediksi = pd.DataFrame({
    "Date": test["Date"],
    "Actual_Revenue": y_test,
    "Linear_Regression": linear_predictions,
    "Random_Forest": rf_predictions
})

hasil_prediksi.to_csv(
    "data/Hasil_Prediksi.csv",
    index=False
)

hasil.to_csv("data/Hasil_Evaluasi.csv", index=False)

print("\nFile berhasil disimpan:")
print("- data/Hasil_Prediksi.csv")
print("- data/Hasil_Evaluasi.csv")

print("\nEvaluasi model selesai!")
