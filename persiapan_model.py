
import pandas as pd

# 1. Membaca data penjualan harian
df = pd.read_csv("data/Daily_Sales.csv")

# 2. Mengubah kolom Date menjadi datetime
df["Date"] = pd.to_datetime(df["Date"])

# 3. Mengurutkan data berdasarkan tanggal
df = df.sort_values("Date").reset_index(drop=True)

# 4. Membuat fitur berdasarkan tanggal
df["DayNumber"] = range(len(df))
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

# 5. Membuat fitur pendapatan sebelumnya
df["Lag_1"] = df["Revenue"].shift(1)
df["Lag_7"] = df["Revenue"].shift(7)

# 6. Rata-rata pendapatan 7 hari sebelumnya
df["RollingMean_7"] = (
    df["Revenue"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

# 7. Menghapus baris yang belum memiliki fitur lengkap
df = df.dropna().reset_index(drop=True)

# 8. Menyimpan dataset fitur
df.to_csv("data/ML_Features.csv", index=False)

# 9. Menampilkan hasil
print("===== HASIL PERSIAPAN FITUR MACHINE LEARNING =====")
print("Jumlah baris:", len(df))
print("Jumlah kolom:", len(df.columns))

print("\nKolom fitur:")
print(df.columns.tolist())

print("\n5 data pertama:")
print(df.head())

print("\nFile berhasil disimpan: data/ML_Features.csv")
