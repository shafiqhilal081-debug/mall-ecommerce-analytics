
import pandas as pd

print("MEMULAI VALIDASI...", flush=True)

df = pd.read_csv("data/Online_Retail_Cleaned.csv")
daily = pd.read_csv("data/Daily_Sales.csv")

total_transaksi = df["Revenue"].sum()
total_harian = daily["Revenue"].sum()

print("\n===== VALIDASI DATA CLEANING =====")

print("\n1. JUMLAH DATA")
print("Transaksi bersih:", len(df))
print("Data penjualan harian:", len(daily))

print("\n2. VALIDASI PENDAPATAN")
print("Total dari transaksi: GBP", round(total_transaksi, 2))
print("Total dari harian: GBP", round(total_harian, 2))
print("Selisih: GBP", round(abs(total_transaksi - total_harian), 6))

print("\n3. VALIDASI DATA")
print("Harga nol/negatif:", (df["UnitPrice"] <= 0).sum())
print("Duplikat tersisa:", df.duplicated().sum())

print("Tanggal awal:", daily["Date"].min())
print("Tanggal akhir:", daily["Date"].max())

print("\n===== SELESAI =====", flush=True)
