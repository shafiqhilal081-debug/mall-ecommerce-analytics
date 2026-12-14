
import pandas as pd

# Membaca dataset
df = pd.read_excel("data/Online Retail.xlsx")

print("===== 1. DATA KOSONG =====")
print(df.isnull().sum())

print("\n===== 2. DATA DUPLIKAT =====")
print("Jumlah duplikat:", df.duplicated().sum())

print("\n===== 3. TRANSAKSI PEMBATALAN =====")
print("Jumlah invoice pembatalan:",
      df["InvoiceNo"].astype(str).str.startswith("C").sum())

print("\n===== 4. QUANTITY =====")
print("Quantity negatif:", (df["Quantity"] < 0).sum())
print("Quantity nol:", (df["Quantity"] == 0).sum())

print("\n===== 5. UNIT PRICE =====")
print("UnitPrice nol:", (df["UnitPrice"] == 0).sum())
print("UnitPrice negatif:", (df["UnitPrice"] < 0).sum())

print("\n===== 6. RENTANG TANGGAL =====")
print("Tanggal paling awal:", df["InvoiceDate"].min())
print("Tanggal paling akhir:", df["InvoiceDate"].max())

print("\n===== 7. STATISTIK DESKRIPTIF =====")
print(df[["Quantity", "UnitPrice"]].describe())
