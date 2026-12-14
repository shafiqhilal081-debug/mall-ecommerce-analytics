
import pandas as pd
from pathlib import Path

# ==========================================
# 1. MEMBACA DATASET
# ==========================================

file_path = Path("data/Online Retail.xlsx")
output_dir = Path("data")

df = pd.read_excel(file_path)

print("===== DATA AWAL =====")
print("Jumlah baris awal:", len(df))


# ==========================================
# 2. MENGHAPUS DATA DUPLIKAT
# ==========================================

jumlah_duplikat = df.duplicated().sum()

df = df.drop_duplicates()

print("\n===== DATA DUPLIKAT =====")
print("Duplikat dihapus:", jumlah_duplikat)
print("Jumlah baris setelah hapus duplikat:", len(df))


# ==========================================
# 3. MENANGANI DATA KOSONG
# ==========================================

df["Description"] = df["Description"].fillna("Unknown")

# CustomerID kosong tetap dipertahankan


# ==========================================
# 4. MEMISAHKAN TRANSAKSI TIDAK VALID
# ==========================================

data_tidak_valid = df[df["UnitPrice"] <= 0].copy()

# Hanya transaksi dengan harga positif
df_clean = df[df["UnitPrice"] > 0].copy()


# ==========================================
# 5. MENGHITUNG PENDAPATAN
# ==========================================

df_clean["Revenue"] = (
    df_clean["Quantity"] * df_clean["UnitPrice"]
)

# Menandai transaksi pembatalan
df_clean["IsCancellation"] = (
    df_clean["InvoiceNo"].astype(str).str.startswith("C")
)


# ==========================================
# 6. MENYIMPAN DATA TRANSAKSI BERSIH
# ==========================================

cleaned_path = output_dir / "Online_Retail_Cleaned.csv"

df_clean.to_csv(
    cleaned_path,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 7. AGREGASI PENJUALAN HARIAN
# ==========================================

df_clean["InvoiceDate"] = pd.to_datetime(
    df_clean["InvoiceDate"]
)

df_clean = df_clean.set_index("InvoiceDate")

daily_sales = (
    df_clean["Revenue"]
    .resample("D")
    .sum()
    .reset_index()
)

daily_sales.columns = ["Date", "Revenue"]


# ==========================================
# 8. MENYIMPAN DATA PENJUALAN HARIAN
# ==========================================

daily_path = output_dir / "Daily_Sales.csv"

daily_sales.to_csv(
    daily_path,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 9. MENAMPILKAN HASIL CLEANING
# ==========================================

print("\n===== HASIL CLEANING =====")
print("Jumlah transaksi bersih:", len(df_clean))
print("Transaksi harga nol/negatif dipisahkan:", len(data_tidak_valid))
print("Description kosong:", df_clean["Description"].isna().sum())
print("CustomerID kosong:", df_clean["CustomerID"].isna().sum())

print("\n===== HASIL PENJUALAN HARIAN =====")
print("Jumlah hari:", len(daily_sales))
print("Total pendapatan bersih: £", round(daily_sales["Revenue"].sum(), 2))
print("Rata-rata pendapatan harian: £", round(daily_sales["Revenue"].mean(), 2))

print("\n===== 5 DATA PENJUALAN HARIAN =====")
print(daily_sales.head())

print("\n===== FILE BERHASIL DISIMPAN =====")
print(cleaned_path)
print(daily_path)
