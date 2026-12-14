
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Membaca dataset
df = pd.read_csv("data/Online_Retail_Cleaned.csv")
daily = pd.read_csv("data/Daily_Sales.csv")

daily["Date"] = pd.to_datetime(daily["Date"])

sns.set_theme(style="whitegrid")

# Informasi dataset
print("===== INFORMASI DATASET =====")
print("Jumlah transaksi:", len(df))
print("Jumlah produk unik:", df["StockCode"].nunique())
print("Jumlah negara:", df["Country"].nunique())
print("Jumlah pelanggan:", df["CustomerID"].nunique())

# Persiapan data grafik
top_products = (
    df[df["Quantity"] > 0]
    .groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

top_countries = (
    df.groupby("Country")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

daily["DayName"] = daily["Date"].dt.day_name()

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

day_sales = (
    daily.groupby("DayName")["Revenue"]
    .mean()
    .reindex(day_order)
)

# =====================================
# MEMBUAT 4 GRAFIK SEKALIGUS
# =====================================

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

fig.suptitle(
    "EDA - MALL E-COMMERCE SALES ANALYSIS",
    fontsize=18,
    fontweight="bold"
)

# Grafik 1: Tren penjualan harian
axes[0, 0].plot(
    daily["Date"],
    daily["Revenue"]
)

axes[0, 0].set_title("1. Tren Pendapatan Harian")
axes[0, 0].set_xlabel("Tanggal")
axes[0, 0].set_ylabel("Pendapatan (GBP)")
axes[0, 0].tick_params(axis="x", rotation=35)

# Grafik 2: Top 10 produk
top_products.sort_values().plot(
    kind="barh",
    ax=axes[0, 1]
)

axes[0, 1].set_title("2. Top 10 Produk Terlaris")
axes[0, 1].set_xlabel("Jumlah Unit Terjual")
axes[0, 1].set_ylabel("Produk")

# Grafik 3: Top 10 negara
top_countries.sort_values().plot(
    kind="barh",
    ax=axes[1, 0]
)

axes[1, 0].set_title("3. Top 10 Negara Berdasarkan Pendapatan")
axes[1, 0].set_xlabel("Pendapatan (GBP)")
axes[1, 0].set_ylabel("Negara")

# Grafik 4: Rata-rata pendapatan berdasarkan hari
day_sales.plot(
    kind="bar",
    ax=axes[1, 1]
)

axes[1, 1].set_title("4. Rata-rata Pendapatan per Hari")
axes[1, 1].set_xlabel("Hari")
axes[1, 1].set_ylabel("Pendapatan (GBP)")
axes[1, 1].tick_params(axis="x", rotation=35)

# Mengatur jarak antar grafik
plt.tight_layout(rect=[0, 0, 1, 0.95])

# Menampilkan semua grafik
plt.show()

# Menampilkan ringkasan
print("\n===== TOP 10 PRODUK =====")
print(top_products)

print("\n===== TOP 10 NEGARA =====")
print(top_countries)

print("\n===== RATA-RATA PENDAPATAN PER HARI =====")
print(day_sales)

print("\n===== EDA SELESAI =====")
