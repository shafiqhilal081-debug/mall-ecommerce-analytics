
import pandas as pd

df = pd.read_excel("data/Online Retail.xlsx")

kolom = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID"
]

# 1. Contoh transaksi pembatalan
print("===== CONTOH TRANSAKSI PEMBATALAN =====")
cancel = df[df["InvoiceNo"].astype(str).str.startswith("C")]
print(cancel[kolom].head(10))

print("\nJumlah baris pembatalan:", len(cancel))
print("Jumlah invoice pembatalan unik:", cancel["InvoiceNo"].nunique())

# 2. Contoh quantity negatif
print("\n===== CONTOH QUANTITY NEGATIF =====")
negative_qty = df[df["Quantity"] < 0]
print(negative_qty[kolom].head(10))

# 3. Contoh UnitPrice nol
print("\n===== CONTOH UNIT PRICE NOL =====")
zero_price = df[df["UnitPrice"] == 0]
print(zero_price[kolom].head(10))

# 4. Contoh UnitPrice negatif
print("\n===== CONTOH UNIT PRICE NEGATIF =====")
negative_price = df[df["UnitPrice"] < 0]
print(negative_price[kolom])

# 5. Contoh data duplikat
print("\n===== CONTOH DATA DUPLIKAT =====")
duplicates = df[df.duplicated(keep=False)]
print(duplicates[kolom].head(10))
