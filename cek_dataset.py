
import pandas as pd

# Membaca dataset Excel
file_path = "data/Online Retail.xlsx"

df = pd.read_excel(file_path)

# Menampilkan informasi dasar dataset
print("===== INFORMASI DATASET =====")
print("Jumlah baris dan kolom:", df.shape)

print("\n===== 5 DATA PERTAMA =====")
print(df.head())

print("\n===== NAMA KOLOM =====")
print(df.columns.tolist())

print("\n===== TIPE DATA =====")
print(df.dtypes)

print("\n===== INFORMASI DATA =====")
df.info()
