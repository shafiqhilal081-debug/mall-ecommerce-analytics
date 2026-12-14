
import pandas as pd

# Membaca dataset fitur
df = pd.read_csv("data/ML_Features.csv")

# Menghitung batas pembagian 80:20
batas = int(len(df) * 0.8)

# Membagi data secara kronologis
train = df.iloc[:batas].copy()
test = df.iloc[batas:].copy()

# Menyimpan hasil pembagian
train.to_csv("data/Train.csv", index=False)
test.to_csv("data/Test.csv", index=False)

# Menampilkan hasil
print("===== PEMBAGIAN DATA TRAINING DAN TESTING =====")

print("\nData Training:")
print("Jumlah baris:", len(train))
print("Tanggal awal:", train["Date"].iloc[0])
print("Tanggal akhir:", train["Date"].iloc[-1])

print("\nData Testing:")
print("Jumlah baris:", len(test))
print("Tanggal awal:", test["Date"].iloc[0])
print("Tanggal akhir:", test["Date"].iloc[-1])

print("\nFile berhasil disimpan:")
print("- data/Train.csv")
print("- data/Test.csv")
