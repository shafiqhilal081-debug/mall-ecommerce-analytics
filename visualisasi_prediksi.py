
import pandas as pd
import matplotlib.pyplot as plt

# 1. Membaca hasil prediksi
df = pd.read_csv("data/Hasil_Prediksi.csv")

# 2. Mengubah tanggal
df["Date"] = pd.to_datetime(df["Date"])

# 3. Membuat grafik
plt.figure(figsize=(16, 7))

plt.plot(
    df["Date"],
    df["Actual_Revenue"],
    label="Pendapatan Aktual",
    color="black",
    linewidth=2
)

plt.plot(
    df["Date"],
    df["Linear_Regression"],
    label="Linear Regression",
    linestyle="--",
    linewidth=1.5
)

plt.plot(
    df["Date"],
    df["Random_Forest"],
    label="Random Forest",
    linestyle="--",
    linewidth=1.5
)

# 4. Pengaturan grafik
plt.title(
    "Perbandingan Pendapatan Aktual dan Prediksi Model",
    fontsize=15
)

plt.xlabel("Tanggal")
plt.ylabel("Pendapatan (GBP)")

plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)

plt.tight_layout()

# 5. Simpan grafik
plt.savefig(
    "data/Visualisasi_Prediksi.png",
    dpi=300,
    bbox_inches="tight"
)

# 6. Tampilkan grafik
plt.show()

print("Grafik berhasil disimpan!")
print("Lokasi: data/Visualisasi_Prediksi.png")
