import streamlit as st
import pandas as pd
import joblib

# =====================================
# KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Mall E-Commerce Analytics",
    page_icon="🛒",
    layout="wide"
)

# =====================================
# MEMBACA DATA
# =====================================

@st.cache_data
def load_data():
    daily = pd.read_csv("data/Daily_Sales.csv")
    daily["Date"] = pd.to_datetime(daily["Date"])

    evaluation = pd.read_csv("data/Hasil_Evaluasi.csv")

    return daily, evaluation


daily, evaluation = load_data()


# =====================================
# MEMBACA MODEL MACHINE LEARNING
# =====================================

@st.cache_resource
def load_models():

    linear_model = joblib.load(
        "data/linear_regression.pkl"
    )

    random_forest_model = joblib.load(
        "data/random_forest.pkl"
    )

    return linear_model, random_forest_model


linear_model, random_forest_model = load_models()


# =====================================
# HALAMAN 1: DASHBOARD
# =====================================

def dashboard():

    st.title("🛒 Mall E-Commerce Analytics")

    st.write(
        "Dashboard analisis penjualan dan prediksi "
        "pendapatan menggunakan Machine Learning."
    )

    st.divider()

    # Ringkasan penjualan
    total_revenue = daily["Revenue"].sum()
    average_revenue = daily["Revenue"].mean()
    best_revenue = daily["Revenue"].max()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Pendapatan",
        f"GBP {total_revenue / 1_000_000:.2f} Juta"
    )

    col2.metric(
        "Rata-rata Harian",
        f"GBP {average_revenue:,.2f}"
    )

    col3.metric(
        "Pendapatan Tertinggi",
        f"GBP {best_revenue:,.2f}"
    )

    st.divider()

    # Grafik pendapatan
    st.subheader("📈 Tren Pendapatan Harian")

    chart_data = daily.set_index("Date")[["Revenue"]]

    st.line_chart(
        chart_data,
        use_container_width=True
    )

    st.divider()

    # Evaluasi model
    st.subheader("🤖 Hasil Evaluasi Machine Learning")

    formatted_evaluation = evaluation.copy()

    for column in ["MAE", "MSE", "RMSE"]:
        formatted_evaluation[column] = (
            formatted_evaluation[column].map(
                lambda x: f"{x:,.2f}"
            )
        )

    formatted_evaluation["R2 Score"] = (
        formatted_evaluation["R2 Score"].map(
            lambda x: f"{x:.4f}"
        )
    )

    st.dataframe(
        formatted_evaluation,
        use_container_width=True,
        hide_index=True
    )

    st.caption("Sumber data: UCI Online Retail Dataset")
    st.caption("Project UAS Machine Learning - Mall E-Commerce")


# =====================================
# HALAMAN 2: ANALISIS PENJUALAN
# =====================================


def analisis_penjualan():

    st.title("📊 Analisis Penjualan")

    st.write(
        "Analisis performa penjualan Mall E-Commerce "
        "berdasarkan produk, negara, dan waktu."
    )

    

    st.divider()

    # Membaca dataset transaksi
    @st.cache_data
    def load_transaction_data():
        df = pd.read_csv(
            "data/Online_Retail_Cleaned.csv"
        )

        df["InvoiceDate"] = pd.to_datetime(
            df["InvoiceDate"]
        )

        return df

    transactions = load_transaction_data()

    # Filter tanggal
    st.subheader("🔎 Filter Periode")

    min_date = transactions["InvoiceDate"].min().date()
    max_date = transactions["InvoiceDate"].max().date()

    start_date, end_date = st.date_input(
        "Pilih rentang tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    filtered = transactions[
        (transactions["InvoiceDate"].dt.date >= start_date)
        & (transactions["InvoiceDate"].dt.date <= end_date)
    ]

    # Menampilkan jumlah transaksi
    st.success(
        f"Menampilkan {len(filtered):,} transaksi."
    )

    st.divider()

    # Grafik pendapatan bulanan
    st.subheader("📈 Tren Pendapatan Bulanan")

    monthly_sales = (
        filtered
        .set_index("InvoiceDate")["Revenue"]
        .resample("MS")
        .sum()
    )

    monthly_sales.index = monthly_sales.index.strftime("%B %Y")

    st.bar_chart(
        monthly_sales,
        use_container_width=True
    )


    # Analisis penjualan berdasarkan negara
    st.divider()

    st.subheader("🌍 Penjualan Berdasarkan Negara")

    country_sales = (
        filtered
        .groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    st.bar_chart(
        country_sales,
        use_container_width=True
    )

    st.dataframe(
        country_sales.reset_index().rename(
            columns={
                "Country": "Negara",
                "Revenue": "Total Pendapatan (£)"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


    # Analisis penjualan berdasarkan produk
    st.divider()

    st.subheader("🛍️ Produk Terlaris")

    product_sales = (
        filtered
        .groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    st.bar_chart(
        product_sales,
        use_container_width=True
    )

    st.dataframe(
        product_sales.reset_index().rename(
            columns={
                "Description": "Nama Produk",
                "Quantity": "Jumlah Terjual"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


    # Analisis penjualan berdasarkan hari
    st.divider()

    st.subheader("📅 Pendapatan Berdasarkan Hari")

    weekday_sales = (
        filtered.assign(
            Hari=filtered["InvoiceDate"].dt.day_name()
        )
        .groupby("Hari")["Revenue"]
        .sum()
        .reindex([
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ], fill_value=0)
    )

    st.bar_chart(
        weekday_sales,
        use_container_width=True
    )


# =====================================
# HALAMAN 3: PREDIKSI
# =====================================


def prediksi():

    st.title("🤖 Prediksi Machine Learning")

    st.write(
        "Prediksi pendapatan Mall E-Commerce "
        "menggunakan Linear Regression dan Random Forest."
    )

    st.divider()

    st.subheader("📊 Pilih Model Machine Learning")

    model_choice = st.selectbox(
        "Pilih model yang ingin digunakan:",
        [
            "Linear Regression",
            "Random Forest"
        ]
    )

    st.write("Model yang dipilih:", model_choice)

    st.info(
        "Model berhasil dimuat dan siap digunakan "
        "untuk melakukan prediksi."
    )


    st.divider()

    st.subheader("📁 Data Historis Penjualan")

    @st.cache_data
    def load_prediction_data():

        df = pd.read_csv(
            "data/ML_Features.csv"
        )

        df["Date"] = pd.to_datetime(df["Date"])

        return df

    prediction_data = load_prediction_data()

    st.dataframe(
        prediction_data.tail(10),
        use_container_width=True,
        hide_index=True
    )


    st.divider()

    st.subheader("🔮 Prediksi Pendapatan Hari Berikutnya")

    # Mengambil data historis
    historical = daily.sort_values("Date").reset_index(drop=True)

    # Menentukan tanggal prediksi
    next_date = historical["Date"].iloc[-1] + pd.Timedelta(days=1)

    # Membuat 8 fitur untuk prediksi
    next_features = pd.DataFrame([{
        "DayNumber": len(historical),
        "DayOfWeek": next_date.day_of_week,
        "Month": next_date.month,
        "Day": next_date.day,
        "IsWeekend": int(next_date.day_of_week >= 5),
        "Lag_1": historical["Revenue"].iloc[-1],
        "Lag_7": historical["Revenue"].iloc[-7],
        "RollingMean_7": historical["Revenue"].tail(7).mean()
    }])

    st.write(
        "Tanggal yang akan diprediksi:",
        next_date.strftime("%d %B %Y")
    )

    st.write("Fitur yang digunakan untuk prediksi:")

    st.dataframe(
        next_features,
        use_container_width=True,
        hide_index=True
    )


    # Melakukan prediksi menggunakan kedua model
    linear_prediction = linear_model.predict(next_features)[0]

    random_forest_prediction = random_forest_model.predict(next_features)[0]

    st.divider()

    st.subheader("📊 Hasil Prediksi Pendapatan")

    col1, col2 = st.columns(2)

    col1.metric(
        "Linear Regression",
        f"GBP {linear_prediction:,.2f}"
    )

    col2.metric(
        "Random Forest",
        f"GBP {random_forest_prediction:,.2f}"
    )

    st.caption(
        "Hasil merupakan estimasi pendapatan harian "
        "berdasarkan data historis."
    )


    st.divider()

    st.subheader("📈 Perbandingan Prediksi Model")

    comparison = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest"
        ],
        "Prediksi Pendapatan": [
            linear_prediction,
            random_forest_prediction
        ]
    })

    st.bar_chart(
        comparison.set_index("Model"),
        use_container_width=True
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


# =====================================
# HALAMAN 4: EVALUASI MODEL
# =====================================


def evaluasi_model():

    st.title("📋 Evaluasi Model Machine Learning")

    st.write(
        "Evaluasi performa Linear Regression dan "
        "Random Forest menggunakan data pengujian."
    )

    st.divider()

    st.subheader("📊 Perbandingan Metrik Evaluasi")

    st.dataframe(
        evaluation,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("📖 Penjelasan Metrik")

    st.markdown("""
    **1. MAE (Mean Absolute Error)**

    Mengukur rata-rata selisih absolut antara nilai aktual
    dan nilai prediksi. Semakin kecil semakin baik.

    **2. MSE (Mean Squared Error)**

    Mengukur rata-rata kuadrat kesalahan prediksi.
    Semakin kecil semakin baik.

    **3. RMSE (Root Mean Squared Error)**

    Mengukur kesalahan prediksi dalam satuan yang sama
    dengan pendapatan. Semakin kecil semakin baik.

    **4. R² Score (Coefficient of Determination)**

    Mengukur kemampuan model menjelaskan variasi data.
    Semakin mendekati 1 semakin baik.
    """)

    st.divider()

    st.subheader("🏆 Kesimpulan Evaluasi")

    st.write(
        "Berdasarkan hasil pengujian sebelumnya, "
        "Random Forest memiliki performa lebih baik "
        "dibandingkan Linear Regression pada metrik "
        "MAE, MSE, RMSE, dan R² Score."
    )



# =====================================
# NAVIGASI APLIKASI
# =====================================

dashboard_page = st.Page(
    dashboard,
    title="Dashboard",
    icon="🏠",
    default=True
)

analisis_page = st.Page(
    analisis_penjualan,
    title="Analisis Penjualan",
    icon="📊"
)

prediksi_page = st.Page(
    prediksi,
    title="Prediksi Machine Learning",
    icon="🤖"
)

evaluasi_page = st.Page(
    evaluasi_model,
    title="Evaluasi Model",
    icon="📋"
)

navigation = st.navigation(
    {
        "MENU UTAMA": [
            dashboard_page,
            analisis_page
        ],
        "MACHINE LEARNING": [
            prediksi_page,
            evaluasi_page
        ]
    }
)

navigation.run()
