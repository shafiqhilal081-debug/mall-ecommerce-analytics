import streamlit as st
import pandas as pd
import joblib
from textwrap import dedent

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
# LANDING PAGE
# =====================================


def landing_page():

    st.markdown("""
        <style>
        .hero-section {
            padding: 65px 25px 35px;
            background: linear-gradient(135deg, #EEF2FF 0%, #F8FAFC 55%, #F5F3FF 100%);
            border: 1px solid #E0E7FF;
            border-radius: 24px;
            margin-bottom: 30px;
        }

        .hero-badge {
            display: inline-block;
            background: #E0E7FF;
            color: #4338CA;
            padding: 8px 15px;
            border-radius: 30px;
            font-size: 12px;
            font-weight: 700;
            margin-bottom: 22px;
        }

        .hero-title {
            font-size: 52px;
            font-weight: 850;
            line-height: 1.12;
            color: #172554;
            letter-spacing: -1.8px;
            margin-bottom: 20px;
        }

        .hero-gradient {
            background: linear-gradient(90deg, #2563EB, #7C3AED);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-description {
            font-size: 17px;
            line-height: 1.8;
            color: #64748B;
            max-width: 650px;
            margin-bottom: 10px;
        }

        .feature-card {
            background: #FFFFFF;
            padding: 26px 23px;
            border-radius: 18px;
            border: 1px solid #E2E8F0;
            min-height: 205px;
            box-shadow: 0 5px 18px rgba(15, 23, 42, 0.04);
        }

        .feature-icon {
            font-size: 30px;
            margin-bottom: 18px;
        }

        .feature-card h3 {
            color: #172554;
            font-size: 19px;
            font-weight: 750;
            margin-bottom: 12px;
        }

        .feature-card p {
            color: #64748B;
            font-size: 14px;
            line-height: 1.7;
            margin: 0;
        }

        .section-heading {
            color: #172554;
            font-size: 23px;
            font-weight: 750;
            margin: 25px 0 18px;
        }

        .footer-text {
            color: #94A3B8;
            font-size: 13px;
            text-align: center;
            padding: 18px 0;
        }
        </style>
    """, unsafe_allow_html=True)

    
    # HERO SECTION
    st.html("""
<div class="hero-section">
    <div class="hero-badge">
        ✨ E-COMMERCE DATA INTELLIGENCE
    </div>

    <div class="hero-title">
        Mall E-Commerce<br>
        <span class="hero-gradient">Analytics</span>
    </div>

    <p class="hero-description">
        Discover valuable insights from e-commerce sales data.
        Analyze revenue trends, identify top-performing products,
        and explore machine learning predictions to support
        smarter business decisions.
    </p>
</div>
""")
    if st.button("🚀 Explore Analytics", type="primary"):
        st.switch_page(dashboard_page)

    st.markdown(
        '<div class="section-heading">Explore Our Features</div>',
        unsafe_allow_html=True
    )

    
    # FEATURE CARDS
    col1, col2, col3 = st.columns(
    [1, 1, 1],
    gap="large"
)

    with col1:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <h3>Sales Analysis</h3>
            <p>
                Explore revenue trends, top-selling products,
                country performance, and daily sales insights.
            </p>
        </div>
        """)

    with col2:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <h3>Machine Learning</h3>
            <p>
                Estimate future revenue using Linear Regression
                and Random Forest prediction models.
            </p>
        </div>
        """)

    with col3:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <h3>Model Evaluation</h3>
            <p>
                Compare prediction accuracy using MAE, MSE,
                RMSE, and R² Score metrics.
            </p>
        </div>
        """)

   
    
    # FEATURE CARDS - ELEGANT ICONS
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">
                <svg width="32" height="32" viewBox="0 0 24 24"
                     fill="none" stroke="#52677D"
                     stroke-width="1.5" stroke-linecap="round"
                     stroke-linejoin="round">
                    <path d="M3 3v18h18"/>
                    <path d="m7 14 4-4 4 3 6-7"/>
                </svg>
            </div>
            <h3>Sales Analysis</h3>
            <p>Understand sales performance, discover product trends,
            and explore business growth through historical data.</p>
        </div>
        """)

    with col2:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">
                <svg width="32" height="32" viewBox="0 0 24 24"
                     fill="none" stroke="#52677D"
                     stroke-width="1.5" stroke-linecap="round"
                     stroke-linejoin="round">
                    <circle cx="12" cy="5" r="2"/>
                    <circle cx="5" cy="18" r="2"/>
                    <circle cx="19" cy="18" r="2"/>
                    <path d="M12 7v4"/>
                    <path d="M12 11 5 16"/>
                    <path d="m12 11 7 5"/>
                </svg>
            </div>
            <h3>Machine Learning</h3>
            <p>Explore revenue estimates powered by Linear Regression
            and Random Forest models.</p>
        </div>
        """)

    with col3:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">
                <svg width="32" height="32" viewBox="0 0 24 24"
                     fill="none" stroke="#52677D"
                     stroke-width="1.5" stroke-linecap="round"
                     stroke-linejoin="round">
                    <path d="M4 19V5"/>
                    <path d="M4 19h17"/>
                    <rect x="7" y="12" width="3" height="5" rx="0.5"/>
                    <rect x="13" y="8" width="3" height="9" rx="0.5"/>
                    <path d="m7 9 4-3 4 1 5-4"/>
                </svg>
            </div>
            <h3>Model Evaluation</h3>
            <p>Measure model performance and compare prediction
            accuracy through reliable evaluation metrics.</p>
        </div>
        """)

    st.write("")


    st.markdown("""
        <div class="footer-text">
            Mall E-Commerce Analytics | UAS Machine Learning
            | Dataset: UCI Online Retail
        </div>
    """, unsafe_allow_html=True)

# =====================================
# NAVIGASI APLIKASI
# =====================================

landing = st.Page(
    landing_page,
    title="Home",
    icon="🏡",
    default=True
)

dashboard_page = st.Page(
    dashboard,
    title="Dashboard",
    icon="🏠",
    default=False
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
            landing,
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
