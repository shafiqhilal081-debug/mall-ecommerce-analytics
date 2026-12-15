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
        "data/linear_regression_final.pkl"
    )

    random_forest_model = joblib.load(
        "data/random_forest_final.pkl"
    )

    return linear_model, random_forest_model


linear_model, random_forest_model = load_models()



linear_model, random_forest_model = load_models()


# =====================================
# KOMPONEN IKON SVG
# =====================================

ICONS = {
    "home": '<path d="m3 10 9-7 9 7"/><path d="M5 9v12h14V9"/><path d="M9 21v-8h6v8"/>',
    "dashboard": '<rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="5" rx="1"/><rect x="13" y="10" width="8" height="11" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m7 14 4-4 4 3 6-7"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a15 15 0 0 1 0 18M12 3a15 15 0 0 0 0 18"/>',
    "package": '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 8 9 5 9-5M3 8v9l9 5 9-5V8M12 13v9"/>',
    "brain": '<path d="M12 18V5"/><path d="M9 5a3 3 0 0 0-6 1 3 3 0 0 0 1 5 3 3 0 0 0 2 6 3 3 0 0 0 3 3"/><path d="M15 5a3 3 0 0 1 6 1 3 3 0 0 1-1 5 3 3 0 0 1-2 6 3 3 0 0 1-3 3"/>',
    "evaluation": '<path d="M4 19V5M4 19h17"/><rect x="7" y="12" width="3" height="5"/><rect x="13" y="8" width="3" height="9"/><path d="m7 9 4-3 4 1 5-4"/>',
    "filter": '<path d="M4 7h16M7 12h10m-7 5h4"/><circle cx="8" cy="7" r="2"/><circle cx="15" cy="12" r="2"/>',
    "forecast": '<path d="M3 17 9 11l4 4 8-9"/><path d="M15 6h6v6"/>',
    "trophy": '<path d="M8 21h8m-4-4v4M7 4h10v5a5 5 0 0 1-10 0V4Z"/><path d="M7 6H4v2a4 4 0 0 0 4 4m9-6h3v2a4 4 0 0 1-4 4"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>'
}


def svg_icon(name, size=22):
    path = ICONS.get(name, ICONS["info"])

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg"
         width="{size}" height="{size}"
         viewBox="0 0 24 24"
         fill="none"
         stroke="#52677D"
         stroke-width="1.6"
         stroke-linecap="round"
         stroke-linejoin="round"
         style="display:inline-block;vertical-align:middle;margin-right:9px;">
        {path}
    </svg>
    """


def section_title(icon_name, title):
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;
                    gap:2px;font-size:23px;font-weight:650;
                    color:#172554;margin:12px 0 16px;">
            {svg_icon(icon_name, 25)}
            <span>{title}</span>
        </div>
        """,
        unsafe_allow_html=True
    )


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

    # Menentukan model berdasarkan pilihan pengguna
    if model_choice == "Linear Regression":
        selected_model = linear_model
    else:
        selected_model = random_forest_model

    st.success(
        f"Model aktif: {model_choice}"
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
    historical = daily.sort_values(
        "Date"
    ).reset_index(drop=True)

    if len(historical) < 7:
        st.error(
            "Data historis minimal harus memiliki 7 hari "
            "untuk melakukan prediksi."
        )
        return

    # Menentukan tanggal prediksi
    next_date = (
        historical["Date"].iloc[-1]
        + pd.Timedelta(days=1)
    )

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

    # Menjalankan model yang dipilih saja
    prediction = selected_model.predict(
        next_features
    )[0]

    st.divider()

    st.subheader("📊 Hasil Prediksi Pendapatan")

    st.metric(
        label=f"Prediksi {model_choice}",
        value=f"GBP {prediction:,.2f}"
    )

    st.success(
        f"Berdasarkan model {model_choice}, "
        f"estimasi pendapatan pada "
        f"{next_date.strftime('%d %B %Y')} "
        f"adalah GBP {prediction:,.2f}."
    )

    st.caption(
        "Hasil merupakan estimasi pendapatan harian "
        "berdasarkan data historis."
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
    display: flex;
    align-items: center;
    justify-content: flex-start;
    width: 40px;
    height: 40px;
    margin-bottom: 18px;
    color: #52677D;
    font-size: 32px;
    font-weight: 400;
}


.feature-icon {
    display: flex;
    align-items: center;
    justify-content: flex-start;
    width: 40px;
    height: 40px;
    margin-bottom: 18px;
    color: #52677D;
    font-size: 32px;
    font-weight: 400;
    line-height: 1;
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
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <h3>Sales Analysis</h3>
            <p>Understand sales performance, discover product trends,
            and explore business growth through historical data.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <h3>Machine Learning</h3>
            <p>Explore revenue estimates powered by Linear Regression
            and Random Forest models.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <h3>Model Evaluation</h3>
            <p>Measure model performance and compare prediction
            accuracy through reliable evaluation metrics.</p>
        </div>
        """, unsafe_allow_html=True)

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




# =====================================
# IDENTITAS KELOMPOK
# =====================================

with st.sidebar:
    st.markdown(
        """
        <style>
        .team-identity {
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(128, 128, 128, 0.35);
            color: inherit;
        }

        .team-label {
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            margin-bottom: 0.65rem;
        }

        .team-campus {
            display: grid;
            grid-template-columns: 0.78fr 1.08fr 1.25fr;
            align-items: center;
            text-align: center;
            padding: 0.5rem 0;
            margin-bottom: 0.55rem;
            border-top: 1px solid rgba(128, 128, 128, 0.35);
            border-bottom: 1px solid rgba(128, 128, 128, 0.35);
            font-size: 0.62rem;
            line-height: 1.35;
            opacity: 0.82;
        }

        .team-member {
            display: grid;
            grid-template-columns: minmax(0, 1fr) auto;
            align-items: center;
            font-size: 0.68rem;
            line-height: 1.45;
            margin-bottom: 0.5rem;
            opacity: 0.9;
        }

        .team-campus span + span,
        .team-member span + span {
            border-left: 1px solid rgba(128, 128, 128, 0.45);
            padding-left: 0.35rem;
            margin-left: 0.35rem;
        }

        .team-campus span {
            overflow-wrap: anywhere;
        }

        .team-member span:first-child {
            text-align: left;
            overflow-wrap: anywhere;
        }

        .team-member span:last-child {
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }
        </style>

        <div class="team-identity">
            <div class="team-label">KELOMPOK 8</div>

            <div class="team-campus">
                <span>05TPLE012</span>
                <span>Teknik Informatika</span>
                <span>Universitas Pamulang</span>
            </div>

            <div class="team-member">
                <span>Muhamad Rafli Agustian</span>
                <span>241011402238</span>
            </div>

            <div class="team-member">
                <span>Shafiq Hilal Mustofa</span>
                <span>241011402965</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

navigation.run()
