
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# =====================================
# 1. KONFIGURASI HALAMAN
# =====================================

st.set_page_config(
    page_title="FishFresh - Deteksi Kesegaran Ikan",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================
# 2. CSS WEBSITE
# =====================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #F3F8F7;
}

/* Area konten */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Semua tulisan */
html, body, [class*="css"],
.stApp, p, label, h1, h2, h3, h4 {
    color: #173B36 !important;
}

/* Header */
.hero {
    background: linear-gradient(135deg, #075E54, #11998E);
    padding: 38px 25px;
    border-radius: 22px;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    color: #E5FFFA !important;
    font-size: 17px;
}

/* Kartu */
.info-card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #DCEAE6;
    margin-bottom: 18px;
}

/* Tombol */
.stButton > button {
    background-color: #087E70 !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 48px;
    font-weight: bold !important;
    width: 100%;
}

.stButton > button:hover {
    background-color: #065F55 !important;
    color: white !important;
}

/* Hasil deteksi */
.result-card {
    background: white;
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    border: 2px solid #DCEAE6;
    margin-top: 15px;
}

.result-card h2 {
    font-size: 29px;
    margin: 10px 0;
}

.result-card p {
    font-size: 17px;
}

/* Upload */
[data-testid="stFileUploader"] {
    background: white;
    padding: 15px;
    border-radius: 14px;
}

/* Footer */
.footer {
    text-align: center;
    color: #58716C !important;
    padding: 20px;
    font-size: 14px;
}

/* Tampilan HP */
@media (max-width: 640px) {
    .hero {
        padding: 25px 15px;
    }

    .hero h1 {
        font-size: 30px;
    }

    .hero p {
        font-size: 14px;
    }

    .block-container {
        padding: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. MEMUAT MODEL CNN
# =====================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/model_ikan_tongkol.keras"
    )


# =====================================
# 4. HEADER WEBSITE
# =====================================

st.markdown("""
<div class="hero">
    <h1>🐟 FishFresh</h1>
    <p>Sistem Deteksi Kesegaran Ikan Tongkol</p>
    <p>Berbasis Deep Learning CNN - MobileNetV2</p>
</div>
""", unsafe_allow_html=True)


# =====================================
# 5. INFORMASI WEBSITE
# =====================================

st.markdown("""
<div class="info-card">
    <h3>Selamat Datang di FishFresh!</h3>
    <p>
    FishFresh merupakan aplikasi klasifikasi citra
    untuk membantu mengidentifikasi kesegaran ikan tongkol
    melalui gambar.
    </p>
    <p>
    Silakan unggah foto ikan untuk memulai proses deteksi.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================
# 6. UPLOAD GAMBAR
# =====================================

st.subheader("📸 Upload Foto Ikan Tongkol")

uploaded_file = st.file_uploader(
    "Pilih gambar dari perangkat kamu",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# 7. PROSES DETEKSI
# =====================================

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            img,
            caption="Foto ikan yang diunggah",
            use_container_width=True
        )

    with col2:
        st.markdown("### Hasil Analisis")
        st.write("Tekan tombol di bawah untuk memulai deteksi.")

        if st.button("🔍 DETEKSI KESEGARAN IKAN"):

            try:
                with st.spinner("Sedang menganalisis gambar..."):

                    # Memproses gambar
                    img_resize = img.resize((224, 224))

                    img_array = np.array(
                        img_resize,
                        dtype=np.float32
                    )

                    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
                        img_array
                    )

                    img_array = np.expand_dims(
                        img_array,
                        axis=0
                    )

                    # Memuat model dan prediksi
                    model = load_model()

                    prediction = float(
                        model.predict(img_array, verbose=0)[0][0]
                    )

                    # Kelas 0 = Segar
                    # Kelas 1 = Tidak segar
                    if prediction >= 0.5:
                        hasil = "TIDAK SEGAR"
                        confidence = prediction * 100
                        warna = "#FCE8E6"
                        warna_teks = "#B42318"
                        keterangan = "Ikan diprediksi termasuk kategori tidak segar."
                    else:
                        hasil = "SEGAR"
                        confidence = (1 - prediction) * 100
                        warna = "#E5F5EC"
                        warna_teks = "#137547"
                        keterangan = "Ikan diprediksi termasuk kategori segar."

                # Menampilkan hasil
                st.markdown(f"""
                <div class="result-card"
                     style="background-color:{warna};">
                    <p style="color:{warna_teks};">
                        HASIL DETEKSI
                    </p>
                    <h2 style="color:{warna_teks};">
                        {hasil}
                    </h2>
                    <h3 style="color:{warna_teks};">
                        {confidence:.2f}%
                    </h3>
                    <p style="color:{warna_teks};">
                        Tingkat keyakinan prediksi
                    </p>
                    <p style="color:{warna_teks};">
                        {keterangan}
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.caption(
                    "Hasil merupakan prediksi model berdasarkan gambar yang diunggah."
                )

            except Exception as e:
                st.error(f"Terjadi kesalahan saat deteksi: {e}")


# =====================================
# 8. FOOTER
# =====================================

st.markdown("""
<div class="footer">
    <hr>
    <b>FishFresh</b><br>
    Proyek Tugas Besar Pengolahan Citra<br>
    Klasifikasi Kesegaran Ikan Tongkol Menggunakan CNN MobileNetV2
</div>
""", unsafe_allow_html=True)
