
import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==============================
# LOKASI FILE
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================
# PENGATURAN HALAMAN
# ==============================
st.set_page_config(
    page_title="FishFresh - Deteksi Kesegaran Ikan",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==============================
# DESAIN WEBSITE
# ==============================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eaf4ff, #d5e9ff);
    color: #102f50;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

.stApp, .stMarkdown, p, label {
    color: #173b60;
}

h1, h2, h3 {
    color: #073763 !important;
    font-weight: 800 !important;
}

.hero {
    background: linear-gradient(120deg, #063b70, #0878bd);
    padding: 38px 25px;
    border-radius: 22px;
    text-align: center;
    color: white !important;
    box-shadow: 0 8px 22px rgba(0, 50, 100, 0.20);
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 42px !important;
    margin-bottom: 10px;
}

.hero p {
    color: #ffffff !important;
    font-size: 17px;
    font-weight: 600;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 2px solid #b5d9f5;
    box-shadow: 0 4px 12px rgba(0, 50, 100, 0.08);
    margin-bottom: 18px;
}

.info-card h3 {
    color: #07528a !important;
}

.info-card p {
    color: #234765 !important;
    font-size: 16px;
    font-weight: 500;
}

.result-card {
    background: #ffffff;
    border: 3px solid #1685c5;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    box-shadow: 0 5px 16px rgba(0, 60, 120, 0.12);
    margin-top: 20px;
}

.result-card h2 {
    color: #073763 !important;
}

.result-card p {
    color: #234765 !important;
    font-size: 17px;
    font-weight: 700;
}

[data-testid="stFileUploader"] {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 2px dashed #1685c5;
}

[data-testid="stFileUploader"] * {
    color: #123d62 !important;
    font-weight: 600 !important;
}

.stButton button {
    background: #0869a8;
    color: white !important;
    border-radius: 10px;
    border: none;
    font-weight: 700;
}

.member-card {
    background: white;
    border: 2px solid #b5d9f5;
    border-radius: 16px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 4px 12px rgba(0, 50, 100, 0.08);
}

.member-card h4 {
    color: #07528a !important;
    font-size: 17px;
    margin-bottom: 8px;
}

.member-card p {
    color: #234765 !important;
    font-weight: 700;
    font-size: 14px;
}

.footer {
    background: #063b70;
    color: white !important;
    padding: 18px;
    border-radius: 14px;
    text-align: center;
    margin-top: 35px;
    font-weight: 600;
}

.footer p {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# HEADER
# ==============================
st.markdown("""
<div class="hero">
    <h1>🐟 FishFresh</h1>
    <p>Sistem Deteksi Kesegaran Ikan Tongkol Berbasis Deep Learning</p>
    <p>Kenali kualitas ikan dengan mudah, cepat, dan praktis.</p>
</div>
""", unsafe_allow_html=True)

# ==============================
# INFORMASI
# ==============================
st.markdown("""
<div class="info-card">
    <h3>🌊 Tentang FishFresh</h3>
    <p>
        FishFresh merupakan aplikasi berbasis kecerdasan buatan
        yang digunakan untuk mendeteksi tingkat kesegaran ikan tongkol
        melalui gambar. Sistem ini menggunakan metode Convolutional
        Neural Network (CNN) dengan arsitektur MobileNetV2.
    </p>
</div>
""", unsafe_allow_html=True)

# ==============================
# MODEL
# ==============================
@st.cache_resource
def load_model():
    model_path = os.path.join(
        BASE_DIR,
        "model",
        "model_ikan_tongkol_baru.keras"
    )
    return tf.keras.models.load_model(model_path)

# ==============================
# UPLOAD GAMBAR
# ==============================
st.markdown("## 📸 Deteksi Kesegaran Ikan")

st.markdown("""
<div class="info-card">
    <p>Silakan unggah foto ikan tongkol untuk mengetahui tingkat kesegarannya.</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Pilih gambar ikan tongkol",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🖼️ Gambar yang Diunggah")
        st.image(img, use_container_width=True)

    with col2:
        st.markdown("### 🔍 Hasil Deteksi")

        img_resize = img.resize((224, 224))
        img_array = np.array(img_resize, dtype=np.float32)

        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_array
        )

        img_array = np.expand_dims(img_array, axis=0)

        model = load_model()
        prediction = float(
            model.predict(img_array, verbose=0)[0][0]
        )

        if prediction >= 0.5:
            hasil = "TIDAK SEGAR"
            confidence = prediction * 100
            warna = "#c62828"
            keterangan = "Ikan terdeteksi dalam kondisi tidak segar."
        else:
            hasil = "SEGAR"
            confidence = (1 - prediction) * 100
            warna = "#087a45"
            keterangan = "Ikan terdeteksi dalam kondisi segar."

        st.markdown(f"""
        <div class="result-card">
            <h2>Hasil Klasifikasi</h2>
            <h1 style="color:{warna} !important; font-size:35px;">
                {hasil}
            </h1>
            <p>Tingkat Keyakinan: {confidence:.2f}%</p>
            <p>{keterangan}</p>
        </div>
        """, unsafe_allow_html=True)

# ==============================
# KEUNGGULAN
# ==============================
st.markdown("---")
st.markdown("## ✨ Keunggulan FishFresh")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>⚡ Cepat</h3>
        <p>Proses deteksi dilakukan secara otomatis.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 AI CNN</h3>
        <p>Menggunakan arsitektur MobileNetV2.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>🐟 Praktis</h3>
        <p>Cukup unggah gambar untuk mendapatkan hasil.</p>
    </div>
    """, unsafe_allow_html=True)

# ==============================
# ANGGOTA KELOMPOK
# ==============================
st.markdown("---")
st.markdown("## 👩🏻‍💻 Anggota Kelompok")
st.markdown("### Tim Pengembang FishFresh")

team = [
    {
        "nama": "Putri Balqis Nazarra",
        "nim": "23105111073",
        "foto": "putri.png"
    },
    {
        "nama": "Nadia Azzahra",
        "nim": "23105111087",
        "foto": "nadia.png"
    },
    {
        "nama": "Khairatul Atia",
        "nim": "23105111005",
        "foto": "khairatul.png"
    }
]

cols = st.columns(3)

for col, anggota in zip(cols, team):
    with col:
        with st.container(border=True):

            foto_path = os.path.join(
                BASE_DIR,
                anggota["foto"]
            )

            if os.path.exists(foto_path):
                st.image(foto_path, width=150)
            else:
                st.warning(
                    f"Foto {anggota['nama']} tidak ditemukan."
                )

            st.markdown(
                f"<h4 style='color:#07528a;text-align:center;'>"
                f"{anggota['nama']}</h4>",
                unsafe_allow_html=True
            )

            st.markdown(
                f"<p style='color:#234765;text-align:center;"
                f"font-weight:bold;'>NIM: {anggota['nim']}</p>",
                unsafe_allow_html=True
            )

# ==============================
# FOOTER
# ==============================
st.markdown("""
<div class="footer">
    <p>🐟 FishFresh | Sistem Deteksi Kesegaran Ikan Tongkol</p>
    <p>Teknik Informatika - Universitas Jabal Ghafur</p>
</div>
""", unsafe_allow_html=True)
