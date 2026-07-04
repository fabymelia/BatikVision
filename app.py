import streamlit as st
import numpy as np
import pandas as pd
import datetime
import time
import os
import base64
import requests
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from fpdf import FPDF

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="BatikVision — Klasifikasi Motif Batik",
    page_icon="🪡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# CUSTOM CSS — BATIK NUSANTARA AESTHETIC
# =========================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;0,700;1,400&family=Lato:wght@300;400;700&family=IM+Fell+English:ital@0;1&display=swap');

:root {
    --cream:    #F5EDD9;
    --parchment:#EDE0C4;
    --gold:     #C9933A;
    --gold-lt:  #E4B96A;
    --terra:    #8B3A2A;
    --terra-dk: #5C2218;
    --ink:      #2C1A0E;
    --sage:     #5A6B4D;
    --indigo:   #2B3A5E;
    --muted:    #7A6652;
    --border:   rgba(201,147,58,0.35);
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--cream) !important;
    font-family: 'Lato', sans-serif;
    color: var(--ink);
}

[data-testid="block-container"] {
    padding-top: 0 !important;
    padding-bottom: 2rem;
}

.batik-header {
    background: linear-gradient(135deg, var(--terra-dk) 0%, var(--terra) 50%, #A0402E 100%);
    padding: 2.5rem 3rem 2rem 3rem;
    margin: -1rem -1rem 2rem -1rem;
    border-bottom: 4px solid var(--gold);
    position: relative;
    overflow: hidden;
}

.batik-header::before {
    content: "❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋";
    position: absolute;
    top: 0.4rem;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 0.7rem;
    color: rgba(228,185,106,0.6);
    letter-spacing: 0.12em;
}

.batik-header::after {
    content: "❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋ ◈ ❋";
    position: absolute;
    bottom: 0.6rem;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 0.7rem;
    color: rgba(228,185,106,0.6);
    letter-spacing: 0.12em;
}

.header-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: var(--gold-lt);
    letter-spacing: 0.04em;
    margin: 0;
    text-shadow: 0 2px 8px rgba(0,0,0,0.4);
    text-align: center;
}

.header-sub {
    font-family: 'IM Fell English', Georgia, serif;
    font-size: 1rem;
    font-style: italic;
    color: rgba(245,237,217,0.8);
    text-align: center;
    margin-top: 0.4rem;
    letter-spacing: 0.06em;
}

.header-badge {
    display: inline-block;
    background: rgba(201,147,58,0.25);
    border: 1px solid var(--gold);
    color: var(--gold-lt);
    font-family: 'Lato', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    padding: 0.2rem 0.8rem;
    border-radius: 2px;
    text-transform: uppercase;
    margin-top: 0.6rem;
}

.section-label {
    font-family: 'Lato', sans-serif;
    font-weight: 700;
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--terra);
    margin-bottom: 0.25rem;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--terra-dk);
    margin-bottom: 0.15rem;
}

.ornamental-divider {
    text-align: center;
    color: var(--gold);
    font-size: 0.9rem;
    letter-spacing: 0.3em;
    margin: 1.5rem 0;
    opacity: 0.7;
}

.batik-card {
    background: #FFFAF0;
    border: 1px solid var(--border);
    border-top: 3px solid var(--gold);
    border-radius: 4px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 2px 4px 16px rgba(44,26,14,0.08);
}

.result-card {
    background: linear-gradient(135deg, #FFF8EE, #FFF3E0);
    border: 1px solid var(--gold);
    border-left: 5px solid var(--terra);
    border-radius: 4px;
    padding: 1.5rem;
    box-shadow: 0 4px 20px rgba(139,58,42,0.15);
}

/* Card khusus untuk "tidak terdeteksi" */
.undetected-card {
    background: linear-gradient(135deg, #F9F4EE, #F2EAE0);
    border: 1px solid rgba(122,102,82,0.4);
    border-left: 5px solid #7A6652;
    border-radius: 4px;
    padding: 1.5rem;
    box-shadow: 0 4px 20px rgba(44,26,14,0.1);
}

.result-label {
    font-family: 'Lato', sans-serif;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--muted);
    font-weight: 700;
    margin-bottom: 0.2rem;
}

.result-motif {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--terra-dk);
    line-height: 1.2;
    margin-bottom: 0.5rem;
}

.confidence-bar-bg {
    background: var(--parchment);
    height: 8px;
    border-radius: 4px;
    overflow: hidden;
    border: 1px solid rgba(201,147,58,0.3);
    margin: 0.5rem 0;
}

.confidence-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, var(--terra), var(--gold));
    transition: width 0.8s ease;
}

.confidence-pct {
    font-family: 'Playfair Display', serif;
    font-size: 1.4rem;
    font-weight: 600;
    color: var(--terra);
}

.motif-tag {
    display: inline-block;
    background: var(--parchment);
    border: 1px solid var(--gold);
    color: var(--terra-dk);
    font-family: 'Lato', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    padding: 0.2rem 0.7rem;
    border-radius: 2px;
    margin-right: 0.4rem;
    margin-bottom: 0.4rem;
}

[data-testid="stFileUploader"] {
    background: #FFFAF0 !important;
    border: 2px dashed var(--gold) !important;
    border-radius: 6px !important;
    padding: 1rem !important;
}

[data-testid="stFileUploader"] label {
    color: var(--terra-dk) !important;
    font-family: 'Lato', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em;
}

.stButton > button {
    background: var(--terra) !important;
    color: var(--cream) !important;
    font-family: 'Lato', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    font-size: 0.75rem !important;
    border: none !important;
    border-radius: 3px !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(139,58,42,0.3) !important;
}

.stButton > button:hover {
    background: var(--terra-dk) !important;
    box-shadow: 0 4px 14px rgba(139,58,42,0.45) !important;
    transform: translateY(-1px) !important;
}

.stDownloadButton > button {
    background: var(--sage) !important;
    color: var(--cream) !important;
    font-family: 'Lato', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    font-size: 0.72rem !important;
    border: none !important;
    border-radius: 3px !important;
}

.stDownloadButton > button:hover {
    background: #445239 !important;
    transform: translateY(-1px) !important;
}

/* Tombol hapus history — samakan ukuran dengan tombol unduh */
.st-key-hapus_history_btn .stButton > button {
    background: var(--terra-dk) !important;
    color: var(--cream) !important;
    font-family: 'Lato', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    font-size: 0.72rem !important;
    border: none !important;
    border-radius: 3px !important;
    padding: 0.5rem 1rem !important;
    box-shadow: 0 2px 8px rgba(139,58,42,0.3) !important;
}

/* Tombol konfirmasi Ya/Batal — dibuat lebih kecil */
.st-key-confirm_delete_box .stButton > button {
    font-size: 0.65rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    padding: 0.3rem 0.6rem !important;
    border-radius: 3px !important;
    text-transform: uppercase !important;
    box-shadow: none !important;
}

/* Tombol kecil "Lihat Contoh" di kartu ensiklopedia */
[class*="st-key-contoh_btn_"] .stButton > button {
    background: transparent !important;
    color: var(--terra) !important;
    border: 1px solid var(--gold) !important;
    font-size: 0.62rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    padding: 0.3rem 0.7rem !important;
    border-radius: 3px !important;
    box-shadow: none !important;
    margin-top: 0.7rem !important;
}

[class*="st-key-contoh_btn_"] .stButton > button:hover {
    background: var(--gold) !important;
    color: #FFFAF0 !important;
    transform: none !important;
}

.contoh-gallery-caption {
    font-family: 'Lato', sans-serif;
    font-size: 0.68rem;
    color: var(--muted);
    text-align: center;
    margin-top: 0.2rem;
}

.confirm-delete-text {
    font-family: 'Lato', sans-serif;
    font-size: 0.75rem;
    color: #5C2218;
    background: #FFF5EC;
    border-left: 3px solid var(--terra);
    border-radius: 0 4px 4px 0;
    padding: 0.5rem 0.7rem;
    margin-bottom: 0.5rem;
    line-height: 1.5;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
}

[data-testid="metric-container"] {
    background: #FFFAF0;
    border: 1px solid var(--border);
    border-top: 3px solid var(--gold);
    border-radius: 4px;
    padding: 0.8rem 1rem;
}

[data-testid="stMetricLabel"] {
    font-family: 'Lato', sans-serif;
    font-size: 0.62rem !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted) !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.6rem !important;
    color: var(--terra-dk) !important;
}

[data-testid="stSidebar"] {
    background: var(--terra-dk) !important;
}

[data-testid="stAlert"] {
    border-radius: 4px !important;
    border-left: 4px solid var(--terra) !important;
    background: #FFF5EC !important;
    color: var(--ink) !important;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--cream); }
::-webkit-scrollbar-thumb { background: var(--gold); border-radius: 3px; }

.batik-footer {
    text-align: center;
    padding: 1.5rem;
    color: var(--muted);
    font-family: 'IM Fell English', serif;
    font-style: italic;
    font-size: 0.85rem;
    border-top: 1px solid var(--border);
    margin-top: 2rem;
}

.motif-desc {
    background: var(--parchment);
    border-left: 3px solid var(--gold);
    padding: 0.8rem 1rem;
    border-radius: 0 4px 4px 0;
    font-family: 'Lato', sans-serif;
    font-size: 0.82rem;
    color: var(--ink);
    line-height: 1.6;
    margin-top: 0.8rem;
}

.motif-origin {
    font-family: 'IM Fell English', serif;
    font-style: italic;
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.3rem;
}

.processing-box {
    background: #FFFAF0;
    border: 1px solid var(--gold);
    border-radius: 6px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 4px 24px rgba(139,58,42,0.15);
}

.processing-text {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: var(--terra-dk);
    margin-bottom: 0.5rem;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# =========================
# KONSTANTA
# =========================
CONFIDENCE_THRESHOLD = 0.95  # 95% — ketat, hanya batik Bali/Kawung/Megamendung yang sangat jelas

# Folder berisi contoh gambar batik untuk ensiklopedia.
# Struktur yang diharapkan (sesuaikan dengan folder di VSCode Anda):
#   contoh_batik/
#     ├── Batik_Bali/         -> berisi beberapa file .jpg/.png contoh batik Bali
#     ├── Batik_Kawung/       -> berisi beberapa file .jpg/.png contoh batik Kawung
#     └── Batik_Megamendung/  -> berisi beberapa file .jpg/.png contoh batik Megamendung
CONTOH_BATIK_DIR = "contoh_batik"
MAX_CONTOH_PER_MOTIF = 6

# =========================
# VALIDASI LOKAL — MobileNetV2
# Mendeteksi apakah gambar adalah kain/tekstil batik
# tanpa memerlukan API eksternal
# =========================
@st.cache_resource
def load_mobilenet():
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
    mobilenet = MobileNetV2(weights='imagenet', include_top=True)
    return mobilenet

# Label ImageNet yang berkaitan dengan kain/tekstil/batik
TEXTILE_LABELS = {
    'velvet', 'wool', 'silk', 'linen', 'jersey',
    'bath_towel', 'hand_blower', 'stretcher', 'quilt',
    'wool', 'sewing_machine', 'web_site', 'shower_curtain',
    'prayer_rug', 'rug', 'kimono', 'academic_gown',
    'abaya', 'sarong', 'neck_brace', 'bolo_tie',
    'bandana', 'bow_tie', 'pajama', 'miniskirt',
    'gown', 'academic_gown', 'vestment', 'cloak',
    'feather_boa', 'fur_coat', 'trench_coat', 'lab_coat',
    'jean', 'cardigan', 'poncho', 'stole',
}

# Label yang jelas BUKAN batik
NON_BATIK_LABELS = {
    'goldfish', 'fish', 'shark', 'ray', 'stingray',
    'cock', 'hen', 'ostrich', 'flamingo', 'heron',
    'cat', 'dog', 'lion', 'tiger', 'bear', 'wolf',
    'elephant', 'horse', 'cow', 'pig', 'sheep',
    'person', 'face', 'man', 'woman', 'baby',
    'car', 'truck', 'bus', 'motorcycle', 'bicycle',
    'airplane', 'ship', 'train',
    'food', 'pizza', 'burger', 'cake', 'fruit',
    'tree', 'flower', 'grass', 'mountain', 'beach',
    'tench', 'nematode', 'coral_reef', 'sea_anemone',
    'rock_beauty', 'anemone_fish', 'lionfish',
    'puffer', 'eel', 'coho', 'sturgeon',
}

def validate_batik_local(image_bytes: bytes) -> dict:
    """
    Validasi gambar menggunakan MobileNetV2 lokal.
    Mendeteksi apakah gambar berpotensi berisi kain batik.
    """
    try:
        import numpy as np
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
        from PIL import Image
        import io

        mobilenet = load_mobilenet()

        # Load dan preprocess gambar
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Prediksi dengan MobileNet
        preds = mobilenet.predict(img_array, verbose=0)
        decoded = decode_predictions(preds, top=5)[0]

        top_labels = [label for (_, label, _) in decoded]
        top_scores = {label: float(score) for (_, label, score) in decoded}

        # Cek apakah ada label yang jelas bukan batik
        for label in top_labels:
            if label in NON_BATIK_LABELS:
                return {
                    "valid": False,
                    "motif": None,
                    "alasan": f"Gambar terdeteksi sebagai '{label.replace('_', ' ')}', bukan kain batik."
                }

        # Cek skor kepercayaan — jika top prediction sangat yakin bukan tekstil
        top_label = top_labels[0]
        top_score = top_scores[top_label]

        # Jika prediksi teratas bukan kategori tekstil dengan confidence tinggi
        is_textile = any(label in TEXTILE_LABELS for label in top_labels)

        if not is_textile and top_score > 0.6:
            return {
                "valid": False,
                "motif": None,
                "alasan": f"Gambar terdeteksi sebagai '{top_label.replace('_', ' ')}' (bukan kain batik)."
            }

        # Lolos validasi — kemungkinan kain/tekstil
        return {
            "valid": True,
            "motif": None,
            "alasan": f"Gambar kemungkinan berisi kain batik (terdeteksi: {top_label.replace('_', ' ')})."
        }

    except Exception as e:
        # Jika validasi gagal, tolak gambar untuk keamanan
        return {
            "valid": False,
            "motif": None,
            "alasan": f"Validasi gagal. Pastikan gambar adalah foto kain batik yang jelas. ({e})"
        }

# =========================
# MOTIF KNOWLEDGE BASE
# =========================
MOTIF_INFO = {
    'Batik_Bali': {
        'label': 'Batik Bali',
        'origin': 'Pulau Bali, Indonesia',
        'description': 'Batik Bali menggabungkan motif tradisional Hindu-Bali dengan pengaruh budaya lokal yang dinamis. Ciri khasnya adalah perpaduan corak padat, warna-warna cerah, serta elemen flora dan fauna khas Bali seperti bunga jepun dan burung garuda.',
        'color': '#8B3A2A',
        'emoji': '🌺'
    },
    'Batik_Kawung': {
        'label': 'Batik Kawung',
        'origin': 'Jawa Tengah — Keraton Yogyakarta',
        'description': 'Batik Kawung adalah salah satu motif batik tertua di Jawa, dikenal melalui pola geometris lingkaran elips yang tersusun simetris menyerupai buah kolang-kaling. Motif ini melambangkan kesucian, keadilan, dan pengendalian diri; dulunya hanya boleh dikenakan bangsawan keraton.',
        'color': '#2B3A5E',
        'emoji': '◎'
    },
    'Batik_Megamendung': {
        'label': 'Batik Megamendung',
        'origin': 'Cirebon, Jawa Barat',
        'description': 'Batik Megamendung adalah ikon batik pesisir Cirebon, dengan motif awan bergradasi warna biru berlapis yang mengalir elegan. Terinspirasi seni Tiongkok, motif ini melambangkan ketenangan, kemewahan, dan kebebasan jiwa seperti awan di langit.',
        'color': '#1E3A5A',
        'emoji': '☁'
    }
}

# =========================
# HEADER
# =========================
st.markdown("""
<div class="batik-header">
    <div class="header-title">🪡 BatikVision</div>
    <div class="header-sub">Sistem Klasifikasi Motif Batik Nusantara Berbasis CNN VGG16</div>
    <div style="text-align:center; margin-top:0.6rem;">
        <span class="header-badge">Transfer Learning · Deep Learning · Computer Vision</span>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_batik_model():
    return load_model("vgg16_batik.h5", compile=False)

try:
    model = load_batik_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.warning(f"⚠ Model tidak ditemukan. Pastikan file `vgg16_batik.h5` tersedia. ({e})")

class_names = ['Batik_Bali', 'Batik_Kawung', 'Batik_Megamendung']

# =========================
# HISTORY FILE
# =========================
HISTORY_FILE = "history.csv"

if os.path.exists(HISTORY_FILE):
    df_history = pd.read_csv(HISTORY_FILE)
else:
    df_history = pd.DataFrame(columns=["waktu", "label", "confidence"])

# =========================
# LAYOUT — TWO COLUMN
# =========================
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<p class="section-label">Analisis Citra</p><p class="section-title">Unggah Foto Batik</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="motif-desc">
        Unggah foto motif batik dalam format <strong>JPG, PNG, atau JPEG</strong>.
        Sistem akan mengklasifikasikan motif ke dalam salah satu dari tiga kategori:
        <strong>Batik Bali</strong>, <strong>Batik Kawung</strong>, atau <strong>Batik Megamendung</strong>.
        <br><br>
        <span style="color:#7A6652; font-style:italic; font-size:0.78rem;">
            ⚠ Sistem hanya mengenali ketiga motif batik di atas. Gambar selain ketiga motif tersebut
            akan ditolak secara otomatis.
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Pilih gambar batik",
        type=["jpg", "png", "jpeg"],
        help="Unggah foto batik yang ingin diklasifikasikan"
    )

with col_result:
    st.markdown('<p class="section-label">Hasil Prediksi</p><p class="section-title">Identifikasi Motif</p>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown("""
        <div class="batik-card" style="text-align:center; padding:2.5rem 1.5rem; color:#7A6652;">
            <div style="font-size:3rem; margin-bottom:0.5rem;">🪡</div>
            <div style="font-family:'Playfair Display',serif; font-size:1rem; color:#5C2218; margin-bottom:0.3rem;">Belum Ada Gambar</div>
            <div style="font-size:0.8rem; font-style:italic;">Unggah foto batik untuk memulai klasifikasi</div>
        </div>
        """, unsafe_allow_html=True)

# =========================
# PREDICTION LOGIC
# =========================
if uploaded_file is not None and model_loaded:

    # Load untuk tampilan UI
    img_display = image.load_img(uploaded_file, target_size=(224, 224))

    # Preprocessing sesuai training di Colab:
    # flow_from_directory default membaca gambar sebagai RGB (3 channel),
    # termasuk gambar grayscale — sehingga preprocessing di sini juga cukup RGB.
    img_input = image.load_img(uploaded_file, target_size=(224, 224), color_mode="rgb")
    img_array = image.img_to_array(img_input)                     # (224,224,3)
    img_array_input = np.expand_dims(img_array, axis=0) / 255.0  # rescale 1./255

    # Tampilkan gambar di kolom kiri
    with col_upload:
        st.image(img_display, caption="Gambar yang diunggah", use_container_width=True)

    confidence = None  # inisialisasi agar tidak NameError di luar blok prediksi

    with col_result:
        placeholder = st.empty()

        # ── TAHAP 1: VALIDASI LOKAL (MobileNetV2) ───────────────────────
        placeholder.markdown("""
        <div class="processing-box">
            <div style="font-size:2rem; margin-bottom:0.5rem;">🔍</div>
            <div class="processing-text">Memvalidasi jenis motif batik...</div>
            <div style="font-family:'Lato',sans-serif; font-size:0.8rem; color:#7A6652; font-style:italic;">
                Sistem sedang menganalisis gambar
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file.seek(0)
        image_bytes = uploaded_file.read()
        validation  = validate_batik_local(image_bytes)
        placeholder.empty()

        if not validation.get("valid", True):
            # ── DITOLAK OLEH CLAUDE VISION ────────────────────────────────
            st.markdown(f"""
            <div class="undetected-card">
                <div class="result-label">Status Validasi</div>
                <div style="font-family:'Playfair Display',serif; font-size:1.8rem; font-weight:700;
                            color:#7A6652; line-height:1.2; margin-bottom:0.6rem;">
                    ⚠ Gambar Tidak Valid
                </div>
                <div style="font-family:'Lato',sans-serif; font-size:0.85rem; color:#5C2218;
                            line-height:1.65; margin-bottom:1rem;">
                    Gambar yang diunggah <strong>bukan merupakan</strong> Batik Bali,
                    Batik Kawung, maupun Batik Megamendung.<br><br>
                    <em>{validation.get('alasan', '')}</em>
                </div>
                <div style="background:#EDE0C4; border-left:3px solid #7A6652; padding:0.7rem 1rem;
                            border-radius:0 4px 4px 0; font-family:'Lato',sans-serif;
                            font-size:0.78rem; color:#5C2218; line-height:1.6;">
                    💡 <strong>Saran:</strong> Unggah foto batik dengan motif
                    <em>Bali</em>, <em>Kawung</em>, atau <em>Megamendung</em>
                    yang jelas. Sistem ini hanya mengenali ketiga motif tersebut.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # ── TAHAP 2: KLASIFIKASI VGG16 ────────────────────────────────
            placeholder2 = st.empty()
            placeholder2.markdown("""
            <div class="processing-box">
                <div style="font-size:2rem; margin-bottom:0.5rem;">⏳</div>
                <div class="processing-text">Mengklasifikasikan motif batik...</div>
                <div style="font-family:'Lato',sans-serif; font-size:0.8rem; color:#7A6652; font-style:italic;">
                    Mengekstraksi fitur visual melalui VGG16
                </div>
            </div>
            """, unsafe_allow_html=True)

            prediction = model.predict(img_array_input, verbose=0)
            placeholder2.empty()

            # ==================================================
            # UNKNOWN CLASS DETECTION
            # ==================================================
            pred_probs = prediction[0]

            idx = int(np.argmax(pred_probs))
            confidence = float(np.max(pred_probs))
            conf_pct = confidence * 100

            # Top-1 dan Top-2 probability
            sorted_probs = np.sort(pred_probs)[::-1]
            top1 = float(sorted_probs[0])
            top2 = float(sorted_probs[1])

            # Margin antar kelas
            margin = top1 - top2

            # Entropy
            entropy = -np.sum(pred_probs * np.log(pred_probs + 1e-10))

            # Threshold tambahan
            MARGIN_THRESHOLD = 0.25
            ENTROPY_THRESHOLD = 0.45

            # Keputusan akhir
            is_unknown = (
                confidence < CONFIDENCE_THRESHOLD
                or margin < MARGIN_THRESHOLD
                or entropy > ENTROPY_THRESHOLD
            )

            # ==================================================
            # MOTIF TIDAK DIKENALI
            # ==================================================
            if is_unknown:

                st.markdown(f"""
                <div class="undetected-card">
                    <div class="result-label">Status Deteksi</div>

                    <div style="font-family:'Playfair Display',serif;
                                font-size:1.8rem;
                                font-weight:700;
                                color:#7A6652;
                                line-height:1.2;
                                margin-bottom:0.6rem;">
                        ⚠ Motif Tidak Dikenali
                    </div>

                    <div style="font-family:'Lato',sans-serif;
                                font-size:0.85rem;
                                color:#5C2218;
                                line-height:1.65;
                                margin-bottom:1rem;">

                        Gambar yang diunggah tidak dapat diidentifikasi
                        sebagai <strong>Batik Bali</strong>,
                        <strong>Batik Kawung</strong>,
                        maupun <strong>Batik Megamendung</strong>.

                        <br><br>

                        Confidence tertinggi:
                        <strong>{conf_pct:.1f}%</strong><br>

                        Margin prediksi:
                        <strong>{margin:.3f}</strong><br>

                        Entropy:
                        <strong>{entropy:.3f}</strong>

                        <br><br>

                        Kemungkinan gambar merupakan:
                        <ul>
                            <li>Motif batik lain di luar dataset</li>
                            <li>Objek non-batik</li>
                            <li>Gambar yang kurang jelas</li>
                        </ul>

                    </div>

                    <div style="background:#EDE0C4;
                                border-left:3px solid #7A6652;
                                padding:0.7rem 1rem;
                                border-radius:0 4px 4px 0;
                                font-family:'Lato',sans-serif;
                                font-size:0.78rem;
                                color:#5C2218;
                                line-height:1.6;">

                        💡 <strong>Saran:</strong>
                        Unggah gambar Batik Bali,
                        Batik Kawung,
                        atau Batik Megamendung
                        yang terlihat jelas dan utuh.

                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                st.markdown(
                    '<p class="section-label">Distribusi Probabilitas (Informasi)</p>',
                    unsafe_allow_html=True
                )

                st.markdown("""
                <div style="font-family:'Lato',sans-serif;
                            font-size:0.75rem;
                            color:#7A6652;
                            font-style:italic;
                            margin-bottom:0.6rem;">
                    Tidak ada kelas yang memenuhi kriteria validasi sistem.
                </div>
                """, unsafe_allow_html=True)

            else:
                # ── TERDETEKSI ─────────────────────────────────────────────
                label = class_names[idx]
                info  = MOTIF_INFO[label]
                bar_width = int(conf_pct)

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Motif Terdeteksi</div>
                    <div class="result-motif">{info['emoji']} {info['label']}</div>
                    <div style="display:flex; align-items:center; gap:0.8rem; margin:0.6rem 0;">
                        <div style="flex:1;">
                            <div class="confidence-bar-bg">
                                <div class="confidence-bar-fill" style="width:{bar_width}%;"></div>
                            </div>
                        </div>
                        <div class="confidence-pct">{conf_pct:.1f}%</div>
                    </div>
                    <div class="result-label" style="margin-top:0.8rem;">Tingkat Kepercayaan Model</div>
                    <div class="motif-desc" style="margin-top:0.5rem;">
                        {info['description']}
                    </div>
                    <div class="motif-origin">📍 {info['origin']}</div>
                </div>
                """, unsafe_allow_html=True)

                # Simpan ke history hanya jika terdeteksi
                new_data = {
                    "waktu":      datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "label":      label,
                    "confidence": round(confidence, 4)
                }
                df_history = pd.concat([df_history, pd.DataFrame([new_data])], ignore_index=True)
                df_history.to_csv(HISTORY_FILE, index=False)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<p class="section-label">Distribusi Probabilitas</p>', unsafe_allow_html=True)

            # Distribusi probabilitas (selalu ditampilkan)
            prob_cols = st.columns(3)
            for i, (cname, prob) in enumerate(zip(class_names, prediction[0])):
                info_c  = MOTIF_INFO[cname]
                pct     = prob * 100
                is_top  = (i == idx)
                highlight = is_top and (not is_unknown)
                with prob_cols[i]:
                    st.markdown(f"""
                    <div style="text-align:center; padding:0.8rem 0.5rem;
                         background:{'#FFF5E6' if highlight else '#FAFAF5'};
                         border:1px solid {'#C9933A' if highlight else 'rgba(201,147,58,0.2)'};
                         border-top:3px solid {'#8B3A2A' if highlight else '#C9933A'};
                         border-radius:4px;">
                        <div style="font-size:1.4rem;">{info_c['emoji']}</div>
                        <div style="font-family:'Lato',sans-serif; font-weight:700; font-size:0.62rem;
                                    letter-spacing:0.1em; color:#7A6652; text-transform:uppercase; margin:0.2rem 0;">
                            {info_c['label'].replace('Batik ', '')}
                        </div>
                        <div style="font-family:'Playfair Display',serif; font-size:1.3rem;
                                    color:{'#5C2218' if highlight else '#2C1A0E'};
                                    font-weight:{'700' if highlight else '400'};">
                            {pct:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    # ── CONFIDENCE BAR CHART (hanya jika terdeteksi dan confidence terdefinisi) ──
    if confidence is not None and confidence >= CONFIDENCE_THRESHOLD:
        label = class_names[idx]
        st.markdown('<div class="ornamental-divider">✦ ◈ ✦ ◈ ✦ ◈ ✦</div>', unsafe_allow_html=True)
        st.markdown('<p class="section-label">Visualisasi Skor</p><p class="section-title">Grafik Confidence Per Kelas</p>', unsafe_allow_html=True)

        fig_bar, ax_bar = plt.subplots(figsize=(7, 2.8))
        fig_bar.patch.set_facecolor('#FFFAF0')
        ax_bar.set_facecolor('#FFF8EE')

        motif_labels      = [MOTIF_INFO[c]['label'].replace('Batik ', '') for c in class_names]
        motif_colors_bar  = ['#8B3A2A' if i == idx else '#C9933A' for i in range(len(class_names))]
        bars = ax_bar.barh(motif_labels, prediction[0] * 100, color=motif_colors_bar,
                           edgecolor='#FFFAF0', linewidth=1.5, height=0.5)

        # Garis threshold
        ax_bar.axvline(x=95, color='#5A6B4D', linewidth=1.2, linestyle='--',
                       alpha=0.7, label='Threshold 95%')

        for bar, val in zip(bars, prediction[0]):
            ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                        f'{val*100:.1f}%', va='center', ha='left',
                        fontsize=9, color='#5C2218', fontweight='bold')

        ax_bar.set_xlim(0, 115)
        ax_bar.set_xlabel("Confidence (%)", fontsize=8, color='#7A6652')
        ax_bar.set_title("Skor Per Kelas Motif", fontsize=10, color='#5C2218', fontweight='bold', pad=8)
        ax_bar.tick_params(colors='#7A6652', labelsize=9)
        ax_bar.spines['top'].set_visible(False)
        ax_bar.spines['right'].set_visible(False)
        ax_bar.spines['left'].set_color('#C9933A')
        ax_bar.spines['bottom'].set_color('#C9933A')
        ax_bar.grid(axis='x', alpha=0.2, color='#C9933A')
        ax_bar.legend(fontsize=8, framealpha=0.7)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close()

# =========================
# ORNAMENTAL DIVIDER
# =========================
st.markdown('<div class="ornamental-divider">✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦</div>', unsafe_allow_html=True)

# =========================
# METRICS SUMMARY
# =========================
if len(df_history) > 0:
    st.markdown('<p class="section-label">Statistik Sesi</p><p class="section-title">Ringkasan Prediksi</p>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Prediksi", len(df_history))
    with m2:
        st.metric("Rata-rata Confidence", f"{df_history['confidence'].mean()*100:.1f}%")
    with m3:
        top_motif = df_history['label'].mode()[0].replace('Batik_', '')
        st.metric("Motif Terbanyak", top_motif)
    with m4:
        high_conf = (df_history['confidence'] >= 0.95).sum()
        st.metric("Prediksi Tinggi (≥95%)", high_conf)

    st.markdown("<br>", unsafe_allow_html=True)

# =========================
# HISTORY TABLE
# =========================
st.markdown('<p class="section-label">Riwayat Analisis</p><p class="section-title">History Prediksi</p>', unsafe_allow_html=True)

if len(df_history) > 0:
    df_display = df_history.copy()
    df_display['confidence'] = df_display['confidence'].apply(lambda x: f"{x*100:.2f}%")
    df_display.columns = ['Waktu', 'Motif Batik', 'Confidence']
    df_display['Motif Batik'] = df_display['Motif Batik'].str.replace('_', ' ')

    st.dataframe(df_display, use_container_width=True, hide_index=True)

    dl1, dl2, dl3, _ = st.columns([1, 1, 1, 2])
    with dl1:
        # ── Export CSV yang rapi untuk dibuka di Excel ──────────────────
        # - Pemisah ';' -> Excel versi Indonesia (locale koma sebagai desimal)
        #   default pakai ';' sebagai pemisah kolom, jadi data tidak numpuk
        #   jadi satu kolom saat file di-double click.
        # - Encoding 'utf-8-sig' -> menyisipkan BOM supaya Excel membaca
        #   karakter dengan benar (tidak muncul karakter aneh/mojibake).
        # - Header & isi kolom dirapikan (nama motif tanpa underscore,
        #   confidence ditampilkan sebagai persentase, bukan desimal mentah).
        export_df = df_history.copy()
        export_df['label'] = export_df['label'].str.replace('_', ' ')
        export_df['confidence'] = export_df['confidence'].apply(lambda x: f"{x*100:.2f}%")
        export_df.columns = ['Waktu', 'Motif Batik', 'Confidence']

        csv = export_df.to_csv(index=False, sep=';').encode('utf-8-sig')
        st.download_button("⬇ Unduh CSV", csv, "history_batik.csv", mime="text/csv")
    with dl2:
        def safe_text(text):
            return str(text).encode('latin-1', errors='replace').decode('latin-1')

        class BatikReportPDF(FPDF):
            """PDF formal dengan header & footer bermerk di setiap halaman."""

            def _draw_batik_strip(self, y):
                """Strip hiasan motif Kawung — 4 elips kecil membentuk kelopak, berulang di sepanjang lebar halaman."""
                self.set_fill_color(201, 147, 58)   # gold, sedikit lebih redup dari teks agar terkesan motif kain
                spacing = 7.5
                r = 0.9
                offset = 1.35
                n = int(210 / spacing) + 1
                for i in range(n):
                    cx = i * spacing + spacing / 2
                    self.ellipse(cx - offset - r, y - r, r * 2, r * 2, style='F')
                    self.ellipse(cx + offset - r, y - r, r * 2, r * 2, style='F')
                    self.ellipse(cx - r, y - offset - r, r * 2, r * 2, style='F')
                    self.ellipse(cx - r, y + offset - r, r * 2, r * 2, style='F')

            def header(self):
                # Pita header terra-dark di puncak halaman
                self.set_fill_color(92, 34, 24)     # terra-dk
                self.rect(0, 0, 210, 28, style='F')
                # Hiasan motif batik tipis di tepi atas & bawah pita header
                self._draw_batik_strip(4)
                self._draw_batik_strip(24.5)
                self.set_xy(0, 8)
                self.set_font("Arial", 'B', 15)
                self.set_text_color(228, 185, 106)  # gold-lt
                self.cell(210, 8, safe_text("B A T I K V I S I O N"), align='C', ln=True)
                self.set_x(0)
                self.set_font("Arial", 'I', 8.5)
                self.set_text_color(238, 224, 196)
                self.cell(210, 5, safe_text("Laporan Hasil Klasifikasi Motif Batik Nusantara | CNN VGG16 Transfer Learning"), align='C')
                # Garis emas tipis penutup header
                self.set_draw_color(201, 147, 58)
                self.set_line_width(0.6)
                self.line(0, 28, 210, 28)
                self.set_y(34)
                self.set_text_color(44, 26, 14)

            def footer(self):
                self.set_y(-16)
                self.set_draw_color(201, 147, 58)
                self.set_line_width(0.2)
                self.line(10, self.get_y(), 200, self.get_y())
                self.set_y(-13)
                self.set_font("Arial", 'I', 7.5)
                self.set_text_color(122, 102, 82)
                self.cell(95, 5, safe_text("BatikVision | Dokumen dibuat otomatis oleh sistem"), align='L')
                self.cell(95, 5, safe_text(f"Halaman {self.page_no()}"), align='R')

        def draw_table_header(pdf, col_widths):
            pdf.set_font("Arial", 'B', 9.5)
            pdf.set_fill_color(92, 34, 24)       # terra-dk
            pdf.set_text_color(245, 237, 217)    # cream
            pdf.set_draw_color(201, 147, 58)
            pdf.set_line_width(0.25)
            headers = ["No", "Waktu", "Motif Batik", "Confidence"]
            aligns = ['C', 'C', 'C', 'C']
            for w, h, a in zip(col_widths, headers, aligns):
                pdf.cell(w, 9, safe_text(h), border=1, align=a, fill=True)
            pdf.ln()
            pdf.set_font("Arial", '', 9)
            pdf.set_text_color(44, 26, 14)

        def generate_pdf(data):
            col_widths = [15, 55, 75, 45]  # total 190mm = lebar halaman - margin
            pdf = BatikReportPDF()
            pdf.set_auto_page_break(auto=True, margin=22)
            pdf.add_page()

            # ── Info pencetakan ──────────────────────────────────────────
            pdf.set_font("Arial", '', 9)
            pdf.set_text_color(122, 102, 82)
            pdf.cell(0, 5, safe_text(f"Dicetak pada: {datetime.datetime.now().strftime('%d %B %Y, %H:%M WIB')}"), ln=True, align='R')
            pdf.ln(3)

            # ── Ringkasan statistik ──────────────────────────────────────
            total_pred   = len(data)
            avg_conf     = data['confidence'].mean() * 100 if total_pred else 0
            top_motif    = data['label'].mode()[0].replace('Batik_', '').replace('_', ' ') if total_pred else "-"
            high_conf    = int((data['confidence'] >= 0.95).sum()) if total_pred else 0

            pdf.set_font("Arial", 'B', 11)
            pdf.set_text_color(92, 34, 24)
            pdf.cell(0, 7, safe_text("Ringkasan Statistik"), ln=True)
            pdf.set_draw_color(201, 147, 58)
            pdf.set_line_width(0.3)
            pdf.line(10, pdf.get_y(), 60, pdf.get_y())
            pdf.ln(3)

            stats = [
                ("Total Prediksi", f"{total_pred}"),
                ("Rata-rata Confidence", f"{avg_conf:.1f}%"),
                ("Motif Terbanyak", top_motif),
                ("Prediksi Confidence Tinggi (>=95%)", f"{high_conf}"),
            ]
            box_w = 45
            pdf.set_font("Arial", '', 8)
            start_x = 10
            for i, (label_stat, value_stat) in enumerate(stats):
                x = start_x + i * (box_w + 1.67)
                y = pdf.get_y()
                pdf.set_xy(x, y)
                pdf.set_fill_color(255, 250, 240)
                pdf.set_draw_color(201, 147, 58)
                pdf.rect(x, y, box_w, 16, style='DF')
                pdf.set_xy(x + 2, y + 2)
                pdf.set_font("Arial", '', 7)
                pdf.set_text_color(122, 102, 82)
                pdf.cell(box_w - 4, 4, safe_text(label_stat.upper()))
                pdf.set_xy(x + 2, y + 7)
                pdf.set_font("Arial", 'B', 12)
                pdf.set_text_color(92, 34, 24)
                pdf.cell(box_w - 4, 7, safe_text(value_stat))
            pdf.set_y(pdf.get_y() + 22)
            pdf.set_text_color(44, 26, 14)

            # ── Tabel rincian riwayat ─────────────────────────────────────
            pdf.set_font("Arial", 'B', 11)
            pdf.set_text_color(92, 34, 24)
            pdf.cell(0, 7, safe_text("Rincian Riwayat Prediksi"), ln=True)
            pdf.set_draw_color(201, 147, 58)
            pdf.line(10, pdf.get_y(), 60, pdf.get_y())
            pdf.ln(3)

            if total_pred == 0:
                pdf.set_font("Arial", 'I', 9)
                pdf.set_text_color(122, 102, 82)
                pdf.cell(0, 8, safe_text("Belum ada data riwayat prediksi."), ln=True)
            else:
                draw_table_header(pdf, col_widths)
                for i, row in enumerate(data.itertuples(index=False), start=1):
                    if pdf.get_y() > 260:
                        pdf.add_page()
                        draw_table_header(pdf, col_widths)

                    fill_rgb = (255, 243, 224) if i % 2 == 0 else (255, 250, 240)
                    pdf.set_fill_color(*fill_rgb)
                    pdf.set_draw_color(201, 147, 58)
                    pdf.set_font("Arial", '', 9)
                    pdf.set_text_color(44, 26, 14)

                    label_clean = str(row.label).replace('_', ' ')
                    conf_str = f"{float(row.confidence) * 100:.2f}%"

                    pdf.cell(col_widths[0], 8, safe_text(i), border=1, align='C', fill=True)
                    pdf.cell(col_widths[1], 8, safe_text(row.waktu), border=1, align='C', fill=True)
                    pdf.cell(col_widths[2], 8, safe_text(label_clean), border=1, align='C', fill=True)
                    pdf.cell(col_widths[3], 8, safe_text(conf_str), border=1, align='C', fill=True)
                    pdf.ln()

            # ── Blok pengesahan ────────────────────────────────────────────
            if pdf.get_y() > 250:
                pdf.add_page()
            pdf.ln(10)
            pdf.set_draw_color(201, 147, 58)
            pdf.set_line_width(0.2)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(4)
            pdf.set_font("Arial", '', 8.5)
            pdf.set_text_color(90, 107, 77)
            pdf.cell(0, 5, safe_text("Dokumen ini dihasilkan secara otomatis oleh sistem BatikVision dan sah tanpa tanda tangan basah."), ln=True, align='C')
            pdf.ln(2)
            pdf.set_font("Arial", 'B', 9)
            pdf.set_text_color(44, 26, 14)
            pdf.cell(0, 5, safe_text("Universitas Muria Kudus | Program Studi Sistem Informasi"), ln=True, align='C')
            pdf.set_font("Arial", '', 8.5)
            pdf.set_text_color(122, 102, 82)
            pdf.cell(0, 5, safe_text("Faby Melia Shanni · NIM. 202253151 · 2026"), ln=True, align='C')

            out = pdf.output(dest='S')
            return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode('latin-1')

        pdf_data = generate_pdf(df_history)
        st.download_button("⬇ Unduh PDF", pdf_data, "laporan_batik.pdf", mime="application/pdf")

    with dl3:
        if "confirm_delete" not in st.session_state:
            st.session_state.confirm_delete = False

        if not st.session_state.confirm_delete:
            with st.container(key="hapus_history_btn"):
                if st.button("🗑 Hapus History"):
                    st.session_state.confirm_delete = True
                    st.rerun()
        else:
            with st.container(key="confirm_delete_box"):
                st.markdown(
                    '<div class="confirm-delete-text">⚠ Yakin hapus seluruh riwayat? Tidak bisa dibatalkan.</div>',
                    unsafe_allow_html=True
                )
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Ya, Hapus", use_container_width=True):
                        if os.path.exists(HISTORY_FILE):
                            os.remove(HISTORY_FILE)
                        df_history = pd.DataFrame(columns=["waktu", "label", "confidence"])
                        st.session_state.confirm_delete = False
                        st.rerun()
                with c2:
                    if st.button("Batal", use_container_width=True):
                        st.session_state.confirm_delete = False
                        st.rerun()

else:
    st.markdown("""
    <div class="batik-card" style="text-align:center; color:#7A6652; padding:2rem;">
        <div style="font-style:italic;">Belum ada riwayat prediksi. Unggah gambar batik untuk memulai.</div>
    </div>
    """, unsafe_allow_html=True)

# =========================
# CONFIDENCE CHART
# =========================
if len(df_history) > 0:
    st.markdown('<div class="ornamental-divider">✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦</div>', unsafe_allow_html=True)
    st.markdown('<p class="section-label">Visualisasi</p><p class="section-title">Grafik Confidence</p>', unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns([3, 2], gap="large")

    with chart_col1:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        fig.patch.set_facecolor('#FFFAF0')
        ax.set_facecolor('#FFF8EE')

        x = range(len(df_history))
        y = df_history["confidence"] * 100

        ax.fill_between(x, y, alpha=0.18, color='#8B3A2A')
        ax.plot(x, y, color='#8B3A2A', linewidth=2, zorder=3)
        ax.scatter(x, y, color='#C9933A', s=50, zorder=4, edgecolors='#5C2218', linewidth=0.8)
        ax.axhline(y=95, color='#5A6B4D', linewidth=0.8, linestyle='--',
                   alpha=0.6, label='Threshold 95%')

        ax.set_ylim(0, 105)
        ax.set_xlabel("Urutan Prediksi", fontsize=9, color='#7A6652', labelpad=6)
        ax.set_ylabel("Confidence (%)", fontsize=9, color='#7A6652', labelpad=6)
        ax.set_title("Tren Confidence Prediksi", fontsize=11, color='#5C2218', fontweight='bold', pad=10)
        ax.tick_params(colors='#7A6652', labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#C9933A')
        ax.spines['bottom'].set_color('#C9933A')
        ax.legend(fontsize=8, framealpha=0.6)
        ax.grid(axis='y', alpha=0.25, color='#C9933A')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with chart_col2:
        counts = df_history['label'].value_counts()
        motif_colors = {'Batik_Bali': '#8B3A2A', 'Batik_Kawung': '#2B3A5E', 'Batik_Megamendung': '#5A6B4D'}
        colors = [motif_colors.get(m, '#C9933A') for m in counts.index]

        fig2, ax2 = plt.subplots(figsize=(4, 3.5))
        fig2.patch.set_facecolor('#FFFAF0')
        ax2.set_facecolor('#FFFAF0')

        wedges, texts, autotexts = ax2.pie(
            counts.values,
            labels=[m.replace('Batik_', '') for m in counts.index],
            colors=colors,
            autopct='%1.0f%%',
            startangle=90,
            pctdistance=0.75,
            wedgeprops={'edgecolor': '#FFFAF0', 'linewidth': 2}
        )
        for t in texts:
            t.set_fontsize(9)
            t.set_color('#2C1A0E')
        for at in autotexts:
            at.set_fontsize(8)
            at.set_color('white')
            at.set_fontweight('bold')

        ax2.set_title("Distribusi Motif", fontsize=11, color='#5C2218', fontweight='bold', pad=10)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

# =========================
# MOTIF ENCYCLOPEDIA
# =========================
st.markdown('<div class="ornamental-divider">✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦ ◈ ✦</div>', unsafe_allow_html=True)
st.markdown('<p class="section-label">Pengetahuan Budaya</p><p class="section-title">Ensiklopedia Motif Batik</p>', unsafe_allow_html=True)

def _folder_signature(folder: str) -> float:
    """
    Menghasilkan 'tanda tangan' folder berdasarkan waktu modifikasi terakhir
    (mtime folder itu sendiri + mtime tiap file di dalamnya).
    Dipakai sebagai bagian dari cache key, supaya cache otomatis dianggap
    tidak valid lagi begitu ada file baru ditambahkan/dihapus/diubah —
    tanpa perlu restart aplikasi secara manual.
    """
    if not os.path.isdir(folder):
        return 0.0
    try:
        mtimes = [os.path.getmtime(folder)]
        for entry in os.scandir(folder):
            if entry.is_file():
                mtimes.append(entry.stat().st_mtime)
        return max(mtimes)
    except OSError:
        return 0.0

# Cache daftar file gambar contoh per motif, agar tidak scan folder berulang kali.
# folder_sig ikut jadi bagian dari cache key -> begitu isi folder berubah, cache
# otomatis di-refresh dengan sendirinya.
@st.cache_data
def _scan_contoh_images(motif_key: str, folder_sig: float, max_images: int):
    folder = os.path.join(CONTOH_BATIK_DIR, motif_key)
    if not os.path.isdir(folder):
        return []
    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    files = [
        entry.path
        for entry in os.scandir(folder)
        if entry.is_file() and entry.name.lower().endswith(valid_exts)
    ]
    return sorted(files)[:max_images]

def get_contoh_images(motif_key: str, max_images: int = MAX_CONTOH_PER_MOTIF):
    folder = os.path.join(CONTOH_BATIK_DIR, motif_key)
    folder_sig = _folder_signature(folder)
    return _scan_contoh_images(motif_key, folder_sig, max_images)

# Simpan status "sedang dibuka/tidak" untuk galeri contoh tiap motif
if "show_contoh" not in st.session_state:
    st.session_state.show_contoh = {key: False for key in MOTIF_INFO.keys()}

enc1, enc2, enc3 = st.columns(3)
for col, (key, info) in zip([enc1, enc2, enc3], MOTIF_INFO.items()):
    with col:
        st.markdown(f"""
        <div class="batik-card">
            <div style="font-size:2.2rem; text-align:center; margin-bottom:0.5rem;">{info['emoji']}</div>
            <div style="font-family:'Playfair Display',serif; font-size:1.05rem; font-weight:700;
                        color:#5C2218; text-align:center; margin-bottom:0.2rem;">
                {info['label']}
            </div>
            <div style="font-family:'IM Fell English',serif; font-style:italic; font-size:0.72rem;
                        color:#7A6652; text-align:center; margin-bottom:0.8rem;">
                📍 {info['origin']}
            </div>
            <div style="font-family:'Lato',sans-serif; font-size:0.79rem; color:#2C1A0E; line-height:1.65;">
                {info['description']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Tombol kecil "Lihat Contoh" ─────────────────────────────────
        with st.container(key=f"contoh_btn_{key}"):
            if st.button("👁 Lihat Contoh", key=f"btn_{key}", use_container_width=True):
                st.session_state.show_contoh[key] = not st.session_state.show_contoh.get(key, False)
                if st.session_state.show_contoh[key]:
                    # Bersihkan cache scan setiap kali galeri dibuka, jadi selalu
                    # menampilkan isi folder terbaru meskipun baru saja ditambah file.
                    _scan_contoh_images.clear()

        # ── Galeri contoh gambar (muncul saat tombol diklik) ────────────
        if st.session_state.show_contoh.get(key, False):
            contoh_images = get_contoh_images(key)
            if contoh_images:
                gal_cols = st.columns(2)
                for i, img_path in enumerate(contoh_images):
                    with gal_cols[i % 2]:
                        st.image(img_path, use_container_width=True)
                st.markdown(
                    f'<div class="contoh-gallery-caption">{len(contoh_images)} contoh gambar {info["label"]}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.info(
                    f"Belum ada contoh gambar. Tambahkan file gambar ke folder "
                    f"`{CONTOH_BATIK_DIR}/{key}/` lalu muat ulang halaman.",
                    icon="🖼"
                )

# =========================
# FOOTER
# =========================
st.markdown("""
<div class="batik-footer">
    BatikVision — Klasifikasi Motif Batik Indonesia · CNN VGG16 Transfer Learning<br>
    <span style="font-size:0.75rem; color:#A89070;">Faby Melia Shanni · NIM. 202253151 · Universitas Muria Kudus · 2026</span>
</div>
""", unsafe_allow_html=True)