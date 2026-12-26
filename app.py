from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL = ROOT / "model" / "knn_fruitycheck.pkl"

EMOJI = {"Apel": "🍎", "Pisang": "🍌", "Jeruk": "🍊"}
LABEL = {"Size": "📏 Ukuran", "Weight": "⚖️ Berat", "Sweetness": "🍯 Kemanisan",
         "Crunchiness": "🥨 Kerenyahan", "Juiciness": "💧 Kadar air",
         "Ripeness": "🌞 Kematangan", "Acidity": "🍋 Keasaman",
         "Softness": "☁️ Kelembutan", "HarvestTime": "🗓️ Waktu panen",
         "Size (cm)": "📏 Ukuran (cm)", "Weight (g)": "⚖️ Berat (g)",
         "Brix (Sweetness)": "🍯 Kemanisan (Brix)", "pH (Acidity)": "🍋 Keasaman (pH)",
         "Softness (1-5)": "☁️ Kelembutan (1-5)", "HarvestTime (days)": "🗓️ Waktu panen (hari)",
         "Ripeness (1-5)": "🌞 Kematangan (1-5)", "Color": "🎨 Warna",
         "Variety": "🌱 Varietas", "Blemishes (Y/N)": "🔍 Cacat kulit"}

# (kata jika nilainya rendah, kata jika nilainya tinggi)
KATA = {"Size": ("kecil", "besar"), "Weight": ("ringan", "berat"),
        "Sweetness": ("kurang manis", "manis"), "Crunchiness": ("kurang renyah", "renyah"),
        "Juiciness": ("kurang berair", "berair"), "Ripeness": ("kurang matang", "matang"),
        "Acidity": ("kurang asam", "asam"), "Softness": ("keras", "lembut"),
        "HarvestTime": ("cepat dipanen", "lama dipanen"),
        "Size (cm)": ("kecil", "besar"), "Weight (g)": ("ringan", "berat"),
        "Brix (Sweetness)": ("kurang manis", "manis"),
        "pH (Acidity)": ("rendah pH-nya (asam)", "tinggi pH-nya (kurang asam)"),
        "Softness (1-5)": ("keras", "lembut"),
        "HarvestTime (days)": ("cepat dipanen", "lama dipanen"),
        "Ripeness (1-5)": ("kurang matang", "matang")}


def ciri_menonjol(model, values):
    """Bandingkan input dengan rata-rata data latih (z-score dari StandardScaler)."""
    pre = model["pre"]
    kolom = list(pre.transformers_[0][2])
    scaler = pre.named_transformers_["num"]["scale"]
    hasil = []
    for nama, rata, sebar in zip(kolom, scaler.mean_, scaler.scale_):
        z = (values[nama] - rata) / sebar
        if abs(z) >= 0.75 and nama in KATA:
            tingkat = "sangat" if abs(z) >= 1.5 else "cukup"
            kata = KATA[nama][int(z > 0)]
            hasil.append((abs(z), f"{tingkat} {kata}"))
    return [teks for _, teks in sorted(hasil, reverse=True)][:3]  # 3 ciri paling menonjol


st.set_page_config(page_title="FruityCheck", page_icon="🍓", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;700&display=swap');
.stApp {background: linear-gradient(160deg,#FFF0F3 0%,#FFF8E7 50%,#EEF9F0 100%);}
header[data-testid="stHeader"] {background: transparent;}
.hero {text-align:center; padding:26px 12px; border-radius:28px; margin-bottom:18px;
       background:linear-gradient(120deg,#FFD6E0,#FFE8C7,#FFF6BF,#D9F2D9);}
.hero h1 {font-family:'Fredoka',sans-serif; font-size:2.8rem; color:#5B3A55; margin:0; padding:0;}
.hero p {margin:4px 0 0; color:#6E5468;}
.buah {font-size:1.9rem; letter-spacing:10px;}
div[data-testid="stForm"] {background:#FFFFFFCC; border:2px solid #FFD6E0; border-radius:24px;}
div[data-testid="stFormSubmitButton"] button {width:100%; border-radius:999px; border:none;
       background:linear-gradient(90deg,#F48FB1,#FFB085); color:white; padding:10px;}
div[data-testid="stFormSubmitButton"] button p {font-weight:700; font-size:1.05rem;}
.kartu {text-align:center; border-radius:24px; padding:20px; margin:10px 0;}
.kartu .ikon {font-size:3.4rem;}
.kartu h2 {font-family:'Fredoka',sans-serif; color:#4A3B47; margin:0; padding:0;}
.suara {font-size:1.3rem; margin-top:8px;}
</style>
<div class="hero">
  <div class="buah">🍎🍌🍊🍓🍇🥝</div>
  <h1>FruityCheck</h1>
  <p>Cek kualitas buahmu dengan K-Nearest Neighbors</p>
</div>
""", unsafe_allow_html=True)

if not MODEL.exists():
    st.error("Model belum ada. Jalankan dulu: python train_model.py")
    st.stop()

bundle = joblib.load(MODEL)
fruit = st.radio("Pilih jenis buah", list(bundle), horizontal=True,
                 format_func=lambda f: f"{EMOJI.get(f, '🍑')} {f}")
info = bundle[fruit]

st.caption("Nilai mengikuti skala dataset. Sebagian sudah dinormalisasi, "
           "jadi angkanya bisa minus dan bukan gram atau cm.")

with st.form("input"):
    values = {}
    cols = st.columns(2)
    for i, (name, spec) in enumerate(info["features"].items()):
        key = f"{fruit}-{name}"
        label = LABEL.get(name, name)
        with cols[i % 2]:
            if spec[0] == "num":
                _, lo, hi, mid = spec
                label = f"{label}  (range: {lo:.2f} s/d {hi:.2f})"
                values[name] = st.number_input(label, min_value=lo, max_value=hi, value=mid, key=key)
            else:
                values[name] = st.selectbox(label, spec[1], key=key)
    submit = st.form_submit_button("✨ Prediksi kualitas")

if submit:
    row = pd.DataFrame([values])
    model = info["model"]
    pred = model.predict(row)[0]
    proba = dict(zip(model.classes_, model.predict_proba(row)[0]))
    k = info["metrics"]["K terbaik"]
    good = round(proba.get("Good", 0) * k)
    warna, pesan = ("#D5F2DC", "Kualitas baik") if pred == "Good" else ("#FFD5D5", "Kualitas buruk")
    st.markdown(f"""
<div class="kartu" style="background:{warna}">
  <div class="ikon">{EMOJI.get(fruit, '🍑')}</div>
  <h2>{pred} Quality</h2>
  <div>{pesan}</div>
  <div class="suara">{"🟢" * good}{"🔴" * (k - good)}</div>
  <div>Dari {k} tetangga terdekat: {good} Good, {k - good} Bad</div>
</div>""", unsafe_allow_html=True)

    ciri = ciri_menonjol(model, values)
    if ciri:
        kalimat = f"{fruit} ini tergolong " + ", ".join(ciri) + "."
    else:
        kalimat = f"Semua angka {fruit.lower()} ini dekat dengan rata-rata."
    st.info(f"**📝 Kesimpulan:** {kalimat} Model menilainya **{pred} Quality**.")
    st.caption("Ciri di atas dibandingkan dengan rata-rata data latih. "
               "Itu gambaran input, bukan alasan pasti di balik keputusan KNN.")

with st.expander("📊 Evaluasi model"):
    st.table(pd.DataFrame({"Nilai": {n: f"{v:.3f}" if isinstance(v, float) else str(v)
                                     for n, v in info["metrics"].items()}}))
    cm_img = ROOT / "model" / f"cm_{fruit.lower()}.png"
    if cm_img.exists():
        st.subheader("Confusion matrix")
        st.image(str(cm_img))
        st.markdown("""
**Gunanya:** melihat jumlah tebakan benar dan salah pada data uji. Baris = kualitas asli, kolom = tebakan model.
- Kiri atas: buruk, ditebak buruk (benar)
- Kanan bawah: baik, ditebak baik (benar)
- Kanan atas: buruk, ditebak baik (salah, buah buruk lolos)
- Kiri bawah: baik, ditebak buruk (salah, buah baik ditolak)
""")

    k_img = ROOT / "model" / f"k_{fruit.lower()}.png"
    if k_img.exists():
        st.subheader("Grafik pemilihan K")
        st.image(str(k_img))
        st.markdown(f"**Gunanya:** memilih jumlah tetangga (K). Sumbu datar = nilai K, "
                    f"sumbu tegak = skor F1 saat validasi silang (makin tinggi makin baik). "
                    f"Titik tertinggi ada di **K = {info['metrics']['K terbaik']}**, jadi itu yang dipakai.")
