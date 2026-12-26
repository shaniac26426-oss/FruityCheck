<div align="center">

# 🍓 FruityCheck 🍊

### Fruit Quality Detection System using K-Nearest Neighbors

🍎 🍌 🍊 🍓 🍇 🥝

![Python](https://img.shields.io/badge/Python-FFD6E0?style=for-the-badge&logo=python&logoColor=5B3A55)
![scikit-learn](https://img.shields.io/badge/scikit--learn-FFE8C7?style=for-the-badge&logo=scikitlearn&logoColor=5B3A55)
![Streamlit](https://img.shields.io/badge/Streamlit-D9F2D9?style=for-the-badge&logo=streamlit&logoColor=5B3A55)

</div>

---

## 🌸 Tentang Proyek

**FruityCheck** adalah aplikasi web untuk mengklasifikasikan kualitas buah menjadi **Good** atau **Bad** berdasarkan karakteristik yang dimasukkan secara manual.

## ✨ Fitur

| | Fitur |
|:-:|---|
| 🍎 | Prediksi kualitas apel, pisang, dan jeruk |
| 📏 | Info rentang nilai pada setiap input angka |
| 🗳️ | Jumlah suara tetangga terdekat |
| 📝 | Kesimpulan singkat tentang kemanisan dan kematangan |
| 📊 | Akurasi, F1-score, confusion matrix, dan grafik pemilihan K |

## 🧠 Cara Kerja

```mermaid
flowchart LR
    A[Dataset CSV] --> B[Preprocessing]
    B --> C[Training KNN]
    C --> D[Evaluasi]
    D --> E[Aplikasi Streamlit]
    E --> F[Good / Bad]
```

1. Data dibagi **80% latih** dan **20% uji** (stratified).
2. Nilai kosong diisi, angka distandardisasi, dan kategori diubah dengan One-Hot Encoding.
3. Nilai **K** (ganjil, 1 sampai 31) dipilih dengan 5-fold cross-validation.
4. Jarak antardata dihitung dengan rumus Euclidean:

$$d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}$$

5. Hasil ditentukan dari suara terbanyak **K** tetangga terdekat.

Setiap jenis buah punya model sendiri karena fitur dan skala datasetnya berbeda.

## 📈 Hasil Evaluasi

| Buah | Jumlah Data | K | Akurasi | F1 Macro | Baseline |
|---|:-:|:-:|:-:|:-:|:-:|
| 🍎 Apel | 4.000 | 9 | **87,9%** | 0,879 | 50,1% |
| 🍌 Pisang | 8.000 | 13 | **98,0%** | 0,980 | 50,1% |
| 🍊 Jeruk | 241 | 1 | **77,6%** | 0,719 | 65,3% |

## 🚀 Cara Menjalankan (Windows)

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train_model.py
.venv\Scripts\python -m streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`

## 📁 Struktur Folder

```text
FruityCheck/
├── .streamlit/config.toml   # tema warna
├── dataset/                 # data CSV
├── model/                   # model dan grafik hasil training
├── app.py                   # aplikasi Streamlit
├── train_model.py           # training dan evaluasi
├── requirements.txt
└── SUMBER_DATA.md           # sumber dataset
```

## 🗂️ Dataset

| Buah | Sumber Asli | Salinan yang Dipakai |
|---|---|---|
| 🍎 Apel | [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/apple-quality) | [marcmera](https://github.com/marcmera/apple-quality-classification) |
| 🍌 Pisang | [Kaggle](https://www.kaggle.com/datasets/l3llff/banana) (sudah tidak online) | [Assa-45](https://github.com/Assa-45/bananaquality-prediction) |
| 🍊 Jeruk | [Kaggle](https://www.kaggle.com/datasets/shruthiiiee/orange-quality) | [tokamkga](https://github.com/tokamkga/App_quality) |

## ⚠️ Keterbatasan

- Input dimasukkan manual, bukan dari foto atau sensor.
- Data apel dan pisang tampak sudah dinormalisasi, jadi nilainya bukan gram atau cm.
- Skor jeruk asli 1 sampai 5, dan skor 4 ke atas dianggap Good.
- Data jeruk sedikit. Model hanya mengenali 8 dari 17 jeruk buruk pada data uji.
- Baru mencakup tiga jenis buah.

---

<div align="center">

Dibuat dengan 🍓 untuk Tugas Besar Kecerdasan Buatan

</div>
