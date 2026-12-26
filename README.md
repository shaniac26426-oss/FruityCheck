🍓 FruityCheck

Fruit Quality Detection System using K-Nearest Neighbors (KNN)

FruityCheck adalah aplikasi web untuk mengklasifikasikan kualitas buah (Good atau Bad) berdasarkan karakteristik yang dimasukkan secara manual. Proyek ini dibuat untuk Tugas Besar Kecerdasan Buatan, Semester Ganjil 2026/2027.

Fitur
Prediksi kualitas apel, pisang, dan jeruk
Informasi rentang nilai pada setiap input angka
Jumlah suara tetangga terdekat pada hasil prediksi
Kesimpulan singkat tentang kemanisan dan kematangan
Evaluasi model: akurasi, F1-score, confusion matrix, dan grafik pemilihan K
Cara kerja
Data dibagi menjadi 80% data latih dan 20% data uji (stratified).
Nilai kosong diisi, data numerik distandardisasi, dan data kategori diubah dengan One-Hot Encoding.
Nilai K (ganjil, 1 sampai 31) dipilih dengan 5-fold cross-validation.
Jarak antardata dihitung dengan rumus Euclidean.
Kualitas ditentukan dari suara terbanyak K tetangga terdekat.

Setiap jenis buah memiliki model sendiri karena fitur dan skala datasetnya berbeda.

Hasil evaluasi
Buah	Jumlah data	K	Akurasi data uji	F1 macro	Baseline
Apel	4.000	9	87,9%	0,879	50,1%
Pisang	8.000	13	98,0%	0,980	50,1%
Jeruk	241	1	77,6%	0,719	65,3%
Cara menjalankan (Windows)
bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train_model.py
.venv\Scripts\python -m streamlit run app.py

Aplikasi terbuka di http://localhost:8501.

Struktur folder
FruityCheck/
├── .streamlit/config.toml   # tema warna
├── dataset/                 # data CSV
├── model/                   # model dan grafik hasil training
├── app.py                   # aplikasi Streamlit
├── train_model.py           # training dan evaluasi
├── requirements.txt
└── SUMBER_DATA.md           # sumber dataset
Teknologi

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib

Dataset
Buah	Sumber asli	Salinan yang dipakai
Apel	Kaggle: Apple Quality	marcmera
Pisang	Kaggle: Banana Quality (sudah tidak online)	Assa-45
Jeruk	Kaggle: Orange Quality	tokamkga
Keterbatasan
Input dimasukkan manual, bukan dari foto atau sensor.
Data apel dan pisang tampak sudah dinormalisasi, sehingga nilainya bukan gram atau cm.
Lisensi dan cara pengumpulan data pisang tidak dapat diverifikasi.
Skor jeruk asli 1 sampai 5; skor 4 ke atas dianggap Good.
Data jeruk sedikit, sehingga akurasinya paling rendah. Model hanya mengenali 8 dari 17 jeruk buruk pada data uji.
Hanya mencakup tiga jenis buah.
