# FraudLens AI
### Sistem Deteksi Penipuan Transaksi Keuangan Berbasis FFNN, TabNet, dan Explainable AI

[![Flask](https://img.shields.io/badge/Flask-Custom%20Web-black.svg)](https://flask.palletsprojects.com/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange.svg)](https://www.tensorflow.org/)
[![PyTorch TabNet](https://img.shields.io/badge/TabNet-PyTorch%20TabNet-1d4ed8.svg)](https://dreamquark-ai.github.io/tabnet/)

<div align="center">
  <img src="https://img.shields.io/badge/Models-2-E11D2E" alt="Models">
  <img src="https://img.shields.io/badge/Transactions-1.85M-0F766E" alt="Transactions">
  <img src="https://img.shields.io/badge/Features-16-1D4ED8" alt="Features">
  <img src="https://img.shields.io/badge/XAI-SHAP%20%2B%20Attention-D97706" alt="XAI">
</div>

---

## Daftar Isi

- [Overview](#overview)
- [Konteks Akademik](#konteks-akademik)
- [Dataset](#dataset)
- [Feature Engineering dan Preprocessing](#feature-engineering-dan-preprocessing)
- [Arsitektur Model](#arsitektur-model)
- [Perbandingan Performa](#perbandingan-performa)
- [Explainable AI dan Error Analysis](#explainable-ai-dan-error-analysis)
- [Fitur Web](#fitur-web)
- [Instalasi](#instalasi)
- [Penggunaan](#penggunaan)
- [Alur Inference](#alur-inference)
- [Struktur Proyek](#struktur-proyek)
- [Teknologi](#teknologi)
- [Live Demo](#live-demo)
- [Pengembangan Selanjutnya](#pengembangan-selanjutnya)
- [Referensi](#referensi)

---

## Overview

FraudLens adalah aplikasi web untuk mendeteksi kemungkinan penipuan pada transaksi keuangan. Sistem membandingkan dua model deep learning untuk data tabular—**Feedforward Neural Network (FFNN)** dan **TabNet**—kemudian menampilkan probabilitas, keputusan, kontribusi fitur, artefak SHAP, Attention Mask, dan analisis kesalahan.

Konsep antarmuka mengikuti **Forensic Receipt × Kinetic Editorial**: latar kertas struk, tipografi editorial yang tegas, stempel status, simulator transaksi, animasi count-up, threshold interaktif, serta galeri visual eksperimen.

### Tujuan Proyek

- Mendeteksi transaksi yang berpotensi fraud pada data numerik dan kategorikal.
- Membandingkan FFNN dan TabNet dengan metrik yang relevan untuk data tidak seimbang.
- Menjelaskan faktor yang memengaruhi keputusan model melalui XAI.
- Menyediakan demonstrasi model dalam web Flask yang responsif dan interaktif.

## Konteks Akademik

- **Mata Kuliah:** Machine Learning — Semester 7
- **Jenis Proyek:** Final Exam / Final Assignment
- **Topik:** Fraud Detection pada transaksi keuangan
- **Data Type:** Tabular Numerical/Categorical Data
- **Framework Web:** Flask + HTML/CSS/JavaScript custom

## Dataset

### Informasi Dataset

- **Sumber:** [Credit Card Transactions Fraud Detection — Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- **Nama dataset:** Sparkov Fraud Detection
- **File sumber:** `fraudTrain.csv` dan `fraudTest.csv`
- **Jumlah transaksi:** 1.852.394
- **Kolom asli:** 23 kolom
- **Target:** `is_fraud` — Normal (`0`) dan Fraud (`1`)
- **Augmentasi:** Tidak digunakan karena data asli telah memenuhi persyaratan tabular.

### Distribusi Data

| Bagian | Jumlah Data | Fraud Rate | Periode |
|---|---:|---:|---|
| `fraudTrain` | 1.296.675 | 0,5789% | 2019-01 sampai 2020-06 |
| `fraudTest` | 555.719 | 0,3860% | 2020-06 sampai 2020-12 |
| **Total** | **1.852.394** | — | — |

### Pembagian Train/Validation/Test

Notebook menggunakan **time-based split**. Sebanyak 85% bagian awal `fraudTrain` digunakan untuk train, 15% bagian akhirnya untuk validation, sedangkan `fraudTest` digunakan sebagai test pada periode waktu berikutnya.

| Split | Jumlah Data | Fraud Rate |
|---|---:|---:|
| Train | 1.102.173 | 0,5782% |
| Validation | 194.502 | 0,5825% |
| Test | 555.719 | 0,3860% |

Time-based split dipilih agar evaluasi mendekati kondisi deployment: data masa lalu digunakan untuk memprediksi periode berikutnya.

## Feature Engineering dan Preprocessing

16 fitur akhir yang dipakai model:

```text
amt, log_amt, hour_sin, hour_cos, day_of_week, is_night,
age, log_city_pop, distance_km, secs_since_last,
amt_vs_prev_mean, tx_count_24h, amt_sum_24h,
category, gender, state
```

### Feature Engineering

- `log_amt`: transformasi log nominal transaksi.
- `hour_sin` dan `hour_cos`: representasi siklus jam.
- `age`: usia pemilik kartu saat transaksi.
- `distance_km`: jarak haversine ke merchant.
- `secs_since_last`: jeda dari transaksi sebelumnya pada kartu yang sama.
- `amt_vs_prev_mean`: perbandingan nominal dengan rata-rata sebelumnya.
- `tx_count_24h` dan `amt_sum_24h`: frekuensi serta total transaksi 24 jam.

### Pipeline Preprocessing

1. Nilai numerik kosong diisi dengan median train.
2. Fitur numerik distandardisasi menggunakan statistik train.
3. Fitur kategori dikodekan berdasarkan vocabulary train.
4. Kategori tidak dikenal diberi kode `0`.
5. FFNN menerima fitur numerik dan one-hot categorical features.
6. TabNet menerima fitur numerik dan integer-coded categorical features.

Artefak preprocessing berada di `model/preprocessing/preprocessor.joblib`, sedangkan urutan fitur berada di `feature_names.json`.

## Arsitektur Model

### 1. Feedforward Neural Network (FFNN)

FFNN memproses fitur tabular melalui dense neural network. Model memakai one-hot encoding, L2 regularization, dan class weighting.

| Parameter | Nilai |
|---|---:|
| Balancing | SMOTENC |
| L2 | 0,001 |
| Batch size | 2.048 |
| Positive weight | 13,1127 |
| Seed | 42 |

### 2. TabNet

TabNet menggunakan attentive feature selection. Pada setiap decision step, model memilih fitur yang dianggap penting melalui attention mask sehingga interpretasi data tabular lebih mudah dianalisis.

| Parameter | Nilai |
|---|---:|
| `n_d` | 32 |
| `n_steps` | 3 |
| `gamma` | 1,3 |
| `cat_emb_dim` | 3 |
| Categorical dimensions | 15, 3, 52 |
| Seed | 42 |

## Perbandingan Performa

Nilai berikut berasal dari `model/comparison.csv` dan file metrics model.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline LogReg | 0,3614 | 0,9772 | 0,4586 | 0,6098 | 0,5235 | 0,9957 | 0,7886 |
| **FFNN** | **0,9418** | **0,9974** | 0,8850 | **0,8900** | 0,8875 | 0,9991 | 0,7081 |
| **TabNet** | **0,9518** | 0,9967 | **0,9396** | 0,8853 | **0,9117** | **0,9993** | 0,9526 |

### Interpretasi

- TabNet memiliki PR-AUC dan F1-score terbaik.
- TabNet memiliki precision lebih tinggi.
- FFNN memiliki ROC-AUC dan recall yang sedikit lebih tinggi.
- FFNN memiliki inference yang lebih cepat.
- PR-AUC menjadi metrik utama karena fraud adalah kelas minoritas.
- Accuracy tidak digunakan sebagai satu-satunya dasar pemilihan model.

### Eksperimen Peningkatan Model

Eksperimen ditampilkan pada bagian **Laboratorium** di web:

- `balancing.csv`: none, class weight, undersampling, oversampling, dan SMOTENC.
- `capacity_test.csv`: uji label asli versus label acak.
- `signal_test.csv`: perbandingan FFNN, TabNet, Logistic Regression, dan Gradient Boosting.
- `finetuning_log.csv`: pengaruh kapasitas layer, dropout, dan L2 regularization.

## Explainable AI dan Error Analysis

Website menyertakan SHAP global, SHAP lokal TP/FP/TN/FN, TabNet Attention Mask, TabNet Feature Importance, confusion matrix, error analysis graph, dan misclassified samples. Tersedia juga ringkasan kontribusi fitur lokal pada simulator.

Explainability digunakan agar output tidak hanya berupa label `Normal` atau `Fraud`, tetapi juga dapat dianalisis berdasarkan fitur yang mendorong keputusan model.

## Fitur Web

- Hero editorial dan navigasi interaktif.
- Seksi **Cara Kerja Web & Pembuatan Model**.
- Simulator transaksi dengan preset Normal, Fraud Jelas, dan Borderline.
- Input semantik berbahasa Indonesia dengan dropdown kategori, gender, dan negara bagian.
- Threshold slider dari 0,05 sampai 0,95.
- Verdict FFNN dan TabNet secara berdampingan.
- Count-up probabilitas dan stamp `LULUS` / `PERINGATAN FRAUD`.
- Galeri SHAP, Attention, Feature Importance, dan Error Forensics.
- Lightbox gambar dengan zoom dan navigasi.
- Tabel eksperimen langsung dari CSV model.
- REST API Flask untuk metadata, prediksi, eksperimen, dan aset.

## Instalasi

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The pinned dependencies are listed in [`requirements.txt`](requirements.txt). The project uses Python 3.10+ and includes the PDM package manager recommended by the module. To install with PDM, run `pdm install` from the project root.

## Penggunaan

```bash
python app.py
```

Buka `http://127.0.0.1:5000` di browser.

### API Endpoint

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/` | Menampilkan aplikasi web |
| GET | `/api/metadata` | Fitur, opsi input, preset, dataset, model, dan eksperimen |
| GET | `/api/experiments` | Data CSV eksperimen dalam JSON |
| GET | `/api/assets` | Daftar gambar eksperimen |
| POST | `/api/predict` | Prediksi FFNN dan TabNet |

Contoh payload:

```json
{
  "transaction": {
    "amt": 1136.64,
    "log_amt": 7.0367,
    "hour_sin": 0.9437,
    "hour_cos": 0.3309,
    "day_of_week": 2,
    "is_night": 0,
    "age": 43,
    "log_city_pop": 8.0,
    "distance_km": 392.13,
    "secs_since_last": 28385.8,
    "amt_vs_prev_mean": 0.1963,
    "tx_count_24h": 14.95,
    "amt_sum_24h": 4769.13,
    "category": "misc_net",
    "gender": "F",
    "state": "TX"
  },
  "threshold": 0.5
}
```

## Alur Inference

```text
Input / Preset Browser
        ↓
POST /api/predict
        ↓
Preprocessing dari preprocessor.joblib
        ↓
FFNN one-hot pipeline + TabNet categorical pipeline
        ↓
Probabilitas + threshold + kontribusi fitur
        ↓
Verdict UI, count-up, stamp, dan visual XAI
```

Model dimuat secara lazy ketika prediksi pertama dijalankan, sehingga metadata dapat dibuka tanpa langsung memuat seluruh model deep learning.

## Struktur Proyek

```text
DEMOOO/
├── app.py                              # Flask application dan API
├── src/inference.py                    # preprocessing dan inference model
├── templates/index.html                # halaman web utama
├── static/css/style.css                # design system dan animasi
├── static/js/app.js                    # interaksi frontend
├── assets/                             # grafik EDA, XAI, dan error analysis
├── model/                              # model, preprocessing, metrics, dan CSV
├── referensi/README.md                 # contoh dokumentasi awal
├── source_code/                        # notebook training asli
├── design.md                           # blueprint desain dan arsitektur
└── README.md                           # dokumentasi proyek
```

## Teknologi

- Flask
- HTML5, CSS3, dan Vanilla JavaScript
- TensorFlow/Keras
- PyTorch TabNet
- NumPy, pandas, dan joblib
- SHAP
- Matplotlib dan Seaborn

## Live Demo

Aplikasi dapat dijalankan secara lokal menggunakan Flask. Public live demo belum dicantumkan karena URL deployment belum tersedia.

```text
Live Demo: https://frauddec.withnisya.my.id/
```

## Pengembangan Selanjutnya

1. Deploy aplikasi ke Render, Railway, PythonAnywhere, atau VPS.
2. Tambahkan audit log dan autentikasi.
3. Tambahkan monitoring data drift dan recalibration threshold.
4. Tambahkan SHAP live penuh untuk setiap input transaksi.
5. Tambahkan automated tests untuk API dan preprocessing.

## Referensi

- [Fraud Detection Dataset — Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [PyTorch TabNet Documentation](https://dreamquark-ai.github.io/tabnet/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- `source_code/Final_Exam_of_Machine_Learning.ipynb`

## Kontributor

- **Thariq Fadhlurrahman** — Model training, preprocessing, inference engine, web development, dan dokumentasi.

## Lisensi

Proyek ini dibuat untuk kebutuhan akademik. Lisensi dataset dan artefak model mengikuti sumber masing-masing.

---

**Last Updated:** December 2026 · **Version:** 2.0.0

## Deployment Debian

Panduan khusus untuk server pribadi Debian tersedia di [README.DEBIAN.md](README.DEBIAN.md), termasuk konfigurasi Gunicorn, systemd, Nginx reverse proxy, firewall, dan HTTPS.
