# Klasifikasi Cacat Permukaan Pelat Baja: Ciri Fisik atau Konteks Produksi?

Final project mata kuliah **Supervised Machine Learning**, Departemen Statistika ITS.

## Pertanyaan utama

> Apakah model mengklasifikasikan cacat berdasarkan **karakteristik fisik cacatnya**, atau berdasarkan
> **konteks produksi** (jenis baja, tebal pelat, lini conveyor)?

Studi terdahulu pada dataset Steel Plates Faults berfokus pada akurasi dan memakai validasi acak.
Project ini menguji apakah fitur konteks produksi bertindak sebagai *shortcut* dengan membandingkan
tiga skenario fitur (A: semua, B: fisik saja, C: konteks saja) dan dua jenis validasi (CV acak vs
CV berbasis grup produksi).

## Anggota

| Anggota | Nama | Peran |
|---|---|---|
| 1 | _(isi)_ | Data & Pipeline |
| 2 | _(isi)_ | EDA & Deskripsi Data |
| 3 | _(isi)_ | Model Linear & Jarak (LR, KNN) |
| 4 | _(isi)_ | Model Kernel & Tree (SVM, DT) |
| 5 | _(isi)_ | Model Ensemble (RF, XGBoost), permutation importance, SHAP |
| 6 | _(isi)_ | Evaluasi & Literatur |

## Instalasi

Butuh Python 3.11 atau 3.12.

```bash
git clone <url-repo>
cd steel-plates-faults-ml
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

Jalankan Jupyter dari root repo (`jupyter lab`). Sel pertama setiap notebook menambahkan root repo
ke `sys.path`, sehingga `from src import config, data` langsung bisa dipakai.

## Memakai data (untuk semua anggota)

```python
from src import data, pipeline, config

X_train, X_test, y_train, y_test = data.load_split("B")   # skenario A/B/C/D
groups = data.load_groups()                                # untuk StratifiedGroupKFold
pipe = pipeline.build_pipeline("rf", "smote")              # model x imbalance
```

`X_test` dan `y_test` hanya boleh dipakai Anggota 6 di notebook 05b.

## Struktur repo

```
data/raw/            Data asli UCI (tidak pernah diubah)
data/processed/      train.csv dan test.csv (dibuat sekali di notebook 01)
src/                 Kode bersama (lihat docs/konvensi.md untuk pemilik tiap file)
notebooks/           Notebook berurutan, lihat di bawah
results/tables/      Tabel hasil CV, test, hyperparameter, importance
results/figures/     Grafik PNG
docs/                Konvensi, kamus variabel, literature review, notulen
reports/             Slide dan laporan akhir
```

## Urutan notebook

| Fase | Notebook | Pemilik | Isi |
|---|---|---|---|
| 1 · Fondasi | `01_data_preparation` | Anggota 1 | Validasi data, verifikasi rumus, split train/test |
| | `02_eda` | Anggota 2 | Profil kelas dan fitur, uji pilot |
| | `03_pipeline` | Anggota 1 | Uji fondasi end-to-end |
| 2 · Pemodelan | `04a_modeling_linear` | Anggota 3 | LR, KNN × A/B/C |
| | `04b_modeling_kernel_tree` | Anggota 4 | SVM, DT × A/B/C |
| | `04c_modeling_ensemble` | Anggota 5 | RF, XGBoost × A/B/C/D |
| | `04d_group_cv` | Anggota 1 | CV acak vs CV berbasis grup produksi |
| 3 · Evaluasi | `05a_cv_summary` | Anggota 6 | Ringkasan CV, uji statistik, pilih konfigurasi |
| | `05b_test_evaluation` | Anggota 6 | Satu-satunya notebook yang membuka data test |
| | `06a`–`06c` | Anggota 3–5 | Interpretasi per model |
| | `06d_sidik_jari` | Anggota 2 | Gabungan interpretasi per jenis cacat |

Notebook 01 dan 03 harus dijalankan (dan lolos) sebelum Fase 2 dimulai.

## Hasil utama

_(Diisi setelah notebook 05b selesai.)_

## Dataset

Steel Plates Faults, UCI Machine Learning Repository, lisensi CC BY 4.0. Lihat `data/README.md`.
