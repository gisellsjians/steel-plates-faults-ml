# Konvensi Project

Dokumen ini berisi keputusan bersama yang wajib diikuti semua anggota. Nilai-nilainya tersimpan di `src/config.py`. Perubahan harus disepakati di grup terlebih dahulu.

## 1. Reproducibility dan pembagian data

| Keputusan | Nilai | Alasan |
|---|---|---|
| Random seed | `42` | Dipakai di split, CV, SMOTE, dan semua model agar hasil bisa diulang |
| Split | Stratified 80:20 | Kelas terkecil (Dirtiness, 55 data) masih mendapat sekitar 11 data di test set |
| Pembuatan test set | Sekali, oleh Anggota 1, lalu di-commit | Semua anggota memakai baris yang persis sama |
| CV untuk tuning | Stratified 5-fold | Cukup stabil untuk 1.552 data training dan tidak terlalu berat |
| CV untuk evaluasi akhir | Stratified 5-fold × 3 ulangan (15 skor) | Memberi rata-rata ± standar deviasi yang lebih andal dan memungkinkan uji statistik antar model |
| CV berbasis grup | StratifiedGroupKFold 5-fold | Grup = kombinasi jenis baja, tebal pelat, dan Length_of_Conveyer, untuk menguji apakah performa terlalu optimis |

Data test hanya disentuh sekali di notebook 05 oleh Anggota 6.

## 2. Target

Target disimpan sebagai integer 0–6 di kolom `target`, dengan urutan mengikuti kolom asli UCI: Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults. Nama kelas tersedia di kolom `target_name` untuk grafik. Integer dipakai karena XGBoost mewajibkannya, dan urutan tetap membuat semua confusion matrix bisa dibandingkan langsung. Ejaan `K_Scatch` dipertahankan sesuai dataset asli.

## 3. Skenario fitur

`TypeOfSteel_A400` selalu dibuang karena komplemen sempurna dari `TypeOfSteel_A300`.

| Skenario | Jumlah fitur | Isi | Status |
|---|---|---|---|
| A | 26 | Semua fitur | Wajib |
| B | 19 | Ciri fisik cacat: ukuran, luminositas, bentuk, posisi relatif | Wajib |
| C | 3 | Konteks produksi: jenis baja, tebal pelat, Length_of_Conveyer | Wajib |
| D | 23 | B + koordinat absolut (X/Y Minimum/Maximum) | Opsional, hanya untuk model terbaik |

Koordinat absolut tidak dimasukkan ke skenario B karena nilainya bergantung pada lebar pelat dan posisi sepanjang gulungan, bukan pada cacatnya. Posisi relatif tetap terwakili lewat `Edges_Index` (jarak ke tepi pelat) dan `Outside_X_Index` (lebar cacat relatif terhadap lebar pelat). Uji awal dengan Random Forest menunjukkan koordinat absolut menaikkan Macro-F1 dari sekitar 0,65 menjadi 0,73, jadi pengaruhnya cukup besar untuk dianalisis tersendiri di skenario D.

Catatan: `Edges_Index` dan `Outside_X_Index` memakai Length_of_Conveyer sebagai penyebut, sehingga masih membawa sedikit informasi lebar pelat. Hal ini ditulis sebagai keterbatasan.

## 4. Model, imbalance, dan pipeline

| Kode | Model | Scaling |
|---|---|---|
| `lr` | Logistic Regression | RobustScaler |
| `knn` | KNN | RobustScaler |
| `svm` | SVM (RBF) | RobustScaler |
| `dt` | Decision Tree | Tidak |
| `rf` | Random Forest | Tidak |
| `xgb` | XGBoost | Tidak |

Strategi imbalance: `none`, `cw` (class_weight="balanced"), dan `smote`. KNN tidak punya class_weight, jadi kombinasi `knn` + `cw` tidak dijalankan. Untuk XGBoost, `cw` diterapkan lewat sample_weight.

Pipeline selalu memiliki tiga step bernama `scaler`, `sampler`, dan `clf`. Step yang tidak dipakai diisi `"passthrough"`. Karena nama step tetap, semua grid hyperparameter memakai prefix `clf__`, misalnya `clf__C` atau `clf__max_depth`. SMOTE berada di dalam pipeline sehingga hanya diterapkan pada fold training.

Tuning dilakukan lewat `evaluate.tune()` (GridSearchCV dengan `scoring="f1_macro"` dan `cv=get_cv("strat")`), sehingga semua model di-tuning dengan cara yang sama. Agar adil, setiap model dibatasi sekitar 50 kombinasi hyperparameter.

## 5. Metrik

Metrik utama untuk tuning dan pemilihan model adalah **Macro-F1**, karena memberi bobot sama pada setiap kelas sehingga kelas minoritas tidak tenggelam oleh Other_Faults.

Metrik yang selalu dilaporkan: accuracy, balanced_accuracy, f1_macro, precision_macro, recall_macro, dan roc_auc_ovr (macro, one-vs-rest). Metrik per kelas (precision, recall, F1, support) disimpan di tabel terpisah.

## 6. Format tabel hasil

Semua tabel dibuat lewat `evaluate.py`, jangan disusun manual.

Tabel skor (`cv_...` dan `test_...`), satu baris per fold:

```
model, scenario, imbalance, cv_type, split, repeat, fold,
accuracy, balanced_accuracy, f1_macro, precision_macro, recall_macro, roc_auc_ovr, fit_time_s
```

Tabel per kelas (`cvclass_...` dan `testclass_...`), satu baris per kelas per fold:

```
model, scenario, imbalance, cv_type, split, repeat, fold,
class_name, precision, recall, f1, support
```

Format panjang ini dipilih agar semua file bisa digabung dengan `pd.concat` dan diringkas dengan `groupby` tanpa penyesuaian.

## 7. Penamaan file

| Jenis | Pola | Contoh |
|---|---|---|
| Skor CV | `cv_{model}_{skenario}_{imbalance}_{cv_type}.csv` | `cv_rf_B_smote_strat.csv` |
| Skor CV per kelas | `cvclass_{...}.csv` | `cvclass_rf_B_smote_strat.csv` |
| Skor test | `test_{model}_{skenario}_{imbalance}.csv` | `test_rf_B_smote.csv` |
| Skor test per kelas | `testclass_{...}.csv` | `testclass_rf_B_smote.csv` |
| Hyperparameter terbaik | `params_{model}_{skenario}_{imbalance}.json` | `params_rf_B_smote.json` |
| Model tersimpan | `{model}_{skenario}_{imbalance}.joblib` | `rf_B_smote.joblib` |
| Grafik | `fig{nomor notebook}_{deskripsi}.png` | `fig06_shap_stains_xgb_B.png` |

Semua huruf kecil kecuali kode skenario (A/B/C/D). Gunakan garis bawah, bukan spasi atau tanda hubung.

## 8. Kepemilikan file

Setiap file hanya diedit satu orang. Anggota lain boleh memanggil fungsinya atau membaca hasilnya; kalau butuh perubahan, minta ke pemiliknya.

| Anggota | File |
|---|---|
| 1 | `src/config.py`, `src/data.py`, `src/features.py`, `src/pipeline.py`, `src/dev_stubs.py`, notebook 01, 03, 04d, `README.md`, `data/README.md`, `docs/konvensi.md`, `requirements.txt`, `.gitignore` |
| 2 | Notebook 02 dan 06d, `docs/kamus_variabel.md`, slide final di `reports/slides/` |
| 3 | `src/linear.py` (lr, knn), notebook 04a dan 06a, `docs/meeting_notes.md` |
| 4 | `src/kernel_tree.py` (svm, dt), notebook 04b dan 06b |
| 5 | `src/ensemble.py` (rf, xgb, permutation importance, SHAP), notebook 04c dan 06c |
| 6 | `src/evaluate.py`, notebook 05a dan 05b, `docs/literature_review.md`, laporan di `reports/final-report/` |

Nama fungsi, parameter, dan bentuk output di setiap file adalah kontrak. Isi fungsi boleh diubah pemiliknya kapan saja, tetapi kontraknya hanya boleh diubah lewat diskusi.

Tabel importance hasil interpretasi memakai pola `imp_{method}_{model}_{scenario}_{imbalance}.csv` dengan kolom `model, scenario, imbalance, method, class_name, feature, importance` (method: coef, mdi, perm, shap).

## 9. Lingkungan

Gunakan Python 3.11 atau 3.12 dan instal library dari `requirements.txt` (versi sudah diuji kompatibel bersama). Disarankan memakai virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

Notebook mengimpor modul dengan `from src import config, data, evaluate`. Jalankan Jupyter dari root repo, atau tambahkan root repo ke `sys.path` di sel pertama notebook.

## 10. Keputusan teknis fondasi (Anggota 1)

Hal-hal berikut tidak tertulis di kontrak fungsi, tetapi memengaruhi cara anggota lain memakai fondasi.

| Keputusan | Alasan |
|---|---|
| `make_split()` tidak menimpa `train.csv`/`test.csv` jika isinya akan berbeda; jika sama, tidak terjadi apa-apa | Split hanya boleh ada satu versi. Menjalankan ulang notebook 01 tetap aman |
| `train.csv`/`test.csv` tidak menyimpan index asli baris | Mengikuti kontrak (kolom sama dengan `load_raw()`); kebocoran dicek lewat irisan index sebelum disimpan dan irisan baris sesudahnya |
| Outlier tidak dibuang | Nilai ekstrem luas/luminositas adalah ciri cacat besar. RobustScaler dipakai untuk lr/knn/svm; model pohon tidak sensitif skala |
| `load_raw()` mengganti nama `K_Scratch` menjadi `K_Scatch` jika ada | Jaga-jaga jika ada yang memakai salinan dataset non-UCI (mis. Kaggle) |
| `load_split()` dan `load_groups()` menjalankan assert ringan setiap dipanggil | Jumlah baris (1.552/389), jumlah fitur sesuai skenario, dan target tidak ikut menjadi fitur |
| `get_features()` dan `get_param_grid()` mengembalikan salinan | Mengubah daftar/grid di notebook tidak ikut mengubah `config.py` atau file pemodel |
| `get_param_grid()` menolak kunci tanpa prefix `clf__` | Kesalahan nama parameter langsung terlihat, bukan diam-diam diabaikan GridSearchCV |
| `build_pipeline()` memasang `class_weight="balanced"` dulu, baru `params` | Jika suatu saat `class_weight` ikut di-tuning, nilai hasil tuning yang berlaku |
| `src/dev_stubs.py` (model cadangan) hanya untuk notebook 03 | Uji pipeline bisa jalan sebelum `linear.py`/`kernel_tree.py`/`ensemble.py` selesai. Tidak boleh dipakai untuk hasil laporan |
| Tabel deskriptif notebook 01 diberi awalan `data_` | `data_verifikasi_rumus.csv`, `data_outlier_iqr.csv`, `data_proporsi_kelas.csv`; tidak bentrok dengan pola `cv_/test_/params_/imp_` |
| Label grup produksi dibuat dari data train saja di `load_groups()` | Grup hanya dipakai untuk CV di data train; data test tidak disentuh |
