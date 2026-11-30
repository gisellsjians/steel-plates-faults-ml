"""
Konfigurasi bersama project Steel Plates Faults.

Pemilik: Anggota 1. Anggota lain hanya MEMBACA file ini; usulan perubahan
disampaikan lewat grup, lalu Anggota 1 yang mengeditnya.

SEMUA notebook dan modul WAJIB mengambil seed, path, daftar fitur, kode model,
dan format hasil dari file ini. Jangan menulis ulang nilai-nilai ini di notebook.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Path (relatif terhadap root repo, jadi aman dipakai di laptop siapa pun)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_TABLES = ROOT / "results" / "tables"
RESULTS_FIGURES = ROOT / "results" / "figures"
RESULTS_MODELS = ROOT / "results" / "models"

RAW_DATA_FILE = DATA_RAW / "Faults.NNA"
RAW_NAMES_FILE = DATA_RAW / "Faults27x7_var"
TRAIN_FILE = DATA_PROCESSED / "train.csv"
TEST_FILE = DATA_PROCESSED / "test.csv"

# ---------------------------------------------------------------------------
# Reproducibility dan pembagian data
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # stratified; test set dibuat SEKALI oleh pemilik data.py
CV_FOLDS = 5              # dipakai untuk tuning dan evaluasi
CV_REPEATS = 3            # evaluasi akhir konfigurasi terbaik: 5 fold x 3 ulangan = 15 skor

# ---------------------------------------------------------------------------
# Target
# Urutan mengikuti urutan kolom asli di UCI. Ejaan "K_Scatch" sengaja
# dipertahankan sesuai dataset asli.
# ---------------------------------------------------------------------------
CLASS_NAMES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
CLASS_TO_CODE = {name: i for i, name in enumerate(CLASS_NAMES)}   # Pastry=0 ... Other_Faults=6
TARGET_COL = "target"            # integer 0-6, dipakai untuk melatih model
TARGET_NAME_COL = "target_name"  # nama kelas, hanya untuk tampilan/grafik

# ---------------------------------------------------------------------------
# Kelompok fitur
# ---------------------------------------------------------------------------
DROP_FEATURES = ["TypeOfSteel_A400"]  # komplemen sempurna dari TypeOfSteel_A300

CONTEXT_FEATURES = [            # konteks produksi, tidak menggambarkan cacat
    "TypeOfSteel_A300",
    "Steel_Plate_Thickness",
    "Length_of_Conveyer",
]

ABS_POSITION_FEATURES = [       # koordinat absolut pada citra/gulungan
    "X_Minimum", "X_Maximum",
    "Y_Minimum", "Y_Maximum",
]

PHYSICAL_FEATURES = [           # ciri cacat itu sendiri
    # ukuran
    "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
    "LogOfAreas", "Log_X_Index", "Log_Y_Index", "SigmoidOfAreas",
    # luminositas
    "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity", "Luminosity_Index",
    # bentuk
    "Empty_Index", "Square_Index", "Edges_X_Index", "Edges_Y_Index",
    "Orientation_Index", "Outside_Global_Index",
    # posisi/ukuran relatif terhadap lebar pelat
    "Edges_Index", "Outside_X_Index",
]

SCENARIOS = {
    "A": PHYSICAL_FEATURES + ABS_POSITION_FEATURES + CONTEXT_FEATURES,  # 26 fitur, semua
    "B": PHYSICAL_FEATURES,                                             # 19 fitur, ciri fisik saja
    "C": CONTEXT_FEATURES,                                              # 3 fitur, konteks saja
    "D": PHYSICAL_FEATURES + ABS_POSITION_FEATURES,                     # 23 fitur, OPSIONAL (analisis sensitivitas)
}
MAIN_SCENARIOS = ["A", "B", "C"]   # wajib untuk semua model; D hanya untuk model terbaik

# Kolom pembentuk label grup produksi (untuk StratifiedGroupKFold)
GROUP_COLS = CONTEXT_FEATURES

# ---------------------------------------------------------------------------
# Kode model, strategi imbalance, dan jenis validasi
# ---------------------------------------------------------------------------
MODELS = ["lr", "knn", "svm", "dt", "rf", "xgb"]
SCALED_MODELS = ["lr", "knn", "svm"]          # hanya model ini yang memakai RobustScaler
IMBALANCE = ["none", "cw", "smote"]           # cw = class_weight="balanced"
INVALID_COMBOS = [("knn", "cw")]              # KNN tidak punya class_weight
CV_TYPES = ["strat", "group"]                 # StratifiedKFold acak vs StratifiedGroupKFold

# Nama step pipeline (dipakai juga di grid hyperparameter: "clf__C", "clf__max_depth", ...)
STEP_SCALER, STEP_SAMPLER, STEP_CLF = "scaler", "sampler", "clf"

# ---------------------------------------------------------------------------
# Metrik dan format tabel hasil
# ---------------------------------------------------------------------------
PRIMARY_METRIC = "f1_macro"   # dipakai untuk tuning dan pemilihan model
METRICS = [
    "accuracy", "balanced_accuracy",
    "f1_macro", "precision_macro", "recall_macro",
    "roc_auc_ovr",            # macro, one-vs-rest; butuh predict_proba
]
META_COLUMNS = ["model", "scenario", "imbalance", "cv_type", "split", "repeat", "fold"]

# Satu baris = satu fold (split="cv") atau satu evaluasi test (split="test", repeat=0, fold=0)
RESULT_COLUMNS = META_COLUMNS + METRICS + ["fit_time_s"]

# Satu baris = satu kelas dalam satu fold
CLASS_RESULT_COLUMNS = META_COLUMNS + ["class_name", "precision", "recall", "f1", "support"]

# Pola nama file (semua huruf kecil kecuali kode skenario)
#   results/tables/cv_rf_B_smote_strat.csv        -> skor per fold
#   results/tables/cvclass_rf_B_smote_strat.csv   -> skor per kelas per fold
#   results/tables/test_rf_B_smote.csv            -> skor data test
#   results/tables/testclass_rf_B_smote.csv       -> skor per kelas data test
#   results/tables/params_rf_B_smote.json         -> hyperparameter terbaik
#   results/models/rf_B_smote.joblib              -> model final (opsional)
#   results/figures/fig04_cm_rf_B_smote.png       -> grafik; angka = nomor notebook
TABLE_PATTERN = "{kind}_{model}_{scenario}_{imbalance}_{cv_type}.csv"   # kind: cv, cvclass
TEST_PATTERN = "{kind}_{model}_{scenario}_{imbalance}.csv"              # kind: test, testclass
PARAMS_PATTERN = "params_{model}_{scenario}_{imbalance}.json"
MODEL_PATTERN = "{model}_{scenario}_{imbalance}.joblib"
FIGURE_PATTERN = "fig{notebook:02d}_{description}.png"

# Tabel importance hasil interpretasi (satu baris = satu fitur untuk satu kelas)
#   method: coef (koefisien LR), mdi (importance DT/RF), perm (permutation), shap
#   results/tables/imp_shap_xgb_B_smote.csv
IMP_PATTERN = "imp_{method}_{model}_{scenario}_{imbalance}.csv"
IMP_COLUMNS = ["model", "scenario", "imbalance", "method", "class_name", "feature", "importance"]
# class_name diisi "all" untuk importance yang tidak dihitung per kelas

# File yang menyediakan model untuk setiap kode
MODEL_OWNER_MODULE = {"lr": "linear", "knn": "linear",
                      "svm": "kernel_tree", "dt": "kernel_tree",
                      "rf": "ensemble", "xgb": "ensemble"}
