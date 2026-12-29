"""
src/config.py — Shared configuration of the Steel Plates Faults project.

Owner: Member 1. Other members only READ this file. Proposed changes are raised
in the group, and Member 1 makes the edit.

ALL notebooks and modules MUST take the seed, paths, feature lists, model codes,
and result formats from this file. Do not redefine these values in a notebook.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to the repo root, so they work on any machine)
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
# Reproducibility and data split
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # stratified; the test set is created ONCE by the owner of data.py
CV_FOLDS = 5              # used for tuning and evaluation
CV_REPEATS = 3            # final evaluation of the best configuration: 5 folds x 3 repeats = 15 scores

# ---------------------------------------------------------------------------
# Target
# The order follows the original UCI column order. The spelling "K_Scatch" is
# kept on purpose, as in the original dataset.
# ---------------------------------------------------------------------------
CLASS_NAMES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
CLASS_TO_CODE = {name: i for i, name in enumerate(CLASS_NAMES)}   # Pastry=0 ... Other_Faults=6
TARGET_COL = "target"            # integer 0-6, used to train the models
TARGET_NAME_COL = "target_name"  # class name, for display and figures only

# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
DROP_FEATURES = ["TypeOfSteel_A400"]  # exact complement of TypeOfSteel_A300

CONTEXT_FEATURES = [            # production context, does not describe the defect
    "TypeOfSteel_A300",
    "Steel_Plate_Thickness",
    "Length_of_Conveyer",
]

ABS_POSITION_FEATURES = [       # absolute coordinates on the image/coil
    "X_Minimum", "X_Maximum",
    "Y_Minimum", "Y_Maximum",
]

PHYSICAL_FEATURES = [           # characteristics of the defect itself
    # size
    "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
    "LogOfAreas", "Log_X_Index", "Log_Y_Index", "SigmoidOfAreas",
    # luminosity
    "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity", "Luminosity_Index",
    # shape
    "Empty_Index", "Square_Index", "Edges_X_Index", "Edges_Y_Index",
    "Orientation_Index", "Outside_Global_Index",
    # position/size relative to the plate width
    "Edges_Index", "Outside_X_Index",
]

SCENARIOS = {
    "A": PHYSICAL_FEATURES + ABS_POSITION_FEATURES + CONTEXT_FEATURES,  # 26 features, all
    "B": PHYSICAL_FEATURES,                                             # 19 features, physical only
    "C": CONTEXT_FEATURES,                                              # 3 features, context only
    "D": PHYSICAL_FEATURES + ABS_POSITION_FEATURES,                     # 23 features, OPTIONAL (sensitivity analysis)
}
MAIN_SCENARIOS = ["A", "B", "C"]   # required for all models; D only for the best model

# Columns that form the production-group label (for StratifiedGroupKFold)
GROUP_COLS = CONTEXT_FEATURES

# ---------------------------------------------------------------------------
# Model codes, imbalance strategies, and validation types
# ---------------------------------------------------------------------------
MODELS = ["lr", "knn", "svm", "dt", "rf", "xgb"]
SCALED_MODELS = ["lr", "knn", "svm"]          # only these models use RobustScaler
IMBALANCE = ["none", "cw", "smote"]           # cw = class_weight="balanced"
INVALID_COMBOS = [("knn", "cw")]              # KNN has no class_weight
CV_TYPES = ["strat", "group"]                 # random StratifiedKFold vs StratifiedGroupKFold

# Pipeline step names (also used in hyperparameter grids: "clf__C", "clf__max_depth", ...)
STEP_SCALER, STEP_SAMPLER, STEP_CLF = "scaler", "sampler", "clf"

# ---------------------------------------------------------------------------
# Metrics and result-table format
# ---------------------------------------------------------------------------
PRIMARY_METRIC = "f1_macro"   # used for tuning and model selection
METRICS = [
    "accuracy", "balanced_accuracy",
    "f1_macro", "precision_macro", "recall_macro",
    "roc_auc_ovr",            # macro, one-vs-rest; requires predict_proba
]
META_COLUMNS = ["model", "scenario", "imbalance", "cv_type", "split", "repeat", "fold"]

# One row = one fold (split="cv") or one test evaluation (split="test", repeat=0, fold=0)
RESULT_COLUMNS = META_COLUMNS + METRICS + ["fit_time_s"]

# One row = one class in one fold
CLASS_RESULT_COLUMNS = META_COLUMNS + ["class_name", "precision", "recall", "f1", "support"]

# File-name patterns (all lowercase except the scenario code)
#   results/tables/cv_rf_B_smote_strat.csv        -> scores per fold
#   results/tables/cvclass_rf_B_smote_strat.csv   -> scores per class per fold
#   results/tables/test_rf_B_smote.csv            -> test-set scores
#   results/tables/testclass_rf_B_smote.csv       -> test-set scores per class
#   results/tables/params_rf_B_smote.json         -> best hyperparameters
#   results/models/rf_B_smote.joblib              -> final model (optional)
#   results/figures/fig04_cm_rf_B_smote.png       -> figure; number = notebook number
TABLE_PATTERN = "{kind}_{model}_{scenario}_{imbalance}_{cv_type}.csv"   # kind: cv, cvclass
TEST_PATTERN = "{kind}_{model}_{scenario}_{imbalance}.csv"              # kind: test, testclass
PARAMS_PATTERN = "params_{model}_{scenario}_{imbalance}.json"
MODEL_PATTERN = "{model}_{scenario}_{imbalance}.joblib"
FIGURE_PATTERN = "fig{notebook:02d}_{description}.png"

# Importance tables from interpretation (one row = one feature for one class)
#   method: coef (LR coefficients), mdi (DT/RF importance), perm (permutation), shap
#   results/tables/imp_shap_xgb_B_smote.csv
IMP_PATTERN = "imp_{method}_{model}_{scenario}_{imbalance}.csv"
IMP_COLUMNS = ["model", "scenario", "imbalance", "method", "class_name", "feature", "importance"]
# class_name is "all" for importance that is not computed per class

# Module that provides the model for each code
MODEL_OWNER_MODULE = {"lr": "linear", "knn": "linear",
                      "svm": "kernel_tree", "dt": "kernel_tree",
                      "rf": "ensemble", "xgb": "ensemble"}
