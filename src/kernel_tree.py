"""
src/kernel_tree.py — Model SVM (kernel RBF) dan Decision Tree beserta interpretasinya.

Pemilik: Anggota 4. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
Nama fungsi, parameter, dan bentuk output adalah kontrak; jangan diubah tanpa diskusi.

Fungsi kontrak (dipanggil lewat pipeline.py atau langsung):
    get_model(model_code)                         -> estimator sklearn ("svm" / "dt")
    PARAM_GRIDS                                   -> grid tuning berprefix "clf__"
    dt_rules(pipe, feature_names, max_depth)      -> teks aturan if-then (export_text)
    dt_importance(pipe, feature_names, *, scenario, imbalance)
                                                  -> tabel config.IMP_COLUMNS (method="mdi")

Helper tambahan (dipakai notebook 06b, opsional untuk anggota lain):
    dt_leaf_table(pipe, X, y)                     -> satu baris per daun: aturan, kelas, kemurnian
    save_importance(df)                           -> results/tables/imp_{method}_{model}_{scenario}_{imbalance}.csv

Catatan:
- SVM memakai RobustScaler (diatur pipeline.build_pipeline), DT tidak di-scale,
  sehingga ambang pada aturan DT berada di satuan asli fitur.
- probability=True pada SVC wajib agar ROC-AUC (roc_auc_ovr) bisa dihitung.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from src import config

MODEL_CODES = ("svm", "dt")


# ---------------------------------------------------------------------------
# 1. Estimator dan grid hyperparameter
# ---------------------------------------------------------------------------
def get_model(model_code: str):
    """"svm" -> SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    "dt"  -> DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    Kode lain -> ValueError. probability=True wajib untuk ROC-AUC.
    """
    if model_code == "svm":
        return SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    if model_code == "dt":
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    raise ValueError(f"Model {model_code!r} tidak dikenal di kernel_tree.py. Gunakan 'svm' atau 'dt'.")


# Kunci berprefix "clf__"; konvensi membatasi sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    # Usulan awal C = 0,1-100 dan gamma = scale/0,01/0,1/1 (16 kombinasi) diperluas satu
    # langkah ke C = 1000 dan gamma = 10, karena pada run pertama parameter terbaik skenario B
    # dan C menempel di tepi grid (C=100, gamma=1). Total 25 kombinasi, masih di bawah batas
    # sekitar 50 kombinasi per model.
    "svm": {                                   # 5 x 5 = 25 kombinasi
        "clf__C": [0.1, 1, 10, 100, 1000],
        "clf__gamma": ["scale", 0.01, 0.1, 1, 10],
    },
    "dt": {                                    # 5 x 3 x 2 = 30 kombinasi
        "clf__max_depth": [3, 5, 8, 12, None],
        "clf__min_samples_leaf": [1, 5, 10],
        "clf__criterion": ["gini", "entropy"],
    },
}


# ---------------------------------------------------------------------------
# Helper internal
# ---------------------------------------------------------------------------
def _dt_step(pipe) -> DecisionTreeClassifier:
    """Ambil step "clf" dan pastikan isinya Decision Tree yang sudah di-fit."""
    clf = pipe.named_steps[config.STEP_CLF] if hasattr(pipe, "named_steps") else pipe
    if not isinstance(clf, DecisionTreeClassifier):
        raise TypeError(f"Step '{config.STEP_CLF}' bukan DecisionTreeClassifier: {type(clf).__name__}")
    if not hasattr(clf, "tree_"):
        raise ValueError("Decision Tree belum di-fit. Panggil pipe.fit(X_train, y_train) dulu.")
    return clf


def _class_names(clf) -> list[str]:
    """Nama kelas sesuai urutan clf.classes_ (kode target 0-6 -> config.CLASS_NAMES)."""
    return [config.CLASS_NAMES[int(c)] for c in clf.classes_]


def _check_feature_names(clf, feature_names) -> list[str]:
    feature_names = list(feature_names)
    if len(feature_names) != clf.n_features_in_:
        raise ValueError(f"Jumlah feature_names ({len(feature_names)}) tidak sama dengan jumlah fitur "
                         f"yang dipakai model ({clf.n_features_in_}).")
    return feature_names


# ---------------------------------------------------------------------------
# 2. Interpretasi Decision Tree
# ---------------------------------------------------------------------------
def dt_rules(pipe, feature_names, max_depth: int | None = None, *, decimals: int = 3) -> str:
    """Teks aturan if-then dari sklearn.tree.export_text (step "clf").

    max_depth membatasi kedalaman yang DITAMPILKAN (bukan kedalaman model).
    Daun ditulis dengan nama kelas (Pastry, Z_Scratch, ...), bukan kode 0-6.
    """
    clf = _dt_step(pipe)
    kwargs = {"max_depth": max_depth} if max_depth is not None else {"max_depth": 10 ** 6}
    return export_text(clf, feature_names=_check_feature_names(clf, feature_names),
                       class_names=_class_names(clf), decimals=decimals, **kwargs)


def dt_importance(pipe, feature_names, *, scenario: str, imbalance: str) -> pd.DataFrame:
    """feature_importances_ (MDI) Decision Tree dalam format tabel standar.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="mdi", class_name="all",
    diurutkan dari importance terbesar.
    """
    clf = _dt_step(pipe)
    feature_names = _check_feature_names(clf, feature_names)
    df = pd.DataFrame({
        "model": "dt",
        "scenario": scenario,
        "imbalance": imbalance,
        "method": "mdi",
        "class_name": "all",
        "feature": feature_names,
        "importance": clf.feature_importances_,
    }, columns=config.IMP_COLUMNS)
    return df.sort_values("importance", ascending=False, ignore_index=True)


def dt_leaf_table(pipe, X, y, feature_names=None, *, decimals: int = 3) -> pd.DataFrame:
    """Satu baris per daun pohon: aturan lengkap dari akar ke daun dan statistiknya.

    Statistik dihitung dari baris X/y ASLI yang jatuh ke daun (bukan hasil SMOTE),
    sehingga n dan kemurnian bisa dibaca apa adanya walaupun model dilatih dengan
    SMOTE atau class_weight.

    Kolom: leaf_id, depth, rule, predicted (kelas yang diprediksi daun), n,
    n_predicted (jumlah baris kelas predicted di daun), purity (= n_predicted / n),
    recall_share (= porsi seluruh baris kelas predicted yang tertangkap daun ini),
    lalu satu kolom jumlah per kelas.
    """
    clf = _dt_step(pipe)
    feature_names = _check_feature_names(clf, feature_names if feature_names is not None else X.columns)
    names = _class_names(clf)

    # Baris diteruskan lewat step sebelum clf (scaler/sampler "passthrough" untuk dt)
    X_in = X
    for name, step in pipe.steps[:-1] if hasattr(pipe, "steps") else []:
        if step != "passthrough" and hasattr(step, "transform"):
            X_in = step.transform(X_in)
    y_arr = np.asarray(y).astype(int)

    t = clf.tree_
    # Telusuri jalur akar -> daun; simpan batas bawah/atas tiap fitur di sepanjang jalur
    paths: dict[int, dict] = {}
    depth: dict[int, int] = {}
    stack = [(0, {}, 0)]
    while stack:
        node, bounds, d = stack.pop()
        if t.children_left[node] == t.children_right[node]:      # daun
            paths[node], depth[node] = bounds, d
            continue
        f, thr = feature_names[t.feature[node]], float(t.threshold[node])
        lo, hi = bounds.get(f, (None, None))
        left = {**bounds, f: (lo, thr if hi is None else min(hi, thr))}     # f <= thr
        right = {**bounds, f: (thr if lo is None else max(lo, thr), hi)}   # f > thr
        stack.append((t.children_right[node], right, d + 1))
        stack.append((t.children_left[node], left, d + 1))

    def _fmt(v):
        return f"{round(v, decimals):.10g}"

    def _rule(bounds):
        # Syarat ganda pada fitur yang sama digabung, mis. "133.5 < Maximum_of_Luminosity <= 140.5"
        parts = []
        for f, (lo, hi) in bounds.items():
            if lo is not None and hi is not None:
                parts.append(f"{_fmt(lo)} < {f} <= {_fmt(hi)}")
            elif lo is not None:
                parts.append(f"{f} > {_fmt(lo)}")
            else:
                parts.append(f"{f} <= {_fmt(hi)}")
        return " DAN ".join(parts) if parts else "(semua data)"

    leaf_of = clf.apply(X_in)                   # DataFrame tetap DataFrame (nama fitur cocok)
    total_per_class = pd.Series(y_arr).value_counts()
    rows = []
    for leaf, conds in paths.items():
        mask = leaf_of == leaf
        pred = names[int(np.argmax(t.value[leaf][0]))]
        pred_code = config.CLASS_TO_CODE[pred]
        counts = pd.Series(y_arr[mask]).value_counts()
        n = int(mask.sum())
        n_pred = int(counts.get(pred_code, 0))
        row = {"leaf_id": int(leaf), "depth": depth[leaf], "rule": _rule(conds),
               "predicted": pred, "n": n, "n_predicted": n_pred,
               "purity": n_pred / n if n else np.nan,
               "recall_share": n_pred / total_per_class.get(pred_code, np.nan)}
        for code, cname in enumerate(config.CLASS_NAMES):
            row[cname] = int(counts.get(code, 0))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["predicted"] = pd.Categorical(out["predicted"], categories=config.CLASS_NAMES, ordered=True)
    return out.sort_values(["predicted", "n_predicted"], ascending=[True, False],
                           ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Simpan tabel importance
# ---------------------------------------------------------------------------
def save_importance(df: pd.DataFrame):
    """Simpan tabel importance (kolom config.IMP_COLUMNS) ke results/tables/ dengan
    pola config.IMP_PATTERN, mis. imp_mdi_dt_A_cw.csv. Returns path file."""
    if list(df.columns) != config.IMP_COLUMNS:
        raise ValueError(f"Kolom harus {config.IMP_COLUMNS}, didapat {list(df.columns)}")
    meta = {}
    for col in ["model", "scenario", "imbalance", "method"]:
        vals = df[col].unique()
        if len(vals) != 1:
            raise ValueError(f"Kolom {col!r} harus bernilai tunggal, ditemukan {list(vals)}")
        meta[col] = vals[0]
    if meta["model"] not in MODEL_CODES:
        raise ValueError(f"kernel_tree.save_importance hanya untuk {MODEL_CODES}, bukan {meta['model']!r}")
    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_TABLES / config.IMP_PATTERN.format(**meta)
    df.to_csv(path, index=False)
    print(f"[save] {path.relative_to(config.ROOT)}")
    return path
