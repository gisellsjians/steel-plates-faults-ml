"""
src/evaluate.py — Utilitas evaluasi bersama.

Pemilik: Anggota 6. Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
Semua tabel hasil WAJIB dibuat lewat fungsi ini agar formatnya seragam.
Nama fungsi, parameter, dan bentuk output adalah kontrak; jangan diubah tanpa diskusi.

Semua nilai (seed, fold, kelas, metrik, kolom tabel, pola nama file) diambil
dari src/config.py. Format tabel mengikuti docs/konvensi.md bagian 6 dan 7.

Fungsi kontrak (model/scenario/imbalance WAJIB ditulis sebagai keyword):
    get_cv(cv_type, repeats)
    tune(pipe, param_grid, X, y, *, model, scenario, imbalance) -> (best_params, cv_results)
    compute_metrics(y_true, y_pred, y_proba)                    -> (dict, df_per_kelas)
    evaluate_cv(pipe, X, y, *, model, scenario, imbalance, cv_type, repeats, groups)
                                                                -> (df_fold, df_class)
    evaluate_test(pipe, X_train, y_train, X_test, y_test, *, model, scenario, imbalance)
                                                                -> (df, df_class, y_pred)
    save_results(df, kind)                                      -> path

Argumen tambahan bersifat opsional dan default-nya tidak mengubah kontrak:
    evaluate_cv(..., on_error="raise"), evaluate_test(..., include_train=False,
    save_model=False, return_details=False), get_cv("group", repeats>1).

Helper tambahan:
    load_params(model, scenario, imbalance)       -> 04d, 06c, 05a/05b
    load_results(kind)                            -> 05a
    summarize_cv(df), format_mean_std(summary)    -> 05a
    friedman_wilcoxon(df)                         -> 05a

Contoh di notebook 04x:
    from src import config, data, pipeline, evaluate
    X_tr, _, y_tr, _ = data.load_split("A")          # X_test tidak dipakai di 04x
    pipe = pipeline.build_pipeline("rf", "smote")
    best, _ = evaluate.tune(pipe, pipeline.get_param_grid("rf"), X_tr, y_tr,
                            model="rf", scenario="A", imbalance="smote")
    pipe = pipeline.build_pipeline("rf", "smote", params=best)
    df_fold, df_class = evaluate.evaluate_cv(pipe, X_tr, y_tr,
                                             model="rf", scenario="A", imbalance="smote")
    evaluate.save_results(df_fold, "cv")             # -> cv_rf_A_smote_strat.csv
    evaluate.save_results(df_class, "cvclass")       # -> cvclass_rf_A_smote_strat.csv

Contoh di notebook 04d (CV berbasis grup):
    groups = data.load_groups()
    df_fold, df_class = evaluate.evaluate_cv(pipe, X_tr, y_tr,
                                             model="rf", scenario="A", imbalance="smote",
                                             cv_type="group", groups=groups)
    evaluate.save_results(df_fold, "cv")             # -> cv_rf_A_smote_group.csv
"""
from __future__ import annotations

import json
import time
import warnings
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils.class_weight import compute_sample_weight

from src import config

LABELS = list(range(len(config.CLASS_NAMES)))   # target 0-6, urutan config.CLASS_NAMES
CV_KINDS = ("cv", "cvclass")                      # pola config.TABLE_PATTERN
TEST_KINDS = ("test", "testclass")                # pola config.TEST_PATTERN


# ---------------------------------------------------------------------------
# 1. Skema CV
# ---------------------------------------------------------------------------
class RepeatedStratifiedGroupKFold:
    """StratifiedGroupKFold yang diulang dengan seed berbeda (RANDOM_STATE + r).

    sklearn tidak menyediakan versi berulang. Dipakai agar CV grup (04d) juga
    menghasilkan 15 skor, sehingga sebanding dengan CV acak 5 fold x 3 ulangan.
    """

    def __init__(self, n_splits=config.CV_FOLDS, n_repeats=1, random_state=config.RANDOM_STATE):
        self.n_splits, self.n_repeats, self.random_state = n_splits, n_repeats, random_state

    def split(self, X, y, groups):
        for r in range(self.n_repeats):
            cv = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True,
                                      random_state=self.random_state + r)
            yield from cv.split(X, y, groups)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats


def get_cv(cv_type: str = "strat", repeats: int = 1):
    """Objek CV, selalu config.CV_FOLDS (5) fold dan seed config.RANDOM_STATE (42).

    cv_type="strat", repeats=1  -> StratifiedKFold (dipakai tune())
    cv_type="strat", repeats>1  -> RepeatedStratifiedKFold (evaluasi, 5 x 3)
    cv_type="group", repeats=1  -> StratifiedGroupKFold(shuffle=True)
    cv_type="group", repeats>1  -> StratifiedGroupKFold diulang dengan seed 42, 43, ...
                                   (tambahan agar CV grup juga 15 skor; butuh groups)
    Untuk tuning (GridSearchCV) gunakan get_cv("strat", repeats=1).
    """
    if cv_type not in config.CV_TYPES:
        raise ValueError(f"cv_type {cv_type!r} tidak dikenal. Pilihan: {config.CV_TYPES}")
    if repeats < 1:
        raise ValueError("repeats minimal 1")
    if cv_type == "strat":
        if repeats == 1:
            return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                                   random_state=config.RANDOM_STATE)
        return RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=repeats,
                                       random_state=config.RANDOM_STATE)
    if repeats == 1:
        return StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True,
                                    random_state=config.RANDOM_STATE)
    return RepeatedStratifiedGroupKFold(n_splits=config.CV_FOLDS, n_repeats=repeats,
                                        random_state=config.RANDOM_STATE)


# ---------------------------------------------------------------------------
# Helper internal
# ---------------------------------------------------------------------------
def _fit_params(model: str, imbalance: str, y) -> dict:
    """xgb tidak punya class_weight; untuk xgb + cw dipakai sample_weight seimbang
    (lihat pipeline.build_pipeline dan konvensi bagian 4)."""
    if model == "xgb" and imbalance == "cw":
        return {f"{config.STEP_CLF}__sample_weight":
                compute_sample_weight("balanced", np.asarray(y))}
    return {}


def _predict_proba(est, X):
    """Probabilitas dengan kolom diurutkan sesuai LABELS; None jika tidak tersedia."""
    try:
        proba = est.predict_proba(X)
    except (AttributeError, NotImplementedError):
        return None
    classes = [int(c) for c in getattr(est, "classes_", LABELS)]
    out = np.zeros((proba.shape[0], len(LABELS)))
    for j, c in enumerate(classes):
        out[:, LABELS.index(c)] = proba[:, j]
    return out


def _to_builtin(obj):
    """Ubah tipe numpy menjadi tipe Python agar bisa ditulis ke JSON."""
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


def _params_path(model, scenario, imbalance):
    return config.RESULTS_TABLES / config.PARAMS_PATTERN.format(
        model=model, scenario=scenario, imbalance=imbalance)


# ---------------------------------------------------------------------------
# 2. Tuning
# ---------------------------------------------------------------------------
def tune(pipe, param_grid: dict, X, y, *, model: str, scenario: str, imbalance: str,
         n_jobs: int = -1, verbose: int = 0, save: bool = True):
    """GridSearchCV dengan scoring=config.PRIMARY_METRIC dan cv=get_cv("strat"),
    lalu simpan parameter terbaik ke results/tables/params_{model}_{scenario}_{imbalance}.json.

    Isi JSON = dict best_params SAJA (tanpa metadata), karena notebook 04b/04c/04d
    membacanya dengan json.loads(...) lalu langsung memberikannya ke build_pipeline().

    Returns
    -------
    (best_params, cv_results)
        best_params : dict berprefix "clf__", siap untuk
                      pipeline.build_pipeline(model, imbalance, params=best_params)
        cv_results  : DataFrame cv_results_ GridSearchCV, urut rank_test_score
    """
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=config.PRIMARY_METRIC,
        cv=get_cv("strat"),
        n_jobs=n_jobs,
        refit=False,
        verbose=verbose,
        error_score="raise",
    )
    t0 = time.perf_counter()
    gs.fit(X, y, **_fit_params(model, imbalance, y))
    elapsed = time.perf_counter() - t0

    best_params = _to_builtin(gs.best_params_)
    n_candidates = len(gs.cv_results_["params"])
    if n_candidates > 60:
        warnings.warn(f"{model}: {n_candidates} kombinasi grid; konvensi membatasi sekitar 50.")

    if save:
        path = _params_path(model, scenario, imbalance)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2, ensure_ascii=False)
        print(f"[tune] {model}/{scenario}/{imbalance}: {config.PRIMARY_METRIC}="
              f"{gs.best_score_:.4f} ({n_candidates} kombinasi, {elapsed:.1f}s) -> {path.name}")
    cv_results = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    return best_params, cv_results


def load_params(model: str, scenario: str, imbalance: str) -> dict:
    """Baca params_{model}_{scenario}_{imbalance}.json -> dict berprefix "clf__",
    siap untuk pipeline.build_pipeline(model, imbalance, params=...)."""
    path = _params_path(model, scenario, imbalance)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} belum ada. Pemilik model perlu menjalankan tune() "
                                "dan push hasilnya.")
    with open(path, encoding="utf-8") as f:
        params = json.load(f)
    if "best_params" in params:          # jaga-jaga format lama yang berisi metadata
        params = params["best_params"]
    return params


# ---------------------------------------------------------------------------
# 3. Metrik
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba=None) -> tuple[dict, pd.DataFrame]:
    """Hitung config.METRICS dan metrik per kelas.

    Returns
    -------
    overall   : dict berisi tepat config.METRICS (roc_auc_ovr = NaN jika y_proba None)
    per_class : DataFrame kolom class_name, precision, recall, f1, support
                (7 baris, urutan config.CLASS_NAMES)
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # kelas yang tidak pernah diprediksi -> 0
        overall = {
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            "precision_macro": precision_score(y_true, y_pred, labels=LABELS,
                                               average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, labels=LABELS,
                                         average="macro", zero_division=0),
            "roc_auc_ovr": np.nan,
        }
        if y_proba is not None:
            try:
                overall["roc_auc_ovr"] = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average="macro", labels=LABELS)
            except ValueError:   # mis. ada kelas yang tidak muncul di fold validasi grup
                pass
        p, r, f, s = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, zero_division=0)

    overall = {m: float(overall[m]) for m in config.METRICS}
    per_class = pd.DataFrame({
        "class_name": config.CLASS_NAMES,
        "precision": p, "recall": r, "f1": f, "support": s.astype(int),
    })
    return overall, per_class


# ---------------------------------------------------------------------------
# 4. Evaluasi CV (data train saja)
# ---------------------------------------------------------------------------
def evaluate_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                cv_type: str = "strat", repeats: int = config.CV_REPEATS,
                groups=None, on_error: str = "raise",
                verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluasi CV untuk satu konfigurasi yang SUDAH di-tuning; default 5 fold x 3 ulangan.
    Data test TIDAK boleh dimasukkan ke fungsi ini.

    Tiap fold: clone pipeline -> fit di fold training (SMOTE hanya di sini karena
    berada di dalam pipeline; xgb + cw diberi sample_weight) -> prediksi fold
    validasi -> catat metrik dan waktu fit.

    cv_type="group" butuh groups=data.load_groups() (notebook 04d).
    on_error="nan": fold yang gagal di-fit (mis. SMOTE kekurangan sampel kelas
    minoritas pada CV grup) dicatat NaN dengan peringatan, bukan menghentikan run.

    Returns
    -------
    df_fold  : kolom config.RESULT_COLUMNS, satu baris per fold (split="cv")
    df_class : kolom config.CLASS_RESULT_COLUMNS, satu baris per kelas per fold
    """
    if on_error not in ("raise", "nan"):
        raise ValueError("on_error harus 'raise' atau 'nan'")
    y = np.asarray(y).astype(int)
    cv = get_cv(cv_type, repeats)
    if cv_type == "group":
        if groups is None:
            raise ValueError("cv_type='group' membutuhkan groups=data.load_groups()")
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError(f"Panjang groups ({len(groups)}) != panjang y ({len(y)})")
        splits = cv.split(X, y, groups)
    else:
        splits = cv.split(X, y)

    fold_rows, class_frames = [], []
    for i, (tr, va) in enumerate(splits):
        meta = {"model": model, "scenario": scenario, "imbalance": imbalance,
                "cv_type": cv_type, "split": "cv",
                "repeat": i // config.CV_FOLDS + 1, "fold": i % config.CV_FOLDS + 1}
        X_tr, X_va, y_tr, y_va = _rows(X, tr), _rows(X, va), y[tr], y[va]

        est = clone(pipe)
        t0 = time.perf_counter()
        try:
            est.fit(X_tr, y_tr, **_fit_params(model, imbalance, y_tr))
        except ValueError as e:
            if on_error == "raise":
                raise
            warnings.warn(f"[cv] {model}/{scenario}/{imbalance} repeat {meta['repeat']} "
                          f"fold {meta['fold']} gagal di-fit: {e}")
            fold_rows.append({**meta, **{m: np.nan for m in config.METRICS}, "fit_time_s": np.nan})
            continue
        fit_time = time.perf_counter() - t0

        overall, per_class = compute_metrics(y_va, est.predict(X_va), _predict_proba(est, X_va))
        fold_rows.append({**meta, **overall, "fit_time_s": fit_time})
        class_frames.append(per_class.assign(**meta))

    df_fold = pd.DataFrame(fold_rows, columns=config.RESULT_COLUMNS)
    df_class = (pd.concat(class_frames, ignore_index=True)[config.CLASS_RESULT_COLUMNS]
                if class_frames else pd.DataFrame(columns=config.CLASS_RESULT_COLUMNS))
    if verbose:
        m = config.PRIMARY_METRIC
        n_fail = int(df_fold[m].isna().sum())
        fail = f", {n_fail} fold gagal" if n_fail else ""
        print(f"[cv] {model}/{scenario}/{imbalance} ({cv_type}, {len(df_fold)} fold{fail}): "
              f"{m} = {df_fold[m].mean():.4f} ± {df_fold[m].std():.4f}")
    return df_fold, df_class


# ---------------------------------------------------------------------------
# 5. Evaluasi test — HANYA dipanggil di notebook 05b oleh Anggota 6
# ---------------------------------------------------------------------------
def evaluate_test(pipe, X_train, y_train, X_test, y_test, *,
                  model: str, scenario: str, imbalance: str,
                  include_train: bool = False, save_model: bool = False,
                  return_details: bool = False, verbose: bool = True):
    """Melatih ulang pada seluruh data train lalu menguji SEKALI pada data test.
    Hanya dijalankan oleh Anggota 6 di notebook 05b.

    Returns (kontrak)
    -------
    (df_test, df_class, y_pred)
        df_test  : kolom config.RESULT_COLUMNS, split="test", repeat=0, fold=0,
                   cv_type="none"
        df_class : kolom config.CLASS_RESULT_COLUMNS (7 baris)
        y_pred   : array prediksi data test (untuk confusion matrix)

    Opsi tambahan (default mati, jadi kontrak tidak berubah):
        include_train=True  -> df juga memuat baris split="train" (skor di data
                               train) untuk perbandingan train vs test
        save_model=True     -> simpan pipeline terlatih ke results/models/
        return_details=True -> elemen ke-4: dict y_true, y_proba, estimator
    """
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)

    est = clone(pipe)
    t0 = time.perf_counter()
    est.fit(X_train, y_train, **_fit_params(model, imbalance, y_train))
    fit_time = time.perf_counter() - t0

    rows, class_frames, details = [], [], {"estimator": est}
    splits = [("test", X_test, y_test)]
    if include_train:
        splits.insert(0, ("train", X_train, y_train))
    for split, Xs, ys in splits:
        y_pred, y_proba = est.predict(Xs), _predict_proba(est, Xs)
        overall, per_class = compute_metrics(ys, y_pred, y_proba)
        meta = {"model": model, "scenario": scenario, "imbalance": imbalance,
                "cv_type": "none", "split": split, "repeat": 0, "fold": 0}
        rows.append({**meta, **overall, "fit_time_s": fit_time})
        class_frames.append(per_class.assign(**meta))
        if split == "test":
            y_pred_test = np.asarray(y_pred).astype(int)
            details.update(y_true=ys, y_proba=y_proba)

    df_test = pd.DataFrame(rows, columns=config.RESULT_COLUMNS)
    df_class = pd.concat(class_frames, ignore_index=True)[config.CLASS_RESULT_COLUMNS]

    if save_model:
        config.RESULTS_MODELS.mkdir(parents=True, exist_ok=True)
        path = config.RESULTS_MODELS / config.MODEL_PATTERN.format(
            model=model, scenario=scenario, imbalance=imbalance)
        joblib.dump(est, path)
        print(f"[model] {path.relative_to(config.ROOT)}")

    if verbose:
        m = config.PRIMARY_METRIC
        sc = df_test.set_index("split")[m]
        txt = ", ".join(f"{k}={v:.4f}" for k, v in sc.items())
        print(f"[test] {model}/{scenario}/{imbalance}: {m} {txt}")
    if return_details:
        return df_test, df_class, y_pred_test, details
    return df_test, df_class, y_pred_test


# ---------------------------------------------------------------------------
# 6. Simpan & baca hasil
# ---------------------------------------------------------------------------
def save_results(df: pd.DataFrame, kind: str):
    """Simpan tabel ke results/tables/ dengan nama sesuai pola di config.

    kind "cv"/"cvclass"     -> config.TABLE_PATTERN, mis. cv_rf_B_smote_strat.csv
    kind "test"/"testclass" -> config.TEST_PATTERN,  mis. test_rf_B_smote.csv

    model, scenario, imbalance (dan cv_type untuk cv) dibaca dari kolom df,
    jadi df harus berisi satu konfigurasi saja.
    """
    if kind not in CV_KINDS + TEST_KINDS:
        raise ValueError(f"kind {kind!r} tidak dikenal. Pilihan: {CV_KINDS + TEST_KINDS}")
    expected = config.CLASS_RESULT_COLUMNS if kind.endswith("class") else config.RESULT_COLUMNS
    if list(df.columns) != expected:
        raise ValueError(f"Kolom df tidak sesuai format {kind}. Gunakan output evaluate_cv/"
                         f"evaluate_test tanpa diubah.\nDiharapkan: {expected}\nDidapat: {list(df.columns)}")

    keys = ["model", "scenario", "imbalance"] + (["cv_type"] if kind in CV_KINDS else [])
    vals = {}
    for k in keys:
        uniq = df[k].unique()
        if len(uniq) != 1:
            raise ValueError(f"df berisi lebih dari satu nilai {k}: {list(uniq)}. "
                             "Simpan satu konfigurasi per file.")
        vals[k] = uniq[0]

    pattern = config.TABLE_PATTERN if kind in CV_KINDS else config.TEST_PATTERN
    path = config.RESULTS_TABLES / pattern.format(kind=kind, **vals)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[save] {path.relative_to(config.ROOT)}")
    return path


def load_results(kind: str = "cv", cv_type: str | None = None) -> pd.DataFrame:
    """Gabungkan semua results/tables/{kind}_*.csv (untuk 05a/05b).

    load_results("cv")                  -> semua cv_*.csv (strat dan group)
    load_results("cv", cv_type="strat") -> hanya cv_*_strat.csv
    load_results("cvclass")             -> semua cvclass_*.csv
    """
    if kind not in CV_KINDS + TEST_KINDS:
        raise ValueError(f"kind {kind!r} tidak dikenal. Pilihan: {CV_KINDS + TEST_KINDS}")
    pattern = f"{kind}_*_{cv_type}.csv" if cv_type else f"{kind}_*.csv"
    files = sorted(config.RESULTS_TABLES.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Tidak ada file {pattern} di {config.RESULTS_TABLES}")
    return pd.concat([pd.read_csv(fp) for fp in files], ignore_index=True)


# ---------------------------------------------------------------------------
# 7. Ringkasan & uji statistik (notebook 05a, tanpa data test)
# ---------------------------------------------------------------------------
def summarize_cv(df_cv: pd.DataFrame, metrics=None,
                 by=("model", "scenario", "imbalance", "cv_type")) -> pd.DataFrame:
    """Rata-rata, std, dan jumlah fold per kombinasi (default model x skenario x imbalance x cv_type)."""
    metrics = list(metrics or config.METRICS + ["fit_time_s"])
    agg = df_cv.groupby(list(by))[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_folds"] = df_cv.groupby(list(by))[config.PRIMARY_METRIC].count()
    return agg.reset_index()


def format_mean_std(summary: pd.DataFrame, metric: str = config.PRIMARY_METRIC,
                    index="model", columns="scenario", decimals: int = 3) -> pd.DataFrame:
    """Tabel siap-laporan berisi 'mean ± std', mis. Macro-F1 model x skenario.

    summary harus sudah berisi satu baris per (index, columns), misalnya hasil
    summarize_cv yang difilter ke konfigurasi imbalance terbaik tiap model.
    """
    fmt = f"{{:.{decimals}f}}"
    s = summary.copy()
    s["cell"] = s[f"{metric}_mean"].map(fmt.format) + " ± " + s[f"{metric}_std"].map(fmt.format)
    keys = ([index] if isinstance(index, str) else list(index)) + \
           ([columns] if isinstance(columns, str) else list(columns))
    if s.duplicated(subset=keys).any():
        raise ValueError("Ada lebih dari satu baris per sel; filter summary terlebih dahulu.")
    return s.pivot(index=index, columns=columns, values="cell")


def friedman_wilcoxon(df_cv: pd.DataFrame, metric: str = config.PRIMARY_METRIC,
                      group_col: str = "model", correction: str = "holm"):
    """Uji Friedman, lalu Wilcoxon signed-rank berpasangan, pada skor per fold.

    df_cv harus difilter dulu ke SATU konfigurasi per nilai group_col dan satu
    cv_type (mis. skenario A, cv_type="strat", imbalance terbaik tiap model),
    sehingga setiap kelompok punya 15 skor pada (repeat, fold) yang sama.
    Karena semua pemodel memakai get_cv dengan seed yang sama, pembagian
    foldnya identik dan uji berpasangan sah.

    Returns
    -------
    friedman : dict statistic, p_value, k (jumlah kelompok), n (jumlah fold)
    pairwise : DataFrame a, b, median_diff (a - b), statistic, p_value, p_adj, significant
    """
    from scipy.stats import friedmanchisquare, wilcoxon

    if df_cv.duplicated(subset=[group_col, "repeat", "fold"]).any():
        raise ValueError(f"Ada lebih dari satu skor per ({group_col}, repeat, fold). Filter df_cv "
                         "ke satu skenario, satu cv_type, dan satu imbalance per kelompok.")
    wide = df_cv.pivot(index=["repeat", "fold"], columns=group_col, values=metric)
    if wide.isna().any().any():
        raise ValueError("Ada skor yang hilang/NaN; semua kelompok harus punya fold yang sama.")
    if wide.shape[1] < 3:
        raise ValueError("Uji Friedman butuh minimal 3 kelompok.")

    stat, p = friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    friedman = {"statistic": float(stat), "p_value": float(p),
                "k": int(wide.shape[1]), "n": int(wide.shape[0])}

    rows = []
    for a, b in combinations(wide.columns, 2):
        diff = wide[a] - wide[b]
        if np.allclose(diff, 0):
            w, pw = np.nan, 1.0
        else:
            res = wilcoxon(wide[a], wide[b], zero_method="wilcox")
            w, pw = float(res.statistic), float(res.pvalue)
        rows.append({"a": a, "b": b, "median_diff": float(diff.median()),
                     "statistic": w, "p_value": pw})
    pairwise = pd.DataFrame(rows)
    pairwise["p_adj"] = _adjust_p(pairwise["p_value"].to_numpy(), correction)
    pairwise["significant"] = pairwise["p_adj"] < 0.05
    return friedman, pairwise


def _adjust_p(p, method: str = "holm"):
    """Koreksi perbandingan berganda: 'holm' (default), 'bonferroni', atau 'none'."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if method == "none" or m == 0:
        return p
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method == "holm":
        adj, running = np.empty(m), 0.0
        for rank, idx in enumerate(np.argsort(p)):
            running = max(running, (m - rank) * p[idx])
            adj[idx] = min(running, 1.0)
        return adj
    raise ValueError(f"Metode koreksi {method!r} tidak dikenal")
