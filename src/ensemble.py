from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def get_model(model_code: str):
    """"rf"  -> RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)
    "xgb" -> XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                           tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1)
    Kode lain -> ValueError.
    """
    # Impor di dalam fungsi: xgboost hanya dimuat saat dibutuhkan, sehingga
    # masalah libomp di Mac tidak menggagalkan `import src.ensemble` untuk rf.
    # Setiap panggilan membuat objek BARU (tidak ada estimator bersama antar pipeline).
    if model_code == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=500,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    if model_code == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"ensemble.py hanya menyediakan 'rf' dan 'xgb', bukan {model_code!r}")


# Kunci berprefix "clf__"; maksimal sekitar 50 kombinasi per model.
PARAM_GRIDS: dict[str, dict] = {
    # 3 x 2 x 2 = 12 kombinasi.
    # max_depth None = pohon penuh (default RF); 10/20 membatasi overfitting.
    # max_features "sqrt" = default klasifikasi; 0.5 = lebih banyak fitur per split,
    #   berguna karena banyak fitur saling berkorelasi (ukuran, luminositas).
    # min_samples_leaf 3 = daun lebih halus untuk kelas kecil (Stains, Dirtiness).
    "rf": {
        "clf__max_depth": [None, 10, 20],
        "clf__max_features": ["sqrt", 0.5],
        "clf__min_samples_leaf": [1, 3],
    },
    # 3 x 2 x 2 x 2 = 24 kombinasi.
    # learning_rate dan n_estimators dituning bersama (tanpa early stopping, agar
    # semua model di-tuning dengan GridSearchCV yang sama lewat evaluate.tune()).
    "xgb": {
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.05, 0.1],
        "clf__n_estimators": [200, 400],
        "clf__subsample": [0.8, 1.0],
    },
}


# ===========================================================================
# Fungsi pembantu (bukan kontrak; boleh dipakai notebook 06c)
# ===========================================================================
TREE_MODELS = ["rf", "xgb"]   # model yang didukung shap.TreeExplainer di file ini


def _cv_strat():
    """Splitter CV acak yang sama dengan evaluate.get_cv("strat").

    SEMENTARA: selama evaluate.py (Anggota 6) masih NotImplementedError, pakai
    StratifiedKFold dengan definisi IDENTIK dengan kontrak get_cv("strat", repeats=1).
    Setelah evaluate.py siap, cabang fallback ini otomatis tidak terpakai.
    """
    from src import evaluate
    try:
        return evaluate.get_cv("strat")
    except NotImplementedError:
        from sklearn.model_selection import StratifiedKFold   # FALLBACK sementara
        return StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def fit_params(model: str, imbalance: str, y) -> dict:
    """Argumen tambahan untuk pipe.fit().

    xgb + cw  -> {"clf__sample_weight": bobot seimbang}, karena build_pipeline()
    sengaja tidak memasang bobot apa pun untuk xgb. Kombinasi lain -> {}.
    Bobot dihitung dari y yang dipakai fit (fold training), bukan dari seluruh data.
    """
    if model == "xgb" and imbalance == "cw":
        from sklearn.utils.class_weight import compute_sample_weight
        return {f"{config.STEP_CLF}__sample_weight": compute_sample_weight("balanced", y)}
    return {}


def fit_full_train(pipe, X, y, model: str, imbalance: str):
    """Melatih SALINAN pipe (clone) pada seluruh data train, termasuk sample_weight
    untuk xgb + cw. Pipe asli tidak diubah. Mengembalikan pipe yang sudah di-fit.
    """
    from sklearn.base import clone
    fitted = clone(pipe)
    fitted.fit(X, y, **fit_params(model, imbalance, y))
    return fitted


def _check_imp(df: pd.DataFrame) -> pd.DataFrame:
    """Pastikan urutan kolom persis config.IMP_COLUMNS dan tidak ada NaN."""
    df = df[config.IMP_COLUMNS].reset_index(drop=True)
    if df["importance"].isna().any():
        raise ValueError("Ada importance NaN")
    return df


def _imp_frame(features, importance, *, model, scenario, imbalance, method,
               class_name="all") -> pd.DataFrame:
    return _check_imp(pd.DataFrame({
        "model": model, "scenario": scenario, "imbalance": imbalance,
        "method": method, "class_name": class_name,
        "feature": list(features), "importance": np.asarray(importance, dtype=float),
    }))


def default_feature_groups(columns) -> dict[str, list[str]]:
    """Kelompok fitur dari config, dipotong ke kolom yang ada di X.
    Kelompok kosong (mis. 'konteks' di skenario B) tidak diikutkan.
    """
    cols = list(columns)
    groups = {
        "konteks": config.CONTEXT_FEATURES,
        "posisi_absolut": config.ABS_POSITION_FEATURES,
        "fisik": config.PHYSICAL_FEATURES,
    }
    groups = {name: [c for c in feats if c in cols] for name, feats in groups.items()}
    return {name: feats for name, feats in groups.items() if feats}


# ===========================================================================
# Permutation importance (semua model)
# ===========================================================================
def permutation_importance_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                              n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance berbasis CV pada data TRAIN (tidak menyentuh test).

    Untuk setiap fold dari evaluate.get_cv("strat"): latih di fold training,
    acak tiap fitur di fold validasi, ukur penurunan Macro-F1, lalu rata-ratakan.
    Bisa dipakai untuk model apa pun.

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="perm", class_name="all".

    Catatan: permutasi dilakukan pada fitur MENTAH (sebelum scaler), dan SMOTE tidak
    berjalan saat predict, sehingga fold validasi tidak pernah tercampur data sintetis.
    importance = rata-rata (antar fold) dari penurunan Macro-F1; bisa sedikit negatif
    untuk fitur yang tidak berguna.
    """
    from sklearn.base import clone
    from sklearn.inspection import permutation_importance

    X = pd.DataFrame(X)
    y = pd.Series(y)
    per_fold = []
    for i_tr, i_va in _cv_strat().split(X, y):
        X_tr, y_tr = X.iloc[i_tr], y.iloc[i_tr]
        X_va, y_va = X.iloc[i_va], y.iloc[i_va]
        fitted = clone(pipe).fit(X_tr, y_tr, **fit_params(model, imbalance, y_tr))
        r = permutation_importance(fitted, X_va, y_va, scoring=config.PRIMARY_METRIC,
                                   n_repeats=n_repeats, random_state=config.RANDOM_STATE)
        per_fold.append(r.importances_mean)
    return _imp_frame(X.columns, np.mean(per_fold, axis=0), model=model, scenario=scenario,
                      imbalance=imbalance, method="perm")


def group_permutation_importance_cv(pipe, X, y, *, model: str, scenario: str, imbalance: str,
                                    n_repeats: int = 10,
                                    feature_groups: dict[str, list[str]] | None = None
                                    ) -> pd.DataFrame:
    """Permutation importance per KELOMPOK fitur, berbasis CV pada data TRAIN.

    Semua kolom dalam satu kelompok diacak BERSAMAAN (satu permutasi indeks baris
    untuk semua kolom kelompok), sehingga model tidak bisa "meminjam" informasi dari
    fitur kembaran yang berkorelasi di kelompok yang sama. Pertanyaan yang dijawab:
    berapa Macro-F1 turun jika seluruh informasi konteks produksi diacak?

    feature_groups : {nama_kelompok: [fitur, ...]}; default default_feature_groups(X.columns)
                     (konteks, posisi_absolut, fisik dari config).

    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="perm_group",
    class_name="all", feature = nama kelompok.
    """
    from sklearn.base import clone
    from sklearn.metrics import get_scorer

    X = pd.DataFrame(X)
    y = pd.Series(y)
    if feature_groups is None:
        feature_groups = default_feature_groups(X.columns)
    unknown = sorted({c for feats in feature_groups.values() for c in feats} - set(X.columns))
    if unknown:
        raise ValueError(f"Fitur kelompok tidak ada di X: {unknown}")
    if not feature_groups:
        raise ValueError("Tidak ada kelompok fitur yang cocok dengan kolom X")

    scorer = get_scorer(config.PRIMARY_METRIC)
    rng = np.random.RandomState(config.RANDOM_STATE)
    drops = {name: [] for name in feature_groups}
    for i_tr, i_va in _cv_strat().split(X, y):
        X_tr, y_tr = X.iloc[i_tr], y.iloc[i_tr]
        X_va, y_va = X.iloc[i_va], y.iloc[i_va]
        fitted = clone(pipe).fit(X_tr, y_tr, **fit_params(model, imbalance, y_tr))
        base = scorer(fitted, X_va, y_va)
        for name, cols in feature_groups.items():
            scores = []
            for _ in range(n_repeats):
                X_perm = X_va.copy()
                idx = rng.permutation(len(X_va))
                X_perm[cols] = X_va[cols].to_numpy()[idx]     # satu permutasi untuk semua kolom
                scores.append(scorer(fitted, X_perm, y_va))
            drops[name].append(base - np.mean(scores))
    return _imp_frame(list(drops), [np.mean(v) for v in drops.values()], model=model,
                      scenario=scenario, imbalance=imbalance, method="perm_group")


# ===========================================================================
# SHAP (rf, xgb)
# ===========================================================================
def _transform_before_clf(pipe, X) -> pd.DataFrame:
    """Lewatkan X melalui semua step sebelum clf, KECUALI sampler (SMOTE tidak
    dipakai saat menjelaskan: SHAP dihitung pada baris asli). Nama kolom dipertahankan.
    """
    Xt = pd.DataFrame(X)
    for _, step in pipe.steps[:-1]:
        if step is None or step == "passthrough" or hasattr(step, "fit_resample"):
            continue
        Xt = pd.DataFrame(step.transform(Xt), columns=Xt.columns, index=Xt.index)
    return Xt


def shap_values_3d(pipe, X, *, model: str):
    """Nilai SHAP mentah berbentuk (n_baris, n_fitur, n_kelas) untuk pipe rf/xgb yang
    SUDAH di-fit (mis. lewat fit_full_train). Menerima format ndarray 3D (shap 0.46)
    maupun list per kelas (versi shap lain).

    Satuan: rf = probabilitas, xgb (multi:softprob) = log-odds/margin. Jangan
    bandingkan besaran rf vs xgb langsung; bandingkan peringkat atau proporsi.

    Returns (sv ndarray, Xt DataFrame yang dijelaskan).
    """
    import shap

    if model not in TREE_MODELS:
        raise ValueError(f"SHAP TreeExplainer hanya untuk {TREE_MODELS}, bukan {model!r}")
    Xt = _transform_before_clf(pipe, X)
    sv = shap.TreeExplainer(pipe.named_steps[config.STEP_CLF]).shap_values(Xt)
    if isinstance(sv, list):                       # format lama: list[n_kelas] of (n, f)
        sv = np.stack([np.asarray(s) for s in sv], axis=-1)
    sv = np.asarray(sv)
    n_cls = len(config.CLASS_NAMES)
    if sv.shape != (len(Xt), Xt.shape[1], n_cls):
        raise ValueError(f"Bentuk SHAP {sv.shape}, seharusnya {(len(Xt), Xt.shape[1], n_cls)}")
    return sv, Xt


def shap_per_class(pipe, X, *, model: str, scenario: str, imbalance: str) -> pd.DataFrame:
    """shap.TreeExplainer untuk rf/xgb yang sudah dilatih pada seluruh data train.

    Ringkas menjadi rata-rata |SHAP| per kelas per fitur.
    Returns DataFrame dengan kolom config.IMP_COLUMNS, method="shap".

    pipe : pipe yang SUDAH di-fit pada seluruh data train (pakai fit_full_train agar
           sample_weight xgb + cw ikut). X : data train ASLI (bukan hasil SMOTE).
    Tidak ada baris class_name="all"; rata-rata antar kelas dihitung di notebook 06d.
    """
    sv, Xt = shap_values_3d(pipe, X, model=model)
    return shap_summary(sv, Xt.columns, model=model, scenario=scenario, imbalance=imbalance)


def shap_summary(sv: np.ndarray, columns, *, model: str, scenario: str,
                 imbalance: str) -> pd.DataFrame:
    """Ringkas nilai SHAP mentah (n, f, n_kelas) dari shap_values_3d() menjadi
    rata-rata |SHAP| per kelas per fitur (format sama dengan shap_per_class).
    Dipakai di 06c agar SHAP RF (lambat) tidak dihitung dua kali untuk tabel dan plot.
    """
    mean_abs = np.abs(sv).mean(axis=0)              # (n_fitur, n_kelas)
    parts = [
        _imp_frame(columns, mean_abs[:, k], model=model, scenario=scenario,
                   imbalance=imbalance, method="shap", class_name=cls)
        for k, cls in enumerate(config.CLASS_NAMES)
    ]
    return _check_imp(pd.concat(parts, ignore_index=True))


def shap_group_share(df_shap: pd.DataFrame,
                     feature_groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Porsi |SHAP| tiap kelompok fitur per kelas (jumlah tiap baris = 1).

    df_shap : output shap_per_class/shap_summary untuk SATU model-skenario-imbalance.
    Returns DataFrame index = class_name (urutan config.CLASS_NAMES), kolom = kelompok.
    Porsi dihitung dari rata-rata |SHAP| sehingga satuan rf (probabilitas) dan xgb
    (log-odds) tidak masalah: yang dibandingkan proporsi, bukan besaran.
    """
    if feature_groups is None:
        feature_groups = default_feature_groups(df_shap["feature"].unique())
    lookup = {f: g for g, feats in feature_groups.items() for f in feats}
    d = df_shap.assign(group=df_shap["feature"].map(lookup).fillna("lainnya"))
    tab = d.pivot_table(index="class_name", columns="group", values="importance", aggfunc="sum")
    tab = tab.div(tab.sum(axis=1), axis=0)
    cols = [g for g in feature_groups if g in tab.columns] + \
           [c for c in tab.columns if c not in feature_groups]
    return tab.reindex(index=config.CLASS_NAMES, columns=cols)


def mdi_importance(pipe, *, model: str, scenario: str, imbalance: str) -> pd.DataFrame:
    """MDI (mean decrease in impurity) dari RandomForest yang SUDAH di-fit.

    Catatan: MDI dihitung di data training (bukan held-out) dan bias ke fitur kontinu
    berkardinalitas tinggi, sehingga fitur konteks yang diskret (TypeOfSteel biner,
    24 nilai tebal) cenderung diremehkan. Pakai hanya sebagai pembanding perm/SHAP.
    Returns DataFrame kolom config.IMP_COLUMNS, method="mdi", class_name="all".
    """
    if model != "rf":
        raise ValueError("mdi_importance hanya untuk rf")
    clf = pipe.named_steps[config.STEP_CLF]
    cols = getattr(clf, "feature_names_in_", None)
    if cols is None:
        raise ValueError("Pipe belum di-fit dengan DataFrame (nama fitur tidak tersedia)")
    return _imp_frame(cols, clf.feature_importances_, model=model, scenario=scenario,
                      imbalance=imbalance, method="mdi")


def shap_direction(pipe, X, *, model: str, scenario: str, imbalance: str,
                   sv: np.ndarray | None = None) -> pd.DataFrame:
    """ARAH pengaruh fitur per kelas: korelasi Spearman antara nilai fitur dan nilai
    SHAP-nya. Positif = nilai fitur tinggi mendorong ke kelas itu; negatif = nilai
    rendah yang mendorong (mis. Stains: area kecil -> SHAP Stains naik -> rho negatif).

    sv : nilai SHAP dari shap_values_3d() jika sudah dihitung (agar tidak dihitung ulang).
    Returns DataFrame kolom config.IMP_COLUMNS, method="shap_dir", importance = rho
    (diisi 0 jika fitur atau SHAP-nya konstan).
    """
    from scipy.stats import spearmanr

    if sv is None:
        sv, Xt = shap_values_3d(pipe, X, model=model)
    else:
        Xt = _transform_before_clf(pipe, X)
    parts = []
    for k, cls in enumerate(config.CLASS_NAMES):
        rho = []
        for j, col in enumerate(Xt.columns):
            x, s = Xt[col].to_numpy(), sv[:, j, k]
            rho.append(0.0 if np.std(x) == 0 or np.std(s) == 0 else spearmanr(x, s)[0])
        parts.append(_imp_frame(Xt.columns, rho, model=model, scenario=scenario,
                                imbalance=imbalance, method="shap_dir", class_name=cls))
    return _check_imp(pd.concat(parts, ignore_index=True))


# ===========================================================================
# Simpan
# ===========================================================================
def save_importance(df: pd.DataFrame):
    """Simpan tabel importance ke config.RESULTS_TABLES / config.IMP_PATTERN.

    model/scenario/imbalance/method diambil dari kolom df (masing-masing harus tunggal).
    Contoh: imp_perm_group_rf_A_none.csv. Returns path file.
    """
    df = _check_imp(df)
    meta = {}
    for col in ["model", "scenario", "imbalance", "method"]:
        vals = df[col].unique()
        if len(vals) != 1:
            raise ValueError(f"Kolom {col!r} harus bernilai tunggal, ditemukan {list(vals)}")
        meta[col] = vals[0]
    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_TABLES / config.IMP_PATTERN.format(**meta)
    df.to_csv(path, index=False)
    return path