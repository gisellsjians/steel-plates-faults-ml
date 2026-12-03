"""
Pemilik: Anggota 1. File bantu SEMENTARA untuk menguji pipeline sebelum
linear.py / kernel_tree.py / ensemble.py selesai.

Model cadangan di sini meniru default yang tertulis di docstring kontrak
masing-masing file pemodel. Hanya dipakai di notebook 03 (uji fondasi),
TIDAK boleh dipakai untuk hasil yang masuk laporan.

Contoh:
    from src import dev_stubs, pipeline
    with dev_stubs.use_stub_models():
        pipe = pipeline.build_pipeline("svm", "smote")
"""
from __future__ import annotations

from contextlib import contextmanager

from src import config
from src import pipeline

# File pemodel dianggap "belum siap" jika masih raise NotImplementedError, atau gagal
# diimpor (mis. TypeError karena anotasi `int | None` dijalankan di Python 3.9).
_NOT_READY = (NotImplementedError, ImportError, TypeError, SyntaxError)


def stub_get_model(model_code: str):
    """Estimator default sesuai docstring kontrak file pemodel."""
    if model_code == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=5000)
    if model_code == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier()
    if model_code == "svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE)
    if model_code == "dt":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)
    if model_code == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)
    if model_code == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                             tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1)
    raise ValueError(f"Kode model {model_code!r} tidak dikenal")


def model_source(model_code: str) -> str:
    """'asli' jika file pemodel sudah mengembalikan model, 'stub' jika belum."""
    try:
        # Langsung ke file pemodel, tidak lewat pipeline.get_model yang mungkin sedang di-patch
        pipeline._owner_module(model_code).get_model(model_code)
        return "asli"
    except _NOT_READY as e:
        return "stub" if isinstance(e, NotImplementedError) else f"stub ({type(e).__name__} saat impor)"


@contextmanager
def use_stub_models():
    """Selama blok `with`, pipeline.get_model memakai model asli jika sudah ada
    dan model cadangan jika file pemodel masih `raise NotImplementedError`."""
    original = pipeline.get_model

    def patched(model_code: str):
        try:
            return original(model_code)
        except _NOT_READY:
            return stub_get_model(model_code)

    pipeline.get_model = patched
    try:
        yield
    finally:
        pipeline.get_model = original