
"""
Pemilik: Anggota 3. Model LR & KNN beserta interpretasinya.
Anggota lain hanya MEMANGGIL fungsi di sini, tidak mengedit.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src import config


def get_model(model_code: str):
    """
    Mengembalikan model berdasarkan kode model.

    Parameters
    ----------
    model_code : str
        Kode model, yaitu 'lr' atau 'knn'.

    Returns
    -------
    estimator
        Logistic Regression atau KNN.

    Raises
    ------
    ValueError
        Jika kode model tidak dikenali.
    """
    if model_code == "lr":
        return LogisticRegression(max_iter=5000)

    elif model_code == "knn":
        return KNeighborsClassifier()

    else:
        raise ValueError(
            f"Model '{model_code}' tidak dikenal. "
            "Gunakan 'lr' atau 'knn'."
        )


# Grid parameter untuk hyperparameter tuning.
# Semua kunci menggunakan prefix clf__ karena
# model berada pada step bernama 'clf' dalam pipeline.

PARAM_GRIDS: dict[str, dict] = {
    "lr": {
        "clf__C": [0.01, 0.1, 1, 10, 100]
    },

    "knn": {
        "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
        "clf__weights": ["uniform", "distance"]
    }
}


def lr_coefficients(
    pipe,
    feature_names,
    *,
    scenario: str,
    imbalance: str
) -> pd.DataFrame:
    """
    Mengambil koefisien Logistic Regression per kelas dan fitur.

    Parameters
    ----------
    pipe : Pipeline
        Pipeline yang sudah dilatih.
    feature_names : list
        Nama-nama fitur yang digunakan model.
    scenario : str
        Skenario eksperimen.
    imbalance : str
        Metode penanganan imbalance.

    Returns
    -------
    pd.DataFrame
        Tabel koefisien dengan kolom config.IMP_COLUMNS.
    """

    # Mengambil model Logistic Regression dari step clf.
    clf = pipe.named_steps["clf"]

    # Mengambil koefisien dan label kelas.
    coefficients = clf.coef_
    classes = clf.classes_

    # Memastikan jumlah fitur sesuai.
    if len(feature_names) != coefficients.shape[1]:
        raise ValueError(
            "Jumlah feature_names tidak sesuai dengan jumlah "
            "koefisien model."
        )

    # Memastikan jumlah kelas sesuai dengan baris koefisien.
    if len(classes) != coefficients.shape[0]:
        raise ValueError(
            "Jumlah kelas tidak sesuai dengan jumlah baris koefisien."
        )

    rows = []

    # Mengambil koefisien untuk setiap kelas dan fitur.
    for class_idx, class_name in enumerate(classes):
        for feature_idx, feature in enumerate(feature_names):

            rows.append({
                "model": "lr",
                "scenario": scenario,
                "imbalance": imbalance,
                "method": "coef",
                # classes_ berisi kode 0-6; ubah ke nama kelas (Pastry, Z_Scratch, ...)
                "class_name": config.CLASS_NAMES[int(class_name)],
                "feature": feature,
                "importance": float(coefficients[class_idx, feature_idx])
            })

    # Mengembalikan DataFrame sesuai struktur kolom config.
    return pd.DataFrame(rows, columns=config.IMP_COLUMNS)
