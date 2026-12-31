
"""
Owner: Member 3. LR & KNN models and their interpretation.
Other members only CALL the functions here; they do not edit them.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src import config


def get_model(model_code: str):
    """
    Return the model for a model code.

    Parameters
    ----------
    model_code : str
        Model code, either 'lr' or 'knn'.

    Returns
    -------
    estimator
        Logistic Regression or KNN.

    Raises
    ------
    ValueError
        If the model code is not recognized.
    """
    if model_code == "lr":
        return LogisticRegression(max_iter=5000)

    elif model_code == "knn":
        return KNeighborsClassifier()

    else:
        raise ValueError(
            f"Model '{model_code}' is not recognized. "
            "Use 'lr' or 'knn'."
        )


# Parameter grids for hyperparameter tuning.
# All keys use the clf__ prefix because
# the model is the pipeline step named 'clf'.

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
    Extract the Logistic Regression coefficients per class and feature.

    Parameters
    ----------
    pipe : Pipeline
        Fitted pipeline.
    feature_names : list
        Names of the features used by the model.
    scenario : str
        Experiment scenario.
    imbalance : str
        Imbalance-handling method.

    Returns
    -------
    pd.DataFrame
        Coefficient table with the columns config.IMP_COLUMNS.
    """

    # Get the Logistic Regression model from the clf step.
    clf = pipe.named_steps["clf"]

    # Get the coefficients and class labels.
    coefficients = clf.coef_
    classes = clf.classes_

    # Check that the number of features matches.
    if len(feature_names) != coefficients.shape[1]:
        raise ValueError(
            "The number of feature_names does not match the number "
            "of model coefficients."
        )

    # Check that the number of classes matches the coefficient rows.
    if len(classes) != coefficients.shape[0]:
        raise ValueError(
            "The number of classes does not match the number of coefficient rows."
        )

    rows = []

    # Collect the coefficient for every class and feature.
    for class_idx, class_name in enumerate(classes):
        for feature_idx, feature in enumerate(feature_names):

            rows.append({
                "model": "lr",
                "scenario": scenario,
                "imbalance": imbalance,
                "method": "coef",
                # classes_ holds the codes 0-6; map them to class names (Pastry, Z_Scratch, ...)
                "class_name": config.CLASS_NAMES[int(class_name)],
                "feature": feature,
                "importance": float(coefficients[class_idx, feature_idx])
            })

    # Return a DataFrame with the column structure from config.
    return pd.DataFrame(rows, columns=config.IMP_COLUMNS)
