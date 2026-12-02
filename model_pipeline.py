import os
import mlflow
import mlflow.sklearn

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Colonnes d'identification sans valeur prédictive (supprimées si présentes)
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "Churn_Prediction"
REGISTERED_MODEL_NAME = "churn_random_forest"


def prepare_data(csv_path, target_col="Exited", test_size=0.2, random_state=42):
    """
    Charge et prétraite les données.

    Args:
        csv_path (str): chemin du fichier CSV.
        target_col (str): nom de la colonne cible.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire (reproductibilité).

    Returns:
        tuple: X_train, X_test, y_train, y_test, preprocessor
               (le préprocesseur est ajusté sur le train uniquement).
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"Colonne cible '{target_col}' absente du dataset.")

    # Nettoyage
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])
    df = df.drop_duplicates().dropna()

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Séparation train / test (stratifiée car classes déséquilibrées)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Prétraitement : encodage des catégorielles + normalisation des numériques
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        sparse_threshold=0,  # sortie dense
    )

    X_train = preprocessor.fit_transform(X_train)  # fit sur le train seulement
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test, preprocessor


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un modèle RandomForest.

    Args:
        X_train: caractéristiques d'entraînement.
        y_train: cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine aléatoire.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    if len(X_train) != len(y_train):
        raise ValueError("X_train et y_train n'ont pas la même taille.")

    model = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue les performances du modèle.

    Returns:
        dict: accuracy, precision, recall, f1 (+ affichage du rapport complet).
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    print("=== Évaluation du modèle ===")
    for name, value in metrics.items():
        print(f"{name:<10}: {value:.4f}")
    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred, zero_division=0))

    return metrics


def save_model(obj, path="model.joblib"):
    """Sauvegarde un objet (modèle, préprocesseur) avec joblib."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    joblib.dump(obj, path)
    print(f"Objet sauvegardé dans : {path}")


def load_model(path="model.joblib"):
    """Charge un objet sauvegardé avec joblib."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    obj = joblib.load(path)
    print(f"Objet chargé depuis : {path}")
    return obj
def predict(model, preprocessor, features: dict):
    """
    Prédit le churn pour un client.

    Args:
        model: modèle entraîné.
        preprocessor: ColumnTransformer ajusté sur le train.
        features (dict): caractéristiques brutes du client.

    Returns:
        tuple: (classe prédite 0/1, probabilité de churn)
    """
    df = pd.DataFrame([features])
    X = preprocessor.transform(df)
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1])
    return pred, proba
def log_run_mlflow(model, metrics, params, preprocessor_path="preprocessor.joblib"):
    """
    Enregistre une exécution dans MLflow : hyperparamètres, métriques,
    modèle et préprocesseur.

    Args:
        model: modèle scikit-learn entraîné.
        metrics (dict): métriques retournées par evaluate_model.
        params (dict): hyperparamètres du modèle.
        preprocessor_path (str): fichier du préprocesseur à joindre en artefact.

    Returns:
        str: identifiant du run MLflow.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="random_forest") as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        if os.path.isfile(preprocessor_path):
            mlflow.log_artifact(preprocessor_path)
        print(f"Run MLflow enregistré : {run.info.run_id}")
        return run.info.run_id
