import argparse

import numpy as np

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
    log_run_mlflow,
)

ORDER = ["prepare", "train", "evaluate", "save", "load"]


def run_pipeline(
    csv_path,
    target_col="Exited",
    model_path="model.joblib",
    preprocessor_path="preprocessor.joblib",
    n_estimators=100,
    last_step="load",
):
    """
    Exécute les fonctions du pipeline dans l'ordre :
    prepare -> train -> evaluate -> save -> load,
    jusqu'à l'étape `last_step` (par défaut : toutes).
    """
    last = ORDER.index(last_step)

    # 1) PREPARE
    print(">>> [1/5] prepare_data : chargement et prétraitement...")
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        csv_path, target_col=target_col
    )
    print(f"Train : {X_train.shape} | Test : {X_test.shape}")
    if last < 1:
        return

    # 2) TRAIN
    print(">>> [2/5] train_model : entraînement...")
    model = train_model(X_train, y_train, n_estimators=n_estimators)
    print("Modèle entraîné.")
    if last < 2:
        return

    # 3) EVALUATE
    print(">>> [3/5] evaluate_model : évaluation...")
    metrics = evaluate_model(model, X_test, y_test)
    if last < 3:
        return

    # 4) SAVE
    print(">>> [4/5] save_model : sauvegarde...")
    save_model(model, model_path)
    save_model(preprocessor, preprocessor_path)
    log_run_mlflow(model, metrics, model.get_params(), preprocessor_path) 
    if last < 4:
        return

    # 5) LOAD : recharge depuis le disque et vérifie les prédictions
    print(">>> [5/5] load_model : chargement...")
    loaded_model = load_model(model_path)
    load_model(preprocessor_path)
    same = np.array_equal(model.predict(X_test), loaded_model.predict(X_test))
    print(f"Prédictions identiques après chargement : {same}")


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn prediction")
    parser.add_argument(
        "--step",
        choices=ORDER + ["all"],
        default="all",
        help="Dernière étape à exécuter (défaut : all = pipeline complet)",
    )
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Chemin du CSV")
    parser.add_argument("--target", default="Exited", help="Colonne cible")
    parser.add_argument(
        "--model-path", default="model.joblib", help="Fichier du modèle"
    )
    parser.add_argument(
        "--preprocessor-path",
        default="preprocessor.joblib",
        help="Fichier du préprocesseur",
    )
    parser.add_argument("--n-estimators", type=int, default=100, help="Nombre d'arbres")
    return parser.parse_args()


def main():
    args = parse_args()
    last_step = "load" if args.step == "all" else args.step
    run_pipeline(
        args.data,
        target_col=args.target,
        model_path=args.model_path,
        preprocessor_path=args.preprocessor_path,
        n_estimators=args.n_estimators,
        last_step=last_step,
    )


if __name__ == "__main__":
    main()
