import os   
import shutil
import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    log_run_mlflow,
    prepare_data,
    save_model,
    train_model,
)

# Seuls ces fichiers sont analysés (qualité / sécurité) : évite de scanner venv/
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

CSV_PATH = "Churn_Modelling.csv"
TARGET = "Exited"
MODEL_PATH = "model.joblib"
PREPROCESSOR_PATH = "preprocessor.joblib"
REPO_URL = os.getenv("REPO_URL", "https://github.com/eyakrifi/ML_Project.git")   # <- à ajouter
REPO_DIR = os.getenv("REPO_DIR", "projet_recupere") 
TEST_CODE = """import numpy as np
import pytest

from model_pipeline import prepare_data, train_model


def test_train_model_predicts_binary_labels():
    rng = np.random.RandomState(0)
    X = rng.rand(50, 4)
    y = rng.randint(0, 2, 50)
    model = train_model(X, y, n_estimators=5)
    assert set(model.predict(X)) <= {0, 1}


def test_train_model_size_mismatch():
    with pytest.raises(ValueError):
        train_model(np.zeros((3, 2)), np.zeros(2))


def test_prepare_data_missing_file():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")
"""


def run_cmd(cmd, check=True):
    """Exécute une commande et logge la sortie."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if check and result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


# ------------------------------------------------------------------ TASKS
@task(name="install")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="format")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="quality")
def check_quality():
    # check=False : on affiche les alertes sans bloquer le pipeline
    run_cmd(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *FILES],
        check=False,
    )


@task(name="security")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *FILES], check=False)


@task(name="clean")
def clean_artifacts():
    logger = get_run_logger()
    for fichier in (MODEL_PATH, PREPROCESSOR_PATH, ".coverage"):
        p = Path(fichier)
        if p.exists():
            p.unlink()
            logger.info("Supprimé : %s", fichier)
    for dossier in ("__pycache__", ".pytest_cache"):
        p = Path(dossier)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            logger.info("Supprimé : %s", dossier)


@task(name="unit-tests")
def run_unit_tests():
    test_file = Path("tests/test_model_pipeline.py")
    if not test_file.exists():
        test_file.parent.mkdir(exist_ok=True)
        test_file.write_text(TEST_CODE)
    run_cmd([sys.executable, "-m", "pytest", "-q", "tests"])


@task(name="prepare-data")
def prepare_data_task():
    # (X_train, X_test, y_train, y_test, preprocessor)
    return prepare_data(CSV_PATH, target_col=TARGET)


@task(name="train-model")
def train_model_task(data):
    X_train, _, y_train, _, _ = data
    return train_model(X_train, y_train)


@task(name="save-model")
def save_model_task(model, data):
    preprocessor = data[4]
    save_model(model, MODEL_PATH)
    save_model(preprocessor, PREPROCESSOR_PATH)


@task(name="load-model")
def load_model_task():
    return load_model(MODEL_PATH)


@task(name="evaluate-model")
def evaluate_model_task(model, data):
    _, X_test, _, y_test, _ = data
    return evaluate_model(model, X_test, y_test)

@task(name="clone-repo")
def clone_repo():
    if Path(REPO_DIR, ".git").exists():
        run_cmd(["git", "-C", REPO_DIR, "pull"])
    else:
        run_cmd(["git", "clone", REPO_URL, REPO_DIR])
@task(name="run-api")
def run_api():
    logger = get_run_logger()
    logger.info("Démarrage de FastAPI sur http://127.0.0.1:8000/docs")
    # subprocess.run direct (et non run_cmd) : le serveur tourne en continu,
    # run_cmd attendrait la fin du processus avant d'afficher les logs.
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        check=True,
    )
@task(name="mlflow-tracking")
def track_mlflow_task(model, data):
    _, X_test, _, y_test, _ = data
    metrics = evaluate_model(model, X_test, y_test)
    return log_run_mlflow(model, metrics, model.get_params(), PREPROCESSOR_PATH)


@task(name="mlflow-ui")
def run_mlflow_ui():
    # subprocess.run direct : l'interface tourne en continu
    subprocess.run(
        [
            sys.executable, "-m", "mlflow", "ui",
            "--backend-store-uri", "sqlite:///mlflow.db",
            "--host", "0.0.0.0", "--port", "5000",
        ],
        check=True,
    )
# ------------------------------------------------------------------ FLOWS
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model, data)
    track_mlflow_task(model, data)


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="clean")
def clean_flow():
    clean_artifacts()

@flow(name="mlflow")
def mlflow_flow():
    run_mlflow_ui()
@flow(name="all")
def all_flow():
    clone_repo() 
    code_flow()  # suivi du code avant la préparation des données
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model, data)
    return evaluate_model_task(model, data)

@flow(name="clone")
def clone_flow():
    clone_repo()
@flow(name="api")
def api_flow():
    run_api()

IMAGE_LOCAL = "eya_krifi_classe_mlops"
IMAGE_HUB = "eyakrifi/eya_krifi_classe_mlops:latest"
CONTAINER_NAME = "api_container"


@task(name="Docker build", retries=1)
def docker_build():
    subprocess.run(["docker", "build", "-t", IMAGE_LOCAL, "."], check=True)


@task(name="Docker tag")
def docker_tag():
    subprocess.run(["docker", "tag", IMAGE_LOCAL, IMAGE_HUB], check=True)


@task(name="Docker push", retries=2, retry_delay_seconds=10)
def docker_push():
    subprocess.run(["docker", "push", IMAGE_HUB], check=True)


@task(name="Docker run")
def docker_run():
    # supprime l'ancien conteneur s'il existe
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], check=False)
    subprocess.run(
        ["docker", "run", "-d", "-p", "8000:8000",
         "--name", CONTAINER_NAME, IMAGE_LOCAL],
        check=True,
    )


@flow(name="CD")
def cd():
    docker_build()
    docker_tag()
    docker_push()
    docker_run()

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias de l'énoncé
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "clone": clone_flow,
    "api": api_flow,
    "mlflow": mlflow_flow,
    "cd": cd,  
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
   
