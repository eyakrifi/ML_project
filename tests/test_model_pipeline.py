import os

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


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


def test_save_and_load_model(tmp_path):
    rng = np.random.RandomState(0)
    X = rng.rand(50, 4)
    y = rng.randint(0, 2, 50)
    model = train_model(X, y, n_estimators=5)

    path = str(tmp_path / "model.joblib")
    save_model(model, path)

    assert os.path.exists(path)
    loaded = load_model(path)
    assert (loaded.predict(X) == model.predict(X)).all()


def test_evaluate_model_runs(capsys):
    rng = np.random.RandomState(1)
    X = rng.rand(60, 4)
    y = rng.randint(0, 2, 60)
    model = train_model(X, y, n_estimators=5)
    evaluate_model(model, X, y)
    assert capsys.readouterr().out != ""


@pytest.mark.skipif(
    not os.path.exists("Churn_Modelling.csv"), reason="CSV absent"
)
def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test, _ = prepare_data(
        "Churn_Modelling.csv", target_col="Exited"
    )
    total = len(pd.read_csv("Churn_Modelling.csv"))
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == total
