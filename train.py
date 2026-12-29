from datetime import datetime, timezone
import mlflow
from elasticsearch import Elasticsearch
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("breast-cancer")

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run() as run:
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    mlflow.log_params({"n_estimators": 100, "max_depth": 5})
    mlflow.log_metrics({"train_accuracy": model.score(X_train, y_train),
                        "test_accuracy": model.score(X_test, y_test)})
    mlflow.sklearn.log_model(model, name="model",
                             skops_trusted_types=["sklearn.tree._tree.Tree"])

r = mlflow.get_run(run.info.run_id)
doc = {"@timestamp": datetime.now(timezone.utc).isoformat(),
       "run_id": r.info.run_id, "status": r.info.status,
       "params": r.data.params, "metrics": r.data.metrics}
Elasticsearch("http://localhost:9200", request_timeout=120).index(index="mlflow-metrics", document=doc)
print("Envoyé :", doc["metrics"])
