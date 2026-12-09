FROM python:3.10-slim
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3 4 5 6; do \
      pip install --default-timeout=200 --retries 10 mlflow==3.18.0 && exit 0; \
      echo "Tentative $i echouee, nouvel essai..."; sleep 5; \
    done; exit 1
WORKDIR /mlflow
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts"]
