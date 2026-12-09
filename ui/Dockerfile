FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3 4 5 6; do \
      pip install --default-timeout=200 --retries 10 -r requirements.txt && exit 0; \
      echo "Tentative $i echouee, nouvel essai..."; sleep 5; \
    done; exit 1
COPY app_ui.py .
EXPOSE 8501
CMD ["streamlit", "run", "app_ui.py", "--server.port=8501", "--server.address=0.0.0.0"]
