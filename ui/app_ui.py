import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
PREDICT_PATH = os.getenv("PREDICT_PATH", "/predict")

st.set_page_config(page_title="Test de l'API", page_icon="🔮", layout="centered")
st.title("🔮 Interface de test de l'API")


@st.cache_data(ttl=30)
def load_openapi():
    r = requests.get(f"{API_URL}/openapi.json", timeout=5)
    r.raise_for_status()
    return r.json()


def resolve(schema, spec):
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        return resolve(spec["components"]["schemas"][name], spec)
    if "anyOf" in schema:
        for s in schema["anyOf"]:
            if s.get("type") != "null":
                return resolve(s, spec)
    return schema


def make_widget(name, prop, required, spec):
    prop = resolve(prop, spec)
    label = prop.get("title", name) + (" *" if required else "")
    kind = prop.get("type")
    default = prop.get("default")
    if "enum" in prop:
        return st.selectbox(label, prop["enum"])
    if kind == "boolean":
        return st.checkbox(label, value=bool(default))
    if kind == "integer":
        return st.number_input(label, value=int(default) if default is not None else 0, step=1)
    if kind == "number":
        return st.number_input(label, value=float(default) if default is not None else 0.0)
    return st.text_input(label, value=str(default) if default is not None else "")


def call_api(payload):
    try:
        r = requests.post(f"{API_URL}{PREDICT_PATH}", json=payload, timeout=30)
    except requests.RequestException as e:
        st.error(f"API injoignable : {e}")
        return
    if r.ok:
        st.success("Réponse de l'API")
        data = r.json()
        if isinstance(data, dict) and len(data) == 1:
            key, value = next(iter(data.items()))
            st.metric(key, str(value))
        st.json(data)
    else:
        st.error(f"Erreur {r.status_code}")
        st.code(r.text)


# --- État de l'API dans la barre latérale ---
with st.sidebar:
    st.header("API")
    st.write(f"`{API_URL}`")
    try:
        spec = load_openapi()
        st.success("En ligne")
        st.markdown(f"[Documentation Swagger]({API_URL}/docs)")
    except Exception as e:
        spec = None
        st.error("Hors ligne")
        st.caption(str(e))

if spec is None:
    st.stop()

tab_form, tab_json = st.tabs(["Formulaire", "JSON brut"])

with tab_form:
    try:
        body = spec["paths"][PREDICT_PATH]["post"]["requestBody"]["content"]["application/json"]["schema"]
        body = resolve(body, spec)
        props = body.get("properties", {})
        required = set(body.get("required", []))
    except KeyError:
        props, required = {}, set()

    if not props:
        st.info("Schéma non détecté : utilise l'onglet « JSON brut ».")
    else:
        with st.form("predict_form"):
            payload = {n: make_widget(n, p, n in required, spec) for n, p in props.items()}
            submitted = st.form_submit_button("Prédire", type="primary")
        if submitted:
            call_api(payload)

with tab_json:
    raw = st.text_area("Corps de la requête (JSON)", value="{}", height=180)
    if st.button("Envoyer", key="send_raw"):
        try:
            call_api(json.loads(raw))
        except json.JSONDecodeError as e:
            st.error(f"JSON invalide : {e}")
