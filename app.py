from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
PREPROCESSOR_PATH = "preprocessor.joblib"

app = FastAPI(title="Churn Prediction API", version="0.1.0")

try:
    model = load_model(MODEL_PATH)
    preprocessor = load_model(PREPROCESSOR_PATH)
except Exception as e:
    model, preprocessor = None, None
    print(f"Erreur de chargement : {e}")


class CustomerFeatures(BaseModel):
    CreditScore: int = Field(..., ge=0)
    Geography: str
    Gender: str
    Age: int = Field(..., ge=18)
    Tenure: int = Field(..., ge=0)
    Balance: float
    NumOfProducts: int
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 619,
                "Geography": "France",
                "Gender": "Female",
                "Age": 42,
                "Tenure": 2,
                "Balance": 0.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 101348.88,
            }
        }
    }


def build_explanation(pred: int, proba: float, f: dict) -> dict:
    """Construit un message lisible à partir de la prédiction et des caractéristiques."""
    pct = round(proba * 100)

    if proba >= 0.7:
        niveau = "élevé"
    elif proba >= 0.4:
        niveau = "moyen"
    else:
        niveau = "faible"

    facteurs = []
    if f["Age"] >= 40:
        facteurs.append(
            f"âge de {f['Age']} ans (les clients de 40 ans et plus partent plus souvent)"
        )
    if f["IsActiveMember"] == 0:
        facteurs.append("client inactif")
    if f["NumOfProducts"] >= 3:
        facteurs.append(
            f"{f['NumOfProducts']} produits détenus (un nombre élevé est associé à un risque accru)"
        )
    if f["Geography"] == "Germany":
        facteurs.append("client situé en Allemagne (taux de départ plus élevé dans ce dataset)")
    if f["Balance"] > 100000:
        facteurs.append(f"solde élevé ({f['Balance']:.0f})")

    rassurants = []
    if f["IsActiveMember"] == 1:
        rassurants.append("client actif")
    if f["Age"] < 35:
        rassurants.append("client plutôt jeune")
    if f["Tenure"] >= 5:
        rassurants.append(f"ancienneté de {f['Tenure']} ans")

    if pred == 1:
        message = (
            f"Ce client présente un risque {niveau} de départ "
            f"(probabilité de {pct} %). Une action de fidélisation est recommandée."
        )
    else:
        message = (
            f"Ce client présente un risque {niveau} de départ "
            f"(probabilité de {pct} %). Il devrait rester."
        )

    return {
        "message": message,
        "niveau_risque": niveau,
        "facteurs_de_risque": facteurs,
        "facteurs_rassurants": rassurants,
    }


@app.get("/")
def root():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(features: CustomerFeatures):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features: caractéristiques du client.
    Returns:
        dict: prédiction (0 = reste, 1 = part), probabilité et explication.
    Raises:
        HTTPException: si une erreur survient pendant la prédiction.
    """
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=500,
            detail="Modèle ou préprocesseur non chargé. Vérifiez MODEL_PATH et PREPROCESSOR_PATH.",
        )
    try:
        data = features.model_dump()
        pred, proba = predict(model, preprocessor, data)
        return {
            "prediction": pred,
            "churn_probability": round(proba, 4),
            **build_explanation(pred, proba, data),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")
