from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.impute import SimpleImputer
import base64
import io

app = FastAPI(title="ToxPredict API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = joblib.load("toxicity_model_srm.pkl")
imputer = joblib.load("imputer_srm.pkl")
descriptor_names = [desc[0] for desc in Descriptors.descList]
calc = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)

class PredictRequest(BaseModel):
    smiles: str

def mol_to_base64(mol):
    img = Draw.MolToImage(mol, size=(400, 280))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

@app.get("/")
def root():
    return {"status": "ToxPredict API running", "version": "2.0.0"}

@app.post("/predict")
def predict(req: PredictRequest):
    mol = Chem.MolFromSmiles(req.smiles)
    if mol is None:
        raise HTTPException(status_code=400, detail="Invalid SMILES string")

    # Compute descriptors
    descs = np.array(calc.CalcDescriptors(mol)).reshape(1, -1)
    X = pd.DataFrame(descs, columns=descriptor_names)
    X = X.replace([np.inf, -np.inf], np.nan).clip(-1e9, 1e9)
    X_imp = pd.DataFrame(imputer.transform(X)).fillna(0)

    # Predict
    proba = float(model.predict_proba(X_imp)[0][1])
    prediction = int(proba >= 0.3)

    # Molecular properties
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    heavy = mol.GetNumHeavyAtoms()
    rings = rdMolDescriptors.CalcNumRings(mol)

    # Lipinski
    lipinski = {
        "MW <= 500": bool(mw <= 500),
        "LogP <= 5": bool(logp <= 5),
        "HBD <= 5": bool(hbd <= 5),
        "HBA <= 10": bool(hba <= 10),
    }
    lipinski_passed = sum(lipinski.values())

    # Molecule image
    mol_image = mol_to_base64(mol)

    # Top features from model
    feat_importance = model.feature_importances_
    top_indices = np.argsort(feat_importance)[::-1][:8]
    top_features = [
        {"name": descriptor_names[i], "importance": float(feat_importance[i])}
        for i in top_indices
    ]

    return {
        "smiles": req.smiles,
        "prediction": prediction,
        "probability": round(proba * 100, 2),
        "label": "TOXIC" if prediction == 1 else "NON-TOXIC",
        "confidence": round(proba * 100 if prediction == 1 else (1 - proba) * 100, 2),
        "properties": {
            "molecular_weight": round(mw, 2),
            "logP": round(logp, 3),
            "hbd": hbd,
            "hba": hba,
            "tpsa": round(tpsa, 2),
            "rotatable_bonds": rot,
            "aromatic_rings": arom,
            "heavy_atoms": heavy,
            "rings": rings,
        },
        "lipinski": lipinski,
        "lipinski_passed": lipinski_passed,
        "drug_like": lipinski_passed >= 3,
        "mol_image": mol_image,
        "top_features": top_features,
    }

@app.get("/model-info")
def model_info():
    return {
        "algorithm": "XGBoost Classifier",
        "dataset": "Tox21",
        "assay": "SR-MMP",
        "compounds": 5804,
        "features": 217,
        "balancing": "SMOTE",
        "threshold": 0.30,
        "metrics": {
            "roc_auc": 0.9296,
            "recall": 0.86,
            "precision": 0.53,
            "f1_score": 0.65,
            "accuracy": 0.86,
        },
    }
