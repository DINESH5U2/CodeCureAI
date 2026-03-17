# ToxPredict — Drug Toxicity Prediction Platform

> ML-powered toxicity screening using XGBoost, RDKit, FastAPI, and React. Built for the Bio+AI Hackathon — Track A: Drug Toxicity Prediction.

---

## Overview

ToxPredict predicts the SR-MMP (Stress Response — Mitochondrial Membrane Potential) toxicity of chemical compounds from their SMILES representation. Given a molecular structure, the system computes 217 physicochemical descriptors and runs them through a trained XGBoost classifier to produce a toxicity probability score along with molecular property analysis and feature importance explanations.

**SR-MMP toxicity** measures whether a compound disrupts mitochondrial membrane potential — a key mechanism of cellular toxicity linked to drug-induced liver injury and genotoxicity.

---

## Results Summary

| Metric | Value |
|---|---|
| ROC-AUC | **0.9296** |
| Toxic Recall | **0.86** |
| Toxic Precision | 0.53 |
| F1 Score (toxic) | 0.65 |
| Accuracy | 0.87 |
| Training compounds | 5,804 |
| Features | 217 RDKit descriptors |

---

## Project Structure

```
toxpredict/
├── backend/
│   ├── main.py                     # FastAPI prediction API
│   ├── requirements.txt            # Python dependencies
│   ├── toxicity_model_srm.pkl      # Trained XGBoost model
│   ├── imputer_srm.pkl             # Fitted median imputer
│   └── shap_plot_srm.png           # SHAP feature importance plot
├── frontend/
│   └── index.html                  # React app (single file, no build needed)
├── notebook/
│   └── ToxPredict_Training.ipynb   # Full training pipeline (Google Colab)
└── README.md
```

---

## Datasets Used

### Primary — Tox21 (Required)
- **Source:** [kaggle.com/datasets/epicskills/tox21-dataset](https://www.kaggle.com/datasets/epicskills/tox21-dataset)
- **Size:** 7,831 compounds → 5,804 after filtering for SR-MMP assay and removing invalid SMILES
- **Contents:** SMILES strings + 12 toxicity assay labels
- **Usage:** Core training and evaluation dataset. SR-MMP assay selected as prediction target (15.8% toxic prevalence — highest signal among all 12 assays)

### Secondary — ZINC250k (Feature Engineering)
- **Source:** [kaggle.com/datasets/basu369victor/zinc250k](https://www.kaggle.com/datasets/basu369victor/zinc250k)
- **Size:** 249,455 drug-like molecules
- **Contents:** SMILES + precomputed logP, QED, SAS values
- **Usage:** Used to identify key drug-likeness descriptors (logP, QED, SAS). These three properties were then computed directly for all Tox21 compounds using RDKit and added as supplementary features (expanding the feature set from 217 → 220).

**ZINC250k experiment outcome:** Retraining with the 3 additional ZINC-inspired features yielded an AUC of 0.9270 — a marginal decrease of 0.26% compared to the baseline 0.9296. This indicates that RDKit's 217 standard descriptors already encode lipophilicity and drug-likeness information comprehensively. The original 217-feature model was retained as final.

---

## ML Pipeline

```
Tox21 CSV
    ↓
Filter SR-MMP assay (drop NaN labels)
    ↓
Parse SMILES → RDKit Mol objects (invalid SMILES discarded)
    ↓
Compute 217 molecular descriptors per compound
    ↓
Replace inf → NaN, clip extreme values, median imputation
    ↓
Train/test split (80/20, stratified)
    ↓
SMOTE oversampling on training set (15.8% → 50/50 balance)
    ↓
XGBoost training (300 estimators, lr=0.05, max_depth=5)
    ↓
Evaluation on held-out test set (ROC-AUC: 0.9296)
    ↓
SHAP feature importance analysis
    ↓
Model saved as toxicity_model_srm.pkl
```

### Why SR-MMP assay?
The NR-AR assay (initially selected) had only 4.2% toxic prevalence — too imbalanced for reliable predictions. SR-MMP was chosen after comparing all 12 assays for class balance, yielding 15.8% toxic compounds and significantly better model performance (AUC improved from 0.71 → 0.93).

### Why XGBoost?
Tree-based models consistently outperform neural networks on tabular molecular descriptor data at this scale. XGBoost handles feature interactions well, trains fast, and integrates natively with SHAP for interpretability.

### Class Imbalance Handling
SMOTE (Synthetic Minority Oversampling Technique) was applied to the training set to balance toxic vs non-toxic samples before training. The test set was kept in its original distribution to reflect real-world evaluation conditions.

---

## Setup & Running

### Prerequisites
- Python 3.9+
- pip

### Step 1 — Clone and navigate
```bash
git clone <your-repo-url>
cd toxpredict
```

### Step 2 — Backend setup
```bash
cd backend
pip install -r requirements.txt
```

Ensure these files are present in the `backend/` folder:
- `toxicity_model_srm.pkl`
- `imputer_srm.pkl`
- `shap_plot_srm.png`

### Step 3 — Start the API server
```bash
uvicorn main:app --reload --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

API docs available at: `http://localhost:8000/docs`

### Step 4 — Open the frontend
Open `frontend/index.html` directly in Chrome or any modern browser. No build step or npm required.

> Note: Both backend and frontend must be running simultaneously. The frontend calls `http://localhost:8000` by default.

---

## API Reference

### `POST /predict`
Predict toxicity for a SMILES string.

**Request:**
```json
{ "smiles": "O=C1c2ccccc2C(=O)c2ccccc21" }
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 94.2,
  "label": "TOXIC",
  "confidence": 94.2,
  "properties": {
    "molecular_weight": 208.22,
    "logP": 2.462,
    "hbd": 0,
    "hba": 2,
    "tpsa": 34.14,
    "aromatic_rings": 2,
    "heavy_atoms": 16
  },
  "lipinski": {
    "MW <= 500": true,
    "LogP <= 5": true,
    "HBD <= 5": true,
    "HBA <= 10": true
  },
  "drug_like": true,
  "mol_image": "<base64 PNG>",
  "top_features": [...]
}
```

### `GET /model-info`
Returns model configuration and performance metrics.

---

## Key Findings — Feature Importance

SHAP analysis identified the most influential molecular descriptors for SR-MMP toxicity prediction:

- **VSA descriptors** (van der Waals surface area components) — capture steric bulk and surface exposure
- **MolLogP** — lipophilicity strongly correlates with membrane permeability and mitochondrial uptake
- **Chi connectivity indices** — encode molecular branching and topological complexity
- **Ring-related features** — aromatic and fused ring systems associated with intercalation and mitochondrial disruption
- **TPSA** — low polar surface area linked to passive membrane penetration

These findings align with known mechanisms of mitochondrial toxicity: lipophilic, planar, aromatic compounds preferentially accumulate in the mitochondrial membrane.

---

## Test Compounds

| Compound | SMILES | Expected | Model Output |
|---|---|---|---|
| Anthraquinone | `O=C1c2ccccc2C(=O)c2ccccc21` | Toxic | TOXIC 94.2% |
| Paracetamol | `CC(=O)Nc1ccc(O)cc1` | Low risk | NON-TOXIC 24.1% |
| Acetic acid | `CC(=O)O` | Safe | NON-TOXIC 0.7% |
| Ethanol | `OCC` | Safe | NON-TOXIC 0.3% |

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | XGBoost 2.x |
| Molecular Features | RDKit |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Backend API | FastAPI + Uvicorn |
| Frontend | React 18 (CDN, no build) |
| Training Environment | Google Colab |

---

## Limitations

- Predictions are limited to the SR-MMP assay — one of 12 toxicity endpoints in Tox21.
- Precision on toxic class is 0.53 — approximately half of flagged compounds are false positives. This is intentional given the high cost of missing a truly toxic compound (recall prioritized over precision).
- Model trained on in-vitro assay data. In-vivo toxicity involves additional ADMET factors not captured here.
- All predictions require experimental validation before any clinical or regulatory use.

---

## Hackathon Track

**Track A — Drug Toxicity Prediction**
Submitted for the Bio+AI Hackathon. Built in compliance with all required deliverables:

- Machine learning model predicting drug toxicity ✅
- Feature importance analysis identifying key molecular descriptors ✅
- Visualization of molecular properties and toxicity relationships ✅
- Prediction interface for evaluating new compounds ✅
- Both primary (Tox21) and secondary (ZINC250k) datasets utilized ✅
