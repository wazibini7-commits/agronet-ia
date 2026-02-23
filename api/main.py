"""
main.py — API FastAPI Agronet IA
Endpoints : /health, /previsions, /risques, /recommandations, /graphes/{produit}
"""

import os
import sys
import io
import base64
from datetime import datetime
from typing import Optional, List

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")

sys.path.insert(0, os.path.join(BASE_DIR, "models"))

# ─── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Agronet IA API",
    description="Module IA pour la gestion agricole — Prévisions, Risques & Recommandations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Chargement modèles au démarrage ────────────────────────────────────────
model        = None
label_enc    = None
sigma        = None
historique   = None
lots_risques = None
produits_df  = None


@app.on_event("startup")
async def startup_event():
    global model, label_enc, sigma, historique, lots_risques, produits_df

    demand_path = os.path.join(MODELS_DIR, "demand_model.pkl")
    if not os.path.exists(demand_path):
        print("🔧 Modèles absents — entraînement automatique...")
        from train import load_data, train_demand_model, compute_lot_risk
        p, l, c, li = load_data()
        train_demand_model(p, li, c)
        compute_lot_risk(l, li, p)

    model        = joblib.load(os.path.join(MODELS_DIR, "demand_model.pkl"))
    label_enc    = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    sigma        = joblib.load(os.path.join(MODELS_DIR, "sigma.pkl"))
    historique   = joblib.load(os.path.join(MODELS_DIR, "historique_agg.pkl"))
    lots_risques = joblib.load(os.path.join(MODELS_DIR, "lots_risques.pkl"))
    produits_df  = pd.read_csv(os.path.join(DATA_DIR, "produits.csv"))

    print("✅ API Agronet IA démarrée — modèles chargés")


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def get_produits_noms() -> dict:
    return dict(zip(produits_df["produit_id"], produits_df["nom"]))

def get_produits_info() -> dict:
    """Retourne un dict produit_id → row produit."""
    return {row["produit_id"]: row for _, row in produits_df.iterrows()}

def predict_for_month(mois_str: str):
    """
    Prédit la demande pour tous les produits pour un mois donné (YYYY-MM).
    Retourne une liste de dicts.
    """
    try:
        target = pd.Period(mois_str, freq="M")
    except Exception:
        raise HTTPException(400, f"Format de mois invalide : '{mois_str}'. Utilisez YYYY-MM.")

    noms    = get_produits_noms()
    results = []

    for prod_id in historique["produit_id"].unique():
        sub = historique[historique["produit_id"] == prod_id]
        prod_enc = label_enc.transform([prod_id])[0]
        t_max  = sub["t"].max()

        # Index temporel du mois cible
        last_period = sub["annee_mois"].iloc[-1]
        delta_mois  = (target.year - last_period.year) * 12 + (target.month - last_period.month)
        t_target    = t_max + delta_mois

        X = pd.DataFrame([{
            "t":           t_target,
            "mois":        target.month,
            "produit_enc": prod_enc,
            "t2":          t_target ** 2,
            "mois2":       target.month ** 2,
        }])

        qte_prev = float(max(0, model.predict(X)[0]))
        results.append({
            "produit":        noms.get(prod_id, prod_id),
            "produit_id":     prod_id,
            "mois":           mois_str,
            "quantite_prevue": round(qte_prev),
            "intervalle_bas":  round(max(0, qte_prev - 1.5 * sigma)),
            "intervalle_haut": round(qte_prev + 1.5 * sigma),
        })

    return results


def get_stock_actuel(produit_id: str) -> float:
    """Retourne la somme des qte_restante des lots actifs d'un produit."""
    lots = pd.read_csv(os.path.join(DATA_DIR, "lots.csv"))
    lots = lots[(lots["produit_id"] == produit_id) & (lots["statut"] == "actif")]
    return float(lots["qte_restante"].sum())


def build_recommandations(mois_str: str) -> list:
    """Génère les recommandations métier pour tous les produits."""
    previsions    = predict_for_month(mois_str)
    info_produits = get_produits_info()
    noms          = get_produits_noms()
    lots          = pd.read_csv(os.path.join(DATA_DIR, "lots.csv"))

    try:
        target = pd.Period(mois_str, freq="M")
        target_month = target.month
    except Exception:
        target_month = datetime.now().month

    output = []

    for prev in previsions:
        prod_id      = prev["produit_id"]
        produit_info = info_produits.get(prod_id)
        if produit_info is None:
            continue

        qte_prevue = prev["quantite_prevue"]
        stock      = get_stock_actuel(prod_id)
        nom        = noms.get(prod_id, prod_id)
        recomms    = []

        # ── Règle 1 : Demande > stock × 1.2 (pénurie prévisible) ──
        if qte_prevue > stock * 1.2:
            deficit = round(qte_prevue - stock)
            prix_aug = int(produit_info["prix_standard"] * 1.15)
            recomms.append({
                "type":            "PRODUCTION",
                "action":          "augmenter",
                "valeur_suggeree": deficit,
                "raison":          f"Demande prévue ({qte_prevue} kg) supérieure au stock ({stock:.0f} kg) — déficit estimé {deficit} kg",
            })
            recomms.append({
                "type":            "PRIX",
                "action":          "augmenter",
                "valeur_suggeree": prix_aug,
                "raison":          f"Pénurie prévisible — opportunité de marge (+15%)",
            })

        # ── Règle 2 : Demande < stock × 0.8 (surplus prévisible) ──
        elif qte_prevue < stock * 0.8 and stock > 0:
            surplus = round(stock - qte_prevue)
            prix_bas = max(
                int(produit_info["prix_standard"] * 0.85),
                int(produit_info["prix_minimum"])
            )
            reduction = round(stock * 0.2)
            recomms.append({
                "type":            "PRODUCTION",
                "action":          "réduire",
                "valeur_suggeree": reduction,
                "raison":          f"Surplus prévu de {surplus} kg — réduire la production de {reduction} kg",
            })
            recomms.append({
                "type":            "PRIX",
                "action":          "baisser",
                "valeur_suggeree": prix_bas,
                "raison":          f"Écouler le surplus avant péremption — baisse de 15% recommandée",
            })

        # ── Règle 3 : Lots à risque élevé ──
        lots_risque = lots_risques[
            (lots_risques["produit_id"] == prod_id) &
            (lots_risques["score_risque"] > 70)
        ]
        if not lots_risque.empty:
            pire = lots_risque.loc[lots_risque["score_risque"].idxmax()]
            prix_urgent = int(produit_info["prix_minimum"])
            recomms.append({
                "type":            "PRIX",
                "action":          "baisser",
                "valeur_suggeree": prix_urgent,
                "raison":          f"Lot {pire['lot_id']} expire dans {pire['jours_restants']} jours (score {pire['score_risque']}) — baisser au prix minimum",
            })

        # ── Règle 4 : En saison → opportunité de marge ──
        debut = int(produit_info["saison_debut"])
        fin   = int(produit_info["saison_fin"])
        in_s  = (debut <= fin and debut <= target_month <= fin) or \
                (debut > fin and (target_month >= debut or target_month <= fin))
        if in_s:
            coeff = float(produit_info["coefficient_saison"])
            prix_saison = int(produit_info["prix_standard"] * coeff)
            if not any(r["type"] == "PRIX" and r["action"] == "augmenter" for r in recomms):
                recomms.append({
                    "type":            "STOCK",
                    "action":          "augmenter",
                    "valeur_suggeree": None,
                    "raison":          f"Pleine saison ({nom}) — coefficient ×{coeff} applicable, prix conseillé {prix_saison} FCFA/kg",
                })

        if not recomms:
            recomms.append({
                "type":   "STOCK",
                "action": "maintenir",
                "valeur_suggeree": None,
                "raison": f"Stock et demande équilibrés — maintenir la production actuelle",
            })

        output.append({
            "produit": nom,
            "produit_id": prod_id,
            "mois":    mois_str,
            "stock_actuel":   round(stock),
            "demande_prevue": qte_prevue,
            "recommandations": recomms,
        })

    return output


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0", "modeles_charges": model is not None}


@app.get("/previsions")
def get_previsions(mois: str = Query(..., description="Format YYYY-MM, ex: 2026-03")):
    """
    Retourne les prévisions de demande mensuelle pour tous les produits.
    """
    results = predict_for_month(mois)
    # Enlever le produit_id de la réponse publique
    return [{k: v for k, v in r.items() if k != "produit_id"} for r in results]


@app.get("/risques")
def get_risques(score_min: int = Query(0, description="Score minimum (0-100)")):
    """
    Retourne les lots triés par score de risque décroissant.
    """
    lots = lots_risques.copy()
    lots = lots[lots["score_risque"] >= score_min]
    lots = lots.sort_values("score_risque", ascending=False)

    result = []
    for _, row in lots.iterrows():
        result.append({
            "lot_id":          row["lot_id"],
            "produit":         row.get("produit", ""),
            "jours_restants":  int(row["jours_restants"]) if not pd.isna(row["jours_restants"]) else -1,
            "score_risque":    int(row["score_risque"]),
            "qte_restante":    int(row["qte_restante"]),
            "taux_ecoulement": round(float(row.get("taux_ecoulement", 0)), 4),
            "recommandation":  row["recommandation"],
        })

    return result


@app.get("/recommandations")
def get_recommandations(mois: str = Query(..., description="Format YYYY-MM, ex: 2026-03")):
    """
    Génère les recommandations PRIX / PRODUCTION / STOCK pour tous les produits.
    """
    return build_recommandations(mois)


@app.get("/graphes/{produit}", response_class=Response)
def get_graphe(produit: str):
    """
    Retourne le graphe matplotlib PNG pour un produit donné.
    Nom du produit sans accents, en minuscules (ex: tomate, piment, gombo).
    """
    nom_norm = produit.lower().replace(" ", "_").replace("é", "e").replace("è", "e")
    path     = os.path.join(GRAPHS_DIR, f"prevision_{nom_norm}.png")

    if not os.path.exists(path):
        # Chercher une correspondance approchée
        candidates = [f for f in os.listdir(GRAPHS_DIR) if nom_norm in f]
        if candidates:
            path = os.path.join(GRAPHS_DIR, candidates[0])
        else:
            available = [f.replace("prevision_", "").replace(".png", "") for f in os.listdir(GRAPHS_DIR)]
            raise HTTPException(
                404,
                f"Graphe non trouvé pour '{produit}'. Disponibles : {available}"
            )

    with open(path, "rb") as f:
        img_bytes = f.read()

    return Response(content=img_bytes, media_type="image/png")


@app.get("/graphes/{produit}/base64")
def get_graphe_base64(produit: str):
    """Retourne le graphe encodé en base64 (pour Flutter WebView)."""
    resp = get_graphe(produit)
    encoded = base64.b64encode(resp.body).decode("utf-8")
    return {"produit": produit, "image_base64": encoded, "media_type": "image/png"}


@app.get("/produits")
def get_produits():
    """Liste tous les produits disponibles."""
    return produits_df.to_dict(orient="records")


@app.get("/dashboard")
def get_dashboard(mois: str = Query(None, description="Mois YYYY-MM (défaut: mois prochain)")):
    """
    Endpoint de synthèse pour le dashboard Flutter.
    Retourne un résumé global : prévisions + risques + recommandations prioritaires.
    """
    if mois is None:
        next_month = (datetime.now().replace(day=1) + pd.DateOffset(months=1))
        mois = next_month.strftime("%Y-%m")

    previsions   = predict_for_month(mois)
    risques      = lots_risques[lots_risques["score_risque"] > 70]
    recomms      = build_recommandations(mois)

    alertes_urgentes = []
    for _, lot in risques.iterrows():
        if int(lot["score_risque"]) >= 85:
            alertes_urgentes.append({
                "lot_id":        lot["lot_id"],
                "produit":       lot.get("produit", ""),
                "score":         int(lot["score_risque"]),
                "jours":         int(lot["jours_restants"]) if not pd.isna(lot["jours_restants"]) else -1,
                "message":       lot["recommandation"],
            })

    return {
        "mois":           mois,
        "nb_produits":    len(previsions),
        "nb_lots_risque": int(len(risques)),
        "alertes_urgentes": alertes_urgentes[:5],
        "previsions":     previsions,
        "recommandations_prioritaires": [
            r for r in recomms
            if any(rec["type"] == "PRIX" and rec["action"] in ["baisser", "augmenter"]
                   for rec in r["recommandations"])
        ][:3],
    }
