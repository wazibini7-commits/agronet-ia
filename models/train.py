"""
train.py — Entraînement des modèles Agronet IA
- Objectif 1 : Prévision de demande mensuelle (Ridge Regression)
- Objectif 2 : Score de risque de perte par lot
- Sauvegarde des modèles en .pkl
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error

# ─── Chemins ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DES DONNÉES
# ════════════════════════════════════════════════════════════════════════════

def load_data():
    """
    Charge les données via le loader hybride :
      1. Lecture Supabase
      2. Analyse couverture
      3. Complétion simulée si besoin
      4. Retourne les 4 DataFrames prêts à l emploi
    """
    sys.path.insert(0, DATA_DIR)
    from loader import load_all_data

    produits_df, lots_df, commandes_df, lignes_df = load_all_data(DATA_DIR)

    # Conversions dates
    commandes_df["date_cmd"]   = pd.to_datetime(commandes_df["date_cmd"],   errors="coerce")
    lots_df["date_recolte"]    = pd.to_datetime(lots_df["date_recolte"],    errors="coerce")
    lots_df["date_peremption"] = pd.to_datetime(lots_df["date_peremption"], errors="coerce")

    commandes_df = commandes_df.dropna(subset=["date_cmd"])
    lots_df      = lots_df.dropna(subset=["date_recolte", "date_peremption"])

    return produits_df, lots_df, commandes_df, lignes_df


# ════════════════════════════════════════════════════════════════════════════
# OBJECTIF 1 — PRÉVISION DE DEMANDE MENSUELLE
# ════════════════════════════════════════════════════════════════════════════

def train_demand_model(produits_df, lignes_df, commandes_df):
    print("\n🔵 OBJECTIF 1 — Prévision de demande mensuelle")

    # Joindre lignes_commande ↔ commandes (pour avoir la date) ↔ produits
    df = lignes_df.merge(commandes_df[["commande_id", "date_cmd", "status_cmd"]], on="commande_id")
    df = df[df["status_cmd"] != "annule"]   # exclure commandes annulées
    df = df.merge(produits_df[["produit_id", "nom"]], on="produit_id", how="left")

    df["annee_mois"] = df["date_cmd"].dt.to_period("M")
    df["annee"]      = df["date_cmd"].dt.year
    df["mois"]       = df["date_cmd"].dt.month

    # Agrégation mensuelle par produit
    agg = (
        df.groupby(["produit_id", "nom", "annee_mois", "annee", "mois"])["quantite"]
        .sum()
        .reset_index()
        .rename(columns={"quantite": "qte_vendue"})
    )
    agg = agg.sort_values(["produit_id", "annee_mois"])
    agg["t"] = agg.groupby("produit_id").cumcount()   # index temporel linéaire

    # Encodage produit
    le = LabelEncoder()
    agg["produit_enc"] = le.fit_transform(agg["produit_id"])

    # Features : t, t², mois, mois², produit_encodé
    X = agg[["t", "mois", "produit_enc"]].copy()
    X["t2"]    = X["t"] ** 2
    X["mois2"] = X["mois"] ** 2
    y = agg["qte_vendue"]

    model = Ridge(alpha=1.0)
    model.fit(X, y)

    # Évaluation
    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    print(f"  Ridge Regression — MAE = {mae:.1f} kg/mois")

    # Résidus pour intervalle de confiance (±1.5 σ)
    residus = y - y_pred
    sigma = residus.std()

    # Sauvegarde
    joblib.dump(model,   os.path.join(MODELS_DIR, "demand_model.pkl"))
    joblib.dump(le,      os.path.join(MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(sigma,   os.path.join(MODELS_DIR, "sigma.pkl"))
    joblib.dump(agg,     os.path.join(MODELS_DIR, "historique_agg.pkl"))

    print(f"  ✅ Modèle sauvegardé (σ={sigma:.1f})")

    # ─── Graphes par produit ────────────────────────────────────────────────
    _plot_forecasts(model, le, sigma, agg, produits_df)

    return model, le, sigma, agg


def _plot_forecasts(model, le, sigma, agg, produits_df):
    """Génère un graphe par produit : historique + prévision + intervalle."""
    noms = dict(zip(produits_df["produit_id"], produits_df["nom"]))
    n_future = 6   # mois de prévision

    for prod_id in agg["produit_id"].unique():
        sub = agg[agg["produit_id"] == prod_id].copy()
        nom = noms.get(prod_id, prod_id)
        prod_enc = le.transform([prod_id])[0]

        t_max  = sub["t"].max()
        t_hist = sub["t"].values
        mois_hist = sub["mois"].values

        # Prévisions futures
        t_future   = np.arange(t_max + 1, t_max + 1 + n_future)
        mois_future = [(sub["mois"].iloc[-1] + i - 1) % 12 + 1 for i in range(1, n_future + 1)]
        annee_future_base = sub["annee"].iloc[-1]

        X_fut = pd.DataFrame({
            "t":          t_future,
            "mois":       mois_future,
            "produit_enc": prod_enc,
            "t2":         t_future ** 2,
            "mois2":      [m ** 2 for m in mois_future],
        })
        y_fut  = model.predict(X_fut)
        y_fut  = np.maximum(y_fut, 0)

        # Prévisions sur historique pour courbe ajustée
        X_hist = pd.DataFrame({
            "t":          t_hist,
            "mois":       mois_hist,
            "produit_enc": prod_enc,
            "t2":         t_hist ** 2,
            "mois2":      mois_hist ** 2,
        })
        y_hist_pred = np.maximum(model.predict(X_hist), 0)

        # ── Plot ───────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.set_facecolor("#f8f9fa")
        fig.patch.set_facecolor("white")

        # Historique réel
        labels_hist = [str(p) for p in sub["annee_mois"]]
        x_all = list(range(len(t_hist) + n_future))
        x_h   = list(range(len(t_hist)))
        x_f   = list(range(len(t_hist) - 1, len(t_hist) + n_future))

        ax.bar(x_h, sub["qte_vendue"], color="#bde0fe", label="Historique réel", alpha=0.8)
        ax.plot(x_h, y_hist_pred, color="#457b9d", linewidth=2, label="Modèle (ajusté)")

        # Prévision + intervalle
        y_fut_ext = np.concatenate([[y_hist_pred[-1]], y_fut])
        y_bas = np.maximum(y_fut_ext - 1.5 * sigma, 0)
        y_haut = y_fut_ext + 1.5 * sigma
        ax.plot(x_f, y_fut_ext, color="#e63946", linewidth=2.5, linestyle="--", label="Prévision")
        ax.fill_between(x_f, y_bas, y_haut, color="#e63946", alpha=0.15, label="Intervalle ±1.5σ")

        # Labels axes
        future_labels = [f"{annee_future_base + (sub['mois'].iloc[-1] + i) // 12}-{(sub['mois'].iloc[-1] + i) % 12 + 1:02d}"
                         for i in range(n_future)]
        all_labels = labels_hist + future_labels
        step = max(1, len(all_labels) // 12)
        ax.set_xticks(range(0, len(all_labels), step))
        ax.set_xticklabels(all_labels[::step], rotation=45, ha="right", fontsize=8)

        ax.set_title(f"📈 Prévision de demande — {nom}", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Mois", fontsize=10)
        ax.set_ylabel("Quantité (kg)", fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()

        path = os.path.join(GRAPHS_DIR, f"prevision_{nom.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Graphe sauvegardé : {path}")


# ════════════════════════════════════════════════════════════════════════════
# OBJECTIF 2 — SCORE DE RISQUE PAR LOT
# ════════════════════════════════════════════════════════════════════════════

def compute_lot_risk(lots_df, lignes_df, produits_df, ref_date=None):
    """
    Calcule le score de risque pour chaque lot actif.
    Score 0–100 : probabilité d'expiration avant écoulement.
    """
    if ref_date is None:
        ref_date = pd.Timestamp.today().normalize()

    lots_actifs = lots_df[lots_df["statut"] == "actif"].copy()

    # Quantité vendue par lot
    ventes_lot = lignes_df.groupby("lot_id")["quantite"].sum().reset_index()
    ventes_lot.columns = ["lot_id", "qte_vendue"]

    lots_actifs = lots_actifs.merge(ventes_lot, on="lot_id", how="left")
    lots_actifs["qte_vendue"] = lots_actifs["qte_vendue"].fillna(0)

    # Calculs
    lots_actifs["jours_depuis_recolte"] = (ref_date - lots_actifs["date_recolte"]).dt.days.clip(lower=1)
    lots_actifs["jours_restants"]        = (lots_actifs["date_peremption"] - ref_date).dt.days

    # Taux d'écoulement journalier
    lots_actifs["taux_ecoulement"] = (
        lots_actifs["qte_vendue"] / lots_actifs["qte_initiale"] /
        lots_actifs["jours_depuis_recolte"]
    )

    # Projection : qté restante à la date de péremption
    lots_actifs["qte_projetee_restante"] = (
        lots_actifs["qte_restante"] -
        lots_actifs["taux_ecoulement"] * lots_actifs["jours_restants"].clip(lower=0)
    )

    # Score de risque
    def calc_score(row):
        if row["jours_restants"] <= 0:
            return 100
        if row["jours_restants"] <= 3:
            base = 90
        elif row["jours_restants"] <= 7:
            base = 70
        else:
            base = 30

        # Pénalité si stock élevé par rapport au taux d'écoulement
        jours_pour_ecouler = (
            row["qte_restante"] / (row["taux_ecoulement"] * row["qte_initiale"] + 1e-9)
        )
        if jours_pour_ecouler > row["jours_restants"]:
            ratio = min(jours_pour_ecouler / max(row["jours_restants"], 1), 3)
            base = min(100, base + (ratio - 1) * 20)

        return int(base)

    lots_actifs["score_risque"] = lots_actifs.apply(calc_score, axis=1)

    # Ajouter nom produit
    lots_actifs = lots_actifs.merge(produits_df[["produit_id", "nom"]], on="produit_id", how="left")
    lots_actifs.rename(columns={"nom": "produit"}, inplace=True)

    # Recommandation textuelle
    def recommandation(row):
        if row["score_risque"] >= 90:
            return f"⛔ URGENT — Baisser le prix immédiatement ({row['jours_restants']} jours restants)"
        elif row["score_risque"] >= 70:
            return f"⚠️ Risque élevé — Promotion recommandée ({row['jours_restants']} jours restants)"
        elif row["score_risque"] >= 40:
            return f"🟡 Surveiller — Écoulement à surveiller"
        else:
            return f"✅ Lot sain — Écoulement normal"

    lots_actifs["recommandation"] = lots_actifs.apply(recommandation, axis=1)

    # Sauvegarde
    lots_actifs.to_csv(os.path.join(DATA_DIR, "lots_risques.csv"), index=False)
    joblib.dump(lots_actifs, os.path.join(MODELS_DIR, "lots_risques.pkl"))

    risques_eleves = lots_actifs[lots_actifs["score_risque"] > 70]
    print(f"\n🔴 OBJECTIF 2 — Risques lots")
    print(f"  Lots actifs analysés : {len(lots_actifs)}")
    print(f"  Lots à risque élevé (>70) : {len(risques_eleves)}")

    return lots_actifs


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    produits_df, lots_df, commandes_df, lignes_df = load_data()
    model, le, sigma, agg = train_demand_model(produits_df, lignes_df, commandes_df)
    lots_risques = compute_lot_risk(lots_df, lignes_df, produits_df)

    print("\n🎉 Entraînement terminé ! Modèles prêts dans models/")
    print("📊 Graphes disponibles dans graphs/")
