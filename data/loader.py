"""
loader.py — Chargement hybride des données Agronet
════════════════════════════════════════════════════
Stratégie :
  1. Tenter de lire les 4 tables depuis Supabase (REST API)
  2. Analyser ce qu'on a : quels produits, quelle période couverte
  3. Si historique < MIN_MONTHS → compléter avec des données simulées
     COHÉRENTES avec les vrais produits (mêmes noms, mêmes prix)
  4. Sauvegarder le résultat fusionné en CSV pour le training

Résultat : le modèle est toujours entraîné sur des données
           qui ressemblent à la vraie ferme.
"""

import os
import uuid
import json
import urllib.request
import urllib.error
import pandas as pd
import numpy as np
from datetime import datetime

np.random.seed(42)

# ─── Config Supabase ─────────────────────────────────────────────────────────
SUPABASE_URL     = os.getenv("SUPABASE_URL",     "https://vkzdwlijgvqnwyssyrls.supabase.co")
SUPABASE_API_KEY = os.getenv("SUPABASE_ANON_KEY","eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZremR3bGlqZ3Zxbnd5c3N5cmxzIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzEzMzg4MTcsImV4cCI6MjA4NjkxNDgxN30.9dF6AvTuIvgb4xTYkd28CaDX77sMCoRvHKrN-Y113kM")

# Minimum de mois d'historique requis pour un bon modèle
MIN_MONTHS = 12

# Colonnes attendues par table (pour validation)
EXPECTED_COLS = {
    "produits":         ["nom", "categorie", "prix_standard", "prix_minimum",
                         "coefficient_saison", "saison_debut", "saison_fin"],
    "lots":             ["produit_id", "date_recolte", "date_peremption",
                         "qte_initiale", "qte_restante", "statut"],
    "commandes":        ["date_cmd", "montant_total", "status_cmd"],
    "lignes_commande":  ["commande_id", "lot_id", "quantite",
                         "prix_unitaire", "prix_total_ligne"],
}

# ─── Produits de secours si Supabase vide ────────────────────────────────────
PRODUITS_FALLBACK = [
    {"produit_id": "p1", "nom": "Tomate",    "categorie": "Légume-fruit",
     "prix_standard": 800,  "prix_minimum": 500, "coefficient_saison": 1.3,
     "saison_debut": 11, "saison_fin": 3},
    {"produit_id": "p2", "nom": "Piment",    "categorie": "Épice",
     "prix_standard": 1200, "prix_minimum": 800, "coefficient_saison": 1.2,
     "saison_debut": 10, "saison_fin": 2},
    {"produit_id": "p3", "nom": "Gombo",     "categorie": "Légume",
     "prix_standard": 600,  "prix_minimum": 400, "coefficient_saison": 1.1,
     "saison_debut": 4,  "saison_fin": 8},
    {"produit_id": "p4", "nom": "Aubergine", "categorie": "Légume-fruit",
     "prix_standard": 700,  "prix_minimum": 450, "coefficient_saison": 1.15,
     "saison_debut": 3,  "saison_fin": 7},
    {"produit_id": "p5", "nom": "Laitue",    "categorie": "Légume-feuille",
     "prix_standard": 500,  "prix_minimum": 300, "coefficient_saison": 1.25,
     "saison_debut": 11, "saison_fin": 2},
    {"produit_id": "p6", "nom": "Carotte",   "categorie": "Légume-racine",
     "prix_standard": 900,  "prix_minimum": 600, "coefficient_saison": 1.2,
     "saison_debut": 10, "saison_fin": 3},
]


# ════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — LECTURE SUPABASE
# ════════════════════════════════════════════════════════════════════════════

def _supabase_get(table: str, params: str = "select=*") -> list:
    """
    Appelle l'API REST Supabase pour lire une table.
    Retourne une liste de dicts, ou [] si erreur/réseau indisponible.
    """
    url = f"{SUPABASE_URL}/rest/v1/{table}?{params}"
    headers = {
        "apikey":        SUPABASE_API_KEY,
        "Authorization": f"Bearer {SUPABASE_API_KEY}",
        "Content-Type":  "application/json",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return data if isinstance(data, list) else []
    except urllib.error.URLError as e:
        print(f"  ⚠️  Supabase inaccessible ({table}) : {e.reason}")
        return []
    except Exception as e:
        print(f"  ⚠️  Erreur lecture {table} : {e}")
        return []


def load_from_supabase() -> dict:
    """
    Charge les 4 tables depuis Supabase.
    Retourne un dict { table_name: DataFrame }.
    """
    print("🌐 Connexion à Supabase...")
    tables = {}

    raw_produits = _supabase_get("produits")
    raw_lots     = _supabase_get("lots")
    raw_cmds     = _supabase_get("commandes")
    raw_lignes   = _supabase_get("lignes_commande")

    tables["produits"]        = pd.DataFrame(raw_produits)  if raw_produits  else pd.DataFrame()
    tables["lots"]            = pd.DataFrame(raw_lots)       if raw_lots      else pd.DataFrame()
    tables["commandes"]       = pd.DataFrame(raw_cmds)       if raw_cmds      else pd.DataFrame()
    tables["lignes_commande"] = pd.DataFrame(raw_lignes)     if raw_lignes    else pd.DataFrame()

    for name, df in tables.items():
        status = f"{len(df)} lignes" if not df.empty else "VIDE"
        print(f"  {'✅' if not df.empty else '❌'}  {name:20} → {status}")

    return tables


# ════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — ANALYSE DE CE QU'ON A
# ════════════════════════════════════════════════════════════════════════════

def analyse_coverage(tables: dict) -> dict:
    """
    Analyse la période couverte et les produits disponibles.
    Retourne un rapport utilisé pour décider quoi compléter.
    """
    rapport = {
        "has_produits":     False,
        "has_commandes":    False,
        "has_lots":         False,
        "has_lignes":       False,
        "mois_couverts":    0,
        "date_debut":       None,
        "date_fin":         None,
        "produits_reels":   [],   # liste des produit_id réels
        "besoin_simulation": True,
    }

    # Produits
    df_p = tables.get("produits", pd.DataFrame())
    if not df_p.empty and "nom" in df_p.columns:
        rapport["has_produits"]   = True
        id_col = next((c for c in ["produit_id","id"] if c in df_p.columns), None)
        if id_col:
            rapport["produits_reels"] = df_p[id_col].tolist()

    # Commandes → période couverte
    df_c = tables.get("commandes", pd.DataFrame())
    if not df_c.empty and "date_cmd" in df_c.columns:
        df_c["date_cmd"] = pd.to_datetime(df_c["date_cmd"], errors="coerce")
        df_c = df_c.dropna(subset=["date_cmd"])
        if not df_c.empty:
            rapport["has_commandes"] = True
            rapport["date_debut"]    = df_c["date_cmd"].min()
            rapport["date_fin"]      = df_c["date_cmd"].max()
            delta = (rapport["date_fin"] - rapport["date_debut"]).days / 30
            rapport["mois_couverts"] = int(delta)

    # Lots & Lignes
    if not tables.get("lots", pd.DataFrame()).empty:
        rapport["has_lots"] = True
    if not tables.get("lignes_commande", pd.DataFrame()).empty:
        rapport["has_lignes"] = True

    rapport["besoin_simulation"] = rapport["mois_couverts"] < MIN_MONTHS

    print(f"\n📊 Analyse de la couverture :")
    print(f"   Période réelle   : {rapport['date_debut']} → {rapport['date_fin']}")
    print(f"   Mois couverts    : {rapport['mois_couverts']} / {MIN_MONTHS} requis")
    print(f"   Produits réels   : {len(rapport['produits_reels'])}")
    print(f"   Simulation utile : {'OUI' if rapport['besoin_simulation'] else 'NON — données suffisantes !'}")

    return rapport


# ════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — SIMULATION COHÉRENTE
# ════════════════════════════════════════════════════════════════════════════

def is_in_season(month: int, debut: int, fin: int) -> bool:
    if debut <= fin:
        return debut <= month <= fin
    return month >= debut or month <= fin


def simulate_coherent(produits_df: pd.DataFrame,
                      start_date: pd.Timestamp,
                      end_date: pd.Timestamp) -> tuple:
    """
    Génère des commandes/lots/lignes simulés COHÉRENTS avec les vrais produits.
    Utilise les vrais noms, vrais prix, vrais coefficients saisonniers.
    La période simulée = [start_date → end_date].
    """
    print(f"\n🔧 Simulation cohérente : {start_date.date()} → {end_date.date()}")

    # S'assurer que produits_df a une colonne produit_id
    if "produit_id" not in produits_df.columns:
        if "id" in produits_df.columns:
            produits_df = produits_df.rename(columns={"id": "produit_id"})
        else:
            produits_df = produits_df.copy()
            produits_df["produit_id"] = [f"p{i+1}" for i in range(len(produits_df))]

    # Colonnes avec valeurs par défaut si absentes dans Supabase
    def col_or_default(df, col, default):
        return df[col] if col in df.columns else default

    lots_sim  = []
    cmds_sim  = []
    lignes_sim = []

    # ── Génération des lots (1 par mois par produit) ─────────────────────────
    current = start_date.to_period("M").to_timestamp()
    while current < end_date:
        for _, prod in produits_df.iterrows():
            lot_id = f"sim_{prod['produit_id']}_{current.strftime('%Y%m')}"
            qte_init = int(np.random.normal(500, 80))
            qte_init = max(100, qte_init)

            date_recolte    = current + pd.DateOffset(days=np.random.randint(0, 8))
            date_peremption = date_recolte + pd.DateOffset(days=np.random.randint(15, 45))

            _sd = prod.get("saison_debut", 1)
            _sf = prod.get("saison_fin", 12)
            saison_debut = int(_sd) if pd.notna(_sd) else 1
            saison_fin   = int(_sf) if pd.notna(_sf) else 12
            in_season    = is_in_season(current.month, saison_debut, saison_fin)
            ecoulement   = np.random.uniform(0.75, 0.95) if in_season else np.random.uniform(0.40, 0.75)
            qte_restante = int(qte_init * (1 - ecoulement))

            statut = "actif" if pd.Timestamp(date_peremption) > pd.Timestamp.today() else "termine"

            lots_sim.append({
                "lot_id":         lot_id,
                "produit_id":     prod["produit_id"],
                "date_recolte":   date_recolte.date(),
                "date_peremption":date_peremption.date(),
                "qte_initiale":   qte_init,
                "qte_restante":   qte_restante,
                "statut":         statut,
            })
        current += pd.DateOffset(months=1)

    lots_sim_df = pd.DataFrame(lots_sim)

    # ── Génération des commandes jour par jour ────────────────────────────────
    day = start_date
    while day < end_date:
        n_cmds = np.random.randint(10, 25)
        for _ in range(n_cmds):
            cmd_id  = f"sim_{str(uuid.uuid4())[:6]}"
            statuts = ["livre"] * 88 + ["en_attente"] * 8 + ["annule"] * 4
            status  = np.random.choice(statuts)
            montant_total = 0
            n_lignes = np.random.randint(1, 5)

            for _ in range(n_lignes):
                prod = produits_df.sample(1).iloc[0]
                _sd = prod.get("saison_debut", 1)
                _sf = prod.get("saison_fin", 12)
                saison_debut = int(_sd) if pd.notna(_sd) else 1
                saison_fin   = int(_sf) if pd.notna(_sf) else 12
                in_season    = is_in_season(day.month, saison_debut, saison_fin)
                _coeff = prod.get("coefficient_saison", 1.0)
                coeff = float(_coeff) if pd.notna(_coeff) else 1.0
                coeff = coeff if in_season else 1.0
                prix_std = float(prod.get("prix_standard", 700))
                prix_min = float(prod.get("prix_minimum",  400))

                base_qte = np.random.lognormal(3.2, 0.8)
                qte      = max(1, int(base_qte * (1.3 if in_season else 0.7)))
                prix_u   = int(prix_std * coeff * np.random.uniform(0.92, 1.08))
                prix_u   = max(prix_u, int(prix_min))
                prix_l   = qte * prix_u

                # Lot le plus récent pour ce produit avant ce jour
                candidates = lots_sim_df[
                    (lots_sim_df["produit_id"] == prod["produit_id"]) &
                    (lots_sim_df["date_recolte"] <= day.date())
                ]
                lot_id = candidates.iloc[-1]["lot_id"] if not candidates.empty else "lot_inconnu"

                lignes_sim.append({
                    "ligne_id":        f"sim_{str(uuid.uuid4())[:6]}",
                    "commande_id":     cmd_id,
                    "lot_id":          lot_id,
                    "produit_id":      prod["produit_id"],
                    "quantite":        qte,
                    "prix_unitaire":   prix_u,
                    "prix_total_ligne":prix_l,
                })
                montant_total += prix_l

            cmds_sim.append({
                "commande_id":  cmd_id,
                "date_cmd":     day.date(),
                "montant_total":montant_total,
                "status_cmd":   status,
            })
        day += pd.DateOffset(days=1)

    print(f"   → {len(lots_sim)} lots simulés")
    print(f"   → {len(cmds_sim)} commandes simulées")
    print(f"   → {len(lignes_sim)} lignes simulées")

    return (
        pd.DataFrame(lots_sim),
        pd.DataFrame(cmds_sim),
        pd.DataFrame(lignes_sim),
    )


# ════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 — FUSION ET EXPORT
# ════════════════════════════════════════════════════════════════════════════

def merge_real_and_simulated(tables: dict, rapport: dict) -> dict:
    """
    Fusionne données réelles Supabase + données simulées complémentaires.
    Retourne les 4 DataFrames prêts pour l'entraînement.
    """
    today   = pd.Timestamp.today().normalize()
    sim_end = today + pd.DateOffset(months=3)   # simuler jusqu'à 3 mois dans le futur

    # ── Produits ─────────────────────────────────────────────────────────────
    df_produits = tables.get("produits", pd.DataFrame())
    if df_produits.empty:
        print("  ℹ️  Aucun produit dans Supabase → utilisation des produits par défaut")
        df_produits = pd.DataFrame(PRODUITS_FALLBACK)
    else:
        # Normaliser l'id produit
        if "id" in df_produits.columns and "produit_id" not in df_produits.columns:
            df_produits = df_produits.rename(columns={"id": "produit_id"})
        # Ajouter colonnes manquantes avec valeurs par défaut
        defaults = {
            "coefficient_saison": 1.1,
            "saison_debut": 1,
            "saison_fin": 12,
        }
        for col, val in defaults.items():
            if col not in df_produits.columns:
                df_produits[col] = val
                print(f"  ℹ️  Colonne '{col}' absente → valeur par défaut appliquée")
            else:
                # Remplacer les NaN par la valeur par défaut
                df_produits[col] = df_produits[col].fillna(val)

        # prix_minimum séparé car dépend de prix_standard
        if "prix_minimum" not in df_produits.columns:
            prix_std = df_produits["prix_standard"] if "prix_standard" in df_produits.columns else 700
            df_produits["prix_minimum"] = (prix_std * 0.6).astype(int)
            print("  ℹ️  Colonne 'prix_minimum' absente → valeur par défaut appliquée")
        else:
            prix_std = df_produits["prix_standard"] if "prix_standard" in df_produits.columns else 700
            df_produits["prix_minimum"] = df_produits["prix_minimum"].fillna(prix_std * 0.6)

    print(f"\n  Produits utilisés : {df_produits['nom'].tolist() if 'nom' in df_produits.columns else '?'}")

    # ── Décision simulation ───────────────────────────────────────────────────
    if rapport["besoin_simulation"]:
        mois_manquants = MIN_MONTHS - rapport["mois_couverts"]
        if rapport["date_debut"] is not None:
            # Simuler AVANT la période réelle pour compléter l'historique
            sim_start = rapport["date_debut"] - pd.DateOffset(months=mois_manquants)
            sim_end_hist = rapport["date_debut"] - pd.DateOffset(days=1)
        else:
            # Pas de données du tout → simuler 18 mois en arrière
            sim_start    = today - pd.DateOffset(months=18)
            sim_end_hist = today

        print(f"\n  Complétion historique : {sim_start.date()} → {sim_end_hist.date()}")
        lots_sim, cmds_sim, lignes_sim = simulate_coherent(df_produits, sim_start, sim_end_hist)

        # Lots futurs (2-3 mois) pour que /risques ait des lots actifs
        print(f"  Lots futurs : {today.date()} → {sim_end.date()}")
        lots_fut, cmds_fut, lignes_fut = simulate_coherent(df_produits, today, sim_end)
    else:
        lots_sim = cmds_sim = lignes_sim = pd.DataFrame()
        lots_fut = cmds_fut = lignes_fut = pd.DataFrame()
        print("  ✅ Données suffisantes — pas de simulation nécessaire")

    # ── Fusion ────────────────────────────────────────────────────────────────
    def safe_concat(real_df, *sim_dfs):
        frames = [real_df] + [d for d in sim_dfs if not d.empty]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    df_lots    = safe_concat(tables.get("lots", pd.DataFrame()),
                             lots_sim, lots_fut)
    df_cmds    = safe_concat(tables.get("commandes", pd.DataFrame()),
                             cmds_sim, cmds_fut)
    df_lignes  = safe_concat(tables.get("lignes_commande", pd.DataFrame()),
                             lignes_sim, lignes_fut)

    # Normaliser les ids commandes/lots si Supabase utilise "id"
    for df, col_map in [(df_lots, {"id":"lot_id"}),
                        (df_cmds, {"id":"commande_id"})]:
        for old, new in col_map.items():
            if old in df.columns and new not in df.columns:
                df.rename(columns={old: new}, inplace=True)

    # Ajouter produit_id dans lignes si absent (via lot)
    if "produit_id" not in df_lignes.columns and not df_lots.empty and "lot_id" in df_lots.columns:
        lot_prod = df_lots[["lot_id","produit_id"]].drop_duplicates()
        df_lignes = df_lignes.merge(lot_prod, on="lot_id", how="left")

    # Dédoublonner
    if "lot_id" in df_lots.columns:
        df_lots = df_lots.drop_duplicates(subset=["lot_id"])
    if "commande_id" in df_cmds.columns:
        df_cmds = df_cmds.drop_duplicates(subset=["commande_id"])

    print(f"\n📦 Résultat final (réel + simulé) :")
    print(f"   produits         : {len(df_produits)}")
    print(f"   lots             : {len(df_lots)}")
    print(f"   commandes        : {len(df_cmds)}")
    print(f"   lignes_commande  : {len(df_lignes)}")

    return {
        "produits":        df_produits,
        "lots":            df_lots,
        "commandes":       df_cmds,
        "lignes_commande": df_lignes,
    }


# ════════════════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════

def load_all_data(data_dir: str) -> tuple:
    """
    Fonction principale appelée par train.py.
    Retourne (produits_df, lots_df, commandes_df, lignes_df).
    """
    print("=" * 60)
    print("  AGRONET IA — Chargement des données (hybride)")
    print("=" * 60)

    # 1. Lire Supabase
    tables  = load_from_supabase()

    # 2. Analyser la couverture
    rapport = analyse_coverage(tables)

    # 3. Fusionner réel + simulé
    merged  = merge_real_and_simulated(tables, rapport)

    # 4. Sauvegarder CSV (cache local)
    os.makedirs(data_dir, exist_ok=True)
    merged["produits"].to_csv(       os.path.join(data_dir, "produits.csv"),        index=False)
    merged["lots"].to_csv(           os.path.join(data_dir, "lots.csv"),            index=False)
    merged["commandes"].to_csv(      os.path.join(data_dir, "commandes.csv"),       index=False)
    merged["lignes_commande"].to_csv(os.path.join(data_dir, "lignes_commande.csv"), index=False)

    print(f"\n💾 Données sauvegardées dans {data_dir}/")
    print("=" * 60)

    return (
        merged["produits"],
        merged["lots"],
        merged["commandes"],
        merged["lignes_commande"],
    )


if __name__ == "__main__":
    import sys
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    produits_df, lots_df, commandes_df, lignes_df = load_all_data(data_dir)
    print("\nAperçu produits :")
    print(produits_df[["nom","prix_standard"]].to_string() if "nom" in produits_df.columns else produits_df.head())
