# 🌱 Agronet IA — Module Intelligence Artificielle

Microservice Python d'analyse et de recommandations intelligentes pour la ferme maraîchère **Agronet** (Togo).

---

## 📦 Stack technique

| Composant | Technologie |
|-----------|-------------|
| API REST | FastAPI + Uvicorn |
| ML | Scikit-learn (Ridge Regression) |
| Data | Pandas + NumPy |
| Graphes | Matplotlib |
| Stockage | Fichiers CSV + Modèles .pkl |
| Backend app | Supabase (PostgreSQL) |
| Frontend | Flutter |

---

## 🗂️ Structure du projet

```
agronet_ia/
├── data/
│   ├── generate_data.py        # Génération de 18 mois de données simulées
│   ├── produits.csv            # Généré automatiquement
│   ├── lots.csv
│   ├── commandes.csv
│   └── lignes_commande.csv
├── models/
│   ├── train.py                # Entraînement + sauvegarde modèles
│   ├── demand_model.pkl        # Modèle Ridge (auto-généré)
│   ├── label_encoder.pkl
│   ├── sigma.pkl
│   ├── historique_agg.pkl
│   └── lots_risques.pkl
├── api/
│   └── main.py                 # FastAPI endpoints
├── graphs/                     # Graphes PNG par produit (auto-générés)
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Lancement

### 1. Cloner le repo
```bash
git clone https://github.com/VOTRE_USERNAME/agronet-ia.git
cd agronet-ia
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. (Optionnel) Générer les données simulées manuellement
```bash
python data/generate_data.py
```

### 4. Entraîner les modèles
```bash
python models/train.py
```

### 5. Lancer l'API
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

> ⚡ **Auto-bootstrap** : Si les modèles n'existent pas, l'API les génère automatiquement au démarrage.

---

## 📡 Endpoints API

**Base URL** : `http://localhost:8000`

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| `GET` | `/health` | Vérification de santé |
| `GET` | `/previsions?mois=2026-03` | Prévisions de demande mensuelle |
| `GET` | `/risques` | Lots à risque d'expiration |
| `GET` | `/recommandations?mois=2026-03` | Recommandations PRIX/PRODUCTION/STOCK |
| `GET` | `/graphes/{produit}` | Graphe PNG (tomate, piment, gombo…) |
| `GET` | `/graphes/{produit}/base64` | Graphe encodé base64 (pour Flutter) |
| `GET` | `/produits` | Liste des produits |
| `GET` | `/dashboard?mois=2026-03` | Synthèse complète pour dashboard Flutter |

### Exemples

```bash
# Santé
curl http://localhost:8000/health

# Prévisions mars 2026
curl "http://localhost:8000/previsions?mois=2026-03"

# Lots à risque élevé uniquement
curl "http://localhost:8000/risques?score_min=70"

# Recommandations
curl "http://localhost:8000/recommandations?mois=2026-03"

# Graphe tomate
curl "http://localhost:8000/graphes/tomate" --output tomate.png

# Dashboard complet
curl "http://localhost:8000/dashboard?mois=2026-03"
```

---

## 📊 Exemples de réponses

### `/previsions?mois=2026-03`
```json
[
  {
    "produit": "Tomate",
    "mois": "2026-03",
    "quantite_prevue": 420,
    "intervalle_bas": 378,
    "intervalle_haut": 462
  }
]
```

### `/risques`
```json
[
  {
    "lot_id": "lot_p1_202601",
    "produit": "Tomate",
    "jours_restants": 3,
    "score_risque": 91,
    "qte_restante": 120,
    "taux_ecoulement": 0.012,
    "recommandation": "⛔ URGENT — Baisser le prix immédiatement (3 jours restants)"
  }
]
```

### `/recommandations?mois=2026-03`
```json
[
  {
    "produit": "Tomate",
    "mois": "2026-03",
    "stock_actuel": 850,
    "demande_prevue": 420,
    "recommandations": [
      {
        "type": "PRODUCTION",
        "action": "réduire",
        "valeur_suggeree": 170,
        "raison": "Surplus prévu de 430 kg — réduire la production de 170 kg"
      },
      {
        "type": "PRIX",
        "action": "baisser",
        "valeur_suggeree": 680,
        "raison": "Écouler le surplus avant péremption — baisse de 15% recommandée"
      }
    ]
  }
]
```

---

## 🤖 Logique des modèles

### Objectif 1 — Prévision de demande
- **Modèle** : Ridge Regression
- **Features** : t (index temporel), t², mois, mois², produit encodé
- **Output** : quantité prévue ± intervalle de confiance (±1.5σ des résidus)

### Objectif 2 — Score de risque lots
- Calcul basé sur : jours restants avant expiration + taux d'écoulement historique
- **Score 0–100** : 70+ = risque élevé, 90+ = urgent

### Objectif 3 — Recommandations
- **PRIX ↑** si demande > stock × 1.2
- **PRIX ↓** si demande < stock × 0.8 ou lot à risque > 70
- **PRODUCTION ↑/↓** selon déséquilibre offre/demande
- **STOCK** opportunité si en pleine saison (coefficient saisonnier)

---

## 🌐 Déploiement (Railway / Render)

### Railway
```bash
# Installer Railway CLI
npm i -g @railway/cli
railway login
railway init
railway up
```

### Render
1. Connecter le repo GitHub sur [render.com](https://render.com)
2. Type : **Web Service**
3. Build Command : `pip install -r requirements.txt && python models/train.py`
4. Start Command : `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

---

## 🔧 Configuration Supabase (optionnel)

Créer un fichier `.env` à la racine :
```env
SUPABASE_URL=https://vkzdwlijgvqnwyssyrls.supabase.co
SUPABASE_ANON_KEY=votre_cle_ici
```

> Le module utilise les données simulées par défaut. Pour connecter Supabase, modifier `data/generate_data.py` pour interroger l'API Supabase.

---

## 📱 Intégration Flutter

```dart
// Exemple d'appel depuis Flutter
final response = await http.get(
  Uri.parse('http://VOTRE_URL/dashboard?mois=2026-03'),
);
final data = jsonDecode(response.body);
```

Le endpoint `/dashboard` est optimisé pour le dashboard admin Flutter : il retourne prévisions, alertes urgentes et recommandations prioritaires en un seul appel.

---

## 👨‍💻 Auteur
Projet scolaire — Module IA/Big Data, Application Agronet, Togo 🇹🇬
