# Projet 3 — Web Mining : Analyse d’opinions E-commerce

Ce projet académique complet réalise l'Extraction, l'Analyse et la Modélisation du Sentiment sur un vaste jeu de données d'avis E-commerce francophones. 

L'approche vise à produire un code **propre, réaliste, exécutable localement et modulaire**.

## 🏗️ Structure du Projet

- `data/` : Regroupe les fichiers sources bruts (`raw/`) et nettoyés/prétraités avec labels consolidés (`processed/`).
- `src/` : Scripts de traitement et de modélisation métier autonomes.
  - `preprocessing.py` : Pipeline de nettoyage du texte brut.
  - `prepare_labels_eda.py` : Extraction de la classe Sentiment (Positif, Neutre, Négatif) et tracés EDA.
  - `sentiment_model.py` : Entraînement de la *Baseline TF-IDF*, et du modèle avancé retenu par embeddings *Sentence Transformer* (`paraphrase-multilingual-MiniLM-L12-v2`). Le fine-tuning BERT (Plan A) a été écarté pour des raisons de conformité technique (absence de GPU local).
  - `topic_modeling.py` : Extraction de thèmes à l'aide de *BERTopic*.
  - `explainability.py` : Calculs de la features importance (module *SHAP* sur la Baseline).
- `notebooks/` :
  - `projet3_web_mining.ipynb` : Support narratif structuré documentant pas-à-pas les trouvailles.
- `dashboard/` :
  - `app.py` : Tableau de bord final Streamlit restituant interactivement la recherche sémantique, l'EDA globale, la matrice Thème ↔ Sentiment et les graphiques d'explicabilité SHAP.
- `models/` & `outputs/` : Dossiers mis en cache stockant les résultats intermédiaires, images, JSON et algorithmes `.pkl` pré-entraînés.

## 🚀 Guide d'Installation et Exécution

**Pré-requis** : Disposer de l'environnement virtuel avec Python 3.11.

### 1. Installation des dépendances
```bash
# Vérifier l'activation du venv (.venv)
pip install -r requirements.txt
```

### 2. (Optionnel) Re-générer les modèles
Les variables et algorithmes sont mis en cache dans `models/` et `outputs/`.
Pour relancer de zéro l'entièreté de la chaîne (de la labélisation à SHAP) :
```bash
python src/prepare_labels_eda.py
python src/sentiment_model.py
python src/topic_modeling.py
python src/explainability.py
```

### 3. Lancer le Dashboard Streamlit interactif
Ouvrez votre terminal à la racine du projet et exécutez la commande suivante :
```bash
streamlit run dashboard/app.py
# Ou de maniére ciblée dans .venv :
.\.venv\Scripts\streamlit run dashboard/app.py
```
*Le tableau de bord professionnel s'ouvrira automatiquement dans votre navigateur par défaut.*
