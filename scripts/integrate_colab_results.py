"""
Scripts d'intégration des résultats Colab vers le projet local.

À exécuter UNIQUEMENT après avoir :
  1. Exécuté notebooks/colab_bert_finetuning.ipynb sur Google Colab (GPU T4+)
  2. Téléchargé fine_tuned_bert.zip et dézippé dans models/fine_tuned_bert/
  3. Copié metrics_plan_a_colab_bert.json dans outputs/
  4. Copié confusion_matrix_plan_a_colab_bert.png dans outputs/figures/

Usage :
  python scripts/integrate_colab_results.py
"""

import json
import os
import sys
import shutil
from pathlib import Path

# ── Chemins du projet ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
FIGURES_DIR  = OUTPUTS_DIR / "figures"
MODELS_DIR   = PROJECT_ROOT / "models"

METRICS_FILE   = OUTPUTS_DIR / "metrics_plan_a_colab_bert.json"
CM_FILE        = FIGURES_DIR / "confusion_matrix_plan_a_colab_bert.png"
MODEL_DIR      = MODELS_DIR / "fine_tuned_bert"
COMPARISON_FILE = OUTPUTS_DIR / "sentiment_comparison.json"
CONFIG_JSON    = MODEL_DIR / "config.json"

# ── Verification des prérequis ────────────────────────────────────────────────

def check_prerequisites():
    """Vérifie que tous les fichiers nécessaires sont en place."""
    errors = []
    warnings_list = []

    # 1. Métriques JSON
    if not METRICS_FILE.exists():
        errors.append(f"  MANQUANT : {METRICS_FILE.relative_to(PROJECT_ROOT)}")
        errors.append("   -> Copiez metrics_plan_a_colab_bert.json dans outputs/")

    # 2. Matrice de confusion
    if not CM_FILE.exists():
        warnings_list.append(f"  MANQUANT (non bloquant) : {CM_FILE.relative_to(PROJECT_ROOT)}")
        warnings_list.append("   -> Copiez confusion_matrix_plan_a_colab_bert.png dans outputs/figures/")

    # 3. Modèle BERT
    required_model_files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    model_files_present = list(MODEL_DIR.glob("*.safetensors")) + list(MODEL_DIR.glob("pytorch_model.bin"))
    
    if not MODEL_DIR.exists():
        errors.append(f"  MANQUANT : dossier {MODEL_DIR.relative_to(PROJECT_ROOT)}/")
        errors.append("   -> Dézippez fine_tuned_bert.zip dans models/fine_tuned_bert/")
    else:
        for rf in required_model_files:
            if not (MODEL_DIR / rf).exists():
                errors.append(f"  MANQUANT dans le modele : {rf}")
        if not model_files_present:
            errors.append(f"  MANQUANT : fichier de poids du modele (.safetensors ou pytorch_model.bin)")

    # 4. Vérification du config.json - labels corrects
    if CONFIG_JSON.exists():
        with open(CONFIG_JSON, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        id2label = cfg.get('id2label', {})
        expected = {'0': 'négatif', '1': 'neutre', '2': 'positif'}
        if id2label != expected:
            warnings_list.append(f"  ATTENTION : id2label dans config.json ne correspond pas aux labels attendus.")
            warnings_list.append(f"    Attendu   : {expected}")
            warnings_list.append(f"    Observe   : {id2label}")
            warnings_list.append(f"    -> Ce script corrigera automatiquement le config.json.")

    return errors, warnings_list


def fix_config_labels():
    """Corrige les labels dans config.json si nécessaire."""
    if not CONFIG_JSON.exists():
        return
    with open(CONFIG_JSON, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    cfg['id2label']  = {'0': 'négatif', '1': 'neutre', '2': 'positif'}
    cfg['label2id']  = {'négatif': 0, 'neutre': 1, 'positif': 2}
    cfg['num_labels'] = 3
    with open(CONFIG_JSON, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("  config.json corrigé (id2label + label2id mis à jour)")


def update_sentiment_comparison(metrics: dict):
    """Met à jour outputs/sentiment_comparison.json avec les vrais résultats Colab."""
    existing = {}
    if COMPARISON_FILE.exists():
        with open(COMPARISON_FILE, 'r', encoding='utf-8') as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = {}

    # Construire l'entrée plan_a avec les vraies métriques
    plan_a_entry = {
        "status": "SUCCESS",
        "source": "Google Colab GPU (T4+) — Exécution réelle",
        "model": metrics.get("model", "CamemBERT Fine-Tuned"),
        "base_model": metrics.get("base_model", "camembert-base"),
        "training_sample_size": metrics.get("training_sample_size"),
        "eval_sample_size": metrics.get("eval_sample_size"),
        "num_epochs": metrics.get("num_epochs"),
        "training_time_minutes": metrics.get("training_time_minutes"),
        "training_loss": metrics.get("training_loss"),
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision_weighted"),
            "recall": metrics.get("recall_weighted"),
            "f1": metrics.get("f1_weighted"),
            "f1_macro": metrics.get("f1_macro"),
            "report": metrics.get("report", {})
        }
    }

    existing["plan_a"] = plan_a_entry

    with open(COMPARISON_FILE, 'w', encoding='utf-8') as f:
        json.dump(existing, f, indent=4, ensure_ascii=False)

    print(f"  sentiment_comparison.json mis à jour avec les métriques réelles :")
    print(f"    accuracy   : {metrics.get('accuracy'):.4f}")
    print(f"    f1_macro   : {metrics.get('f1_macro'):.4f}")
    print(f"    f1_weighted: {metrics.get('f1_weighted'):.4f}")


def print_separator(char="-", width=60):
    print(char * width)


def main():
    print()
    print_separator("=")
    print("INTÉGRATION DES RÉSULTATS COLAB — Projet 3 Web Mining")
    print_separator("=")

    # 1. Vérification des prérequis
    print("\n[1/4] Vérification des prérequis...")
    errors, warnings_list = check_prerequisites()

    if warnings_list:
        print("  Avertissements :")
        for w in warnings_list:
            print(f"   {w}")

    if errors:
        print("\n  ERREURS BLOQUANTES :")
        for e in errors:
            print(f"   {e}")
        print()
        print("  Impossible de continuer. Résolvez les erreurs ci-dessus puis relancez.")
        print_separator("=")
        sys.exit(1)

    print("  Tous les fichiers nécessaires sont présents.")

    # 2. Chargement des métriques JSON issues de Colab
    print("\n[2/4] Chargement des métriques Colab...")
    with open(METRICS_FILE, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    print(f"  Métriques chargées depuis : {METRICS_FILE.name}")
    print(f"    Modèle     : {metrics.get('model', 'N/A')}")
    print(f"    Accuracy   : {metrics.get('accuracy', 'N/A')}")
    print(f"    F1 macro   : {metrics.get('f1_macro', 'N/A')}")

    # 3. Correction labels config.json
    print("\n[3/4] Vérification et correction du config.json du modèle...")
    fix_config_labels()

    # 4. Mise à jour sentiment_comparison.json
    print("\n[4/4] Mise à jour de outputs/sentiment_comparison.json...")
    update_sentiment_comparison(metrics)

    # Résumé final
    print()
    print_separator("=")
    print("INTÉGRATION TERMINÉE AVEC SUCCÈS")
    print_separator("=")
    print(f"  Modèle opérationnel : models/fine_tuned_bert/")
    print(f"  Métriques réelles   : outputs/metrics_plan_a_colab_bert.json")
    if CM_FILE.exists():
        print(f"  Confusion matrix    : outputs/figures/confusion_matrix_plan_a_colab_bert.png")
    print(f"  Comparaison JSON    : outputs/sentiment_comparison.json")
    print()
    print("  Prochaine étape : relancer src/sentiment_model.py pour valider le chargement")
    print("  ou directement : streamlit run dashboard/app.py")
    print_separator("=")
    print()


if __name__ == "__main__":
    main()
