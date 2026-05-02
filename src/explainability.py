import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

def get_top_features_from_shap(shap_values, feature_names, class_index, top_n=20):
    """
    Extrait les top_n mots (features) les plus importants pour une classe donnée
    à partir des valeurs absolues moyennes de SHAP.
    """
    # Dans le cas de LogisticRegression multiclasse, shap_values est souvent une liste de 3 matrices
    vals = np.abs(shap_values[class_index]).mean(0)
    top_indices = np.argsort(vals)[-top_n:]
    
    top_features = []
    for i in reversed(top_indices):
        top_features.append({
            "feature": feature_names[i],
            "importance": float(vals[i])
        })
    return top_features

def main():
    print("Début de l'Étape 8 - Explicabilité SHAP")
    
    try:
        import shap
    except ImportError:
        print("Erreur: Le module 'shap' n'est pas trouvé. Veuillez l'installer.")
        return

    # 1. Justification de l'approche
    print("\n>>> Justification de l'approche SHAP :")
    print(">>> Appliquer SHAP sur des embeddings générés par un Transformer est extrêmement coûteux")
    print(">>> (Le KernelExplainer ou l'Explainer agnostique mettrait des dizaines de minutes pour quelques mots).")
    print(">>> Pour avoir un rendu réaliste, rapide et afficher des mots précis dans notre dashboard, ")
    print(">>> nous utilisons le modèle Baseline (TF-IDF + LR) comme modèle secondaire 'super-interprétable'.")

    os.makedirs('outputs/shap', exist_ok=True)
    
    baseline_clf_path = 'models/baseline_clf.pkl'
    vectorizer_path = 'models/tfidf_vectorizer.pkl'
    
    # On force l'attente / la vérification des modèles si on a cliqué sur Continue très vite
    if not os.path.exists(baseline_clf_path) or not os.path.exists(vectorizer_path):
        print(f"Erreur: Models introuvables dans 'models/'. Soit l'Étape 6 est encore en cours, soit elle a échoué.")
        return
        
    clf = joblib.load(baseline_clf_path)
    vectorizer = joblib.load(vectorizer_path)
    feature_names = vectorizer.get_feature_names_out()
    
    # 2. Charger un échantillon de données
    filepath = 'data/processed/reviews_fr_labeled.csv'
    df = pd.read_csv(filepath).dropna(subset=['text_clean', 'sentiment'])
    
    # Échantillon large suffisant pour ressortir les signaux SHAP globaux sans figer le CPU
    sample_texts = df['text_clean'].sample(1000, random_state=42).fillna("")
    X_vec = vectorizer.transform(sample_texts)
    
    # 3. Initialiser l'explainer SHAP Linéaire
    print("Calcul des SHAP values sur l'échantillon global...")
    explainer = shap.LinearExplainer(clf, X_vec)
    shap_values = explainer.shap_values(X_vec)
    
    # 4. Sauvegarder le Summary Plot (Global)
    plt.figure()
    shap.summary_plot(shap_values, X_vec, feature_names=feature_names, class_names=['Négatif', 'Neutre', 'Positif'], show=False)
    plt.savefig('outputs/shap/shap_summary_plot.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("-> Plot global SHAP sauvegardé : outputs/shap/shap_summary_plot.png")
    
    # 5. Pré-calculer les features les plus importantes
    # Pour LogisticRegression, shap_values renvoie une liste par classe
    importance_dict = {
        "négatif": get_top_features_from_shap(shap_values, feature_names, 0),
        "neutre": get_top_features_from_shap(shap_values, feature_names, 1),
        "positif": get_top_features_from_shap(shap_values, feature_names, 2)
    }
    
    with open('outputs/shap/shap_global_importance.json', 'w', encoding='utf-8') as f:
        json.dump(importance_dict, f, ensure_ascii=False, indent=4)
    print("-> Top Features exportées (JSON) pour Dashboard : outputs/shap/shap_global_importance.json")
    
    # 6. Exporter l'explainer pour Streamlit
    shap_assets = {
        'explainer': explainer,
        'vectorizer': vectorizer,
        'feature_names': feature_names,
        'model' : clf # On le garde aussi
    }
    joblib.dump(shap_assets, 'models/shap_assets.pkl')
    print("-> Assets SHAP exportés : models/shap_assets.pkl")
    
    print("\nÉtape 8 finalisée avec succès !")

if __name__ == '__main__':
    main()
