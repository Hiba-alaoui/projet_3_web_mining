import pandas as pd
import numpy as np
import os
import joblib

def main():
    print("Debut de l'Etape 7 - Topic Modeling avec BERTopic")
    
    # Imports tardifs pour ne pas ralentir le chargement initial si erreurs
    try:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print(f"Erreur d'importation : {e}")
        print("Assurez-vous que bertopic et sentence-transformers sont installés dans cet environnement.")
        return

    filepath = 'data/processed/reviews_fr_labeled.csv'
    if not os.path.exists(filepath):
        print(f"Erreur: Fichier {filepath} introuvable.")
        return
        
    df = pd.read_csv(filepath)
    df = df.dropna(subset=['text_clean', 'stars'])
    
    # Pour s'assurer de performances fluides en local, on échantillonne fortement (ex: 1500 avis)
    SAMPLE_SIZE = 1500
    if len(df) > SAMPLE_SIZE:
        print(f"Extraction de {SAMPLE_SIZE} avis aleatoires (au lieu de {len(df)})")
        df_sample = df.sample(SAMPLE_SIZE, random_state=42).copy()
    else:
        df_sample = df.copy()
        
    docs = df_sample['text_clean'].tolist()
    
    print("Chargement du modele de plongement (embeddings)...")
    embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    
    print("Initialisation de BERTopic (min_topic_size=15)...")
    topic_model = BERTopic(embedding_model=embedding_model, min_topic_size=15, language="french")
    
    print("Apprentissage des themes (UMAP -> HDBSCAN -> c-TF-IDF)...")
    topics, probabilities = topic_model.fit_transform(docs)
    
    df_sample['Topic'] = topics
    
    # 1. Extraction Table theme -> frequence
    print("Extraction des statistiques thematiques...")
    topic_info = topic_model.get_topic_info()
    os.makedirs('outputs/topics', exist_ok=True)
    topic_info.to_csv('outputs/topics/theme_frequence.csv', index=False)
    print("-> Table theme -> frequence sauvegardee dans 'outputs/topics/theme_frequence.csv'")
    
    # Filtrer le bruit (Topic -1)
    df_filtered = df_sample[df_sample['Topic'] != -1]
    
    # 2. Table theme -> note moyenne
    theme_note = df_filtered.groupby('Topic')['stars'].mean().reset_index()
    theme_note = theme_note.rename(columns={'stars': 'note_moyenne'})
    theme_note = theme_note.merge(topic_info[['Topic', 'Name', 'Count']], on='Topic', how='left')
    theme_note.to_csv('outputs/topics/theme_note_moyenne.csv', index=False)
    print("-> Table theme -> note moyenne sauvegardee dans 'outputs/topics/theme_note_moyenne.csv'")
    
    # 3. Donnees pour heatmap theme -> note
    heatmap_data = pd.crosstab(df_filtered['Topic'], df_filtered['stars'])
    heatmap_data = heatmap_data.reset_index().merge(topic_info[['Topic', 'Name']], on='Topic')
    heatmap_data.to_csv('outputs/topics/donnees_heatmap_theme_note.csv', index=False)
    print("-> Donnees pour heatmap sauvegardees dans 'outputs/topics/donnees_heatmap_theme_note.csv'")
    
    # 4. Test du Chi2 (Independance entre Theme et Note)
    try:
        from scipy.stats import chi2_contingency
        contingency_table = pd.crosstab(df_filtered['Topic'], df_filtered['stars'])
        chi2, p, dof, expected = chi2_contingency(contingency_table)
        print(f"\n--- Test du Chi-deux (Theme vs Note) ---")
        print(f"Chi2 = {chi2:.2f}, p-value = {p:.2e}")
        if p < 0.05:
            print("=> Il existe une association statistiquement significative.")
        else:
            print("=> L'association n'est pas significative.")
        
        # Sauvegarde du resultat
        with open('outputs/topics/chi2_results.json', 'w') as f:
            import json
            json.dump({'chi2': float(chi2), 'p_value': float(p), 'significant': bool(p < 0.05)}, f)
    except Exception as e:
        print(f"Erreur lors du test Chi2 : {e}")
        
    topic_names = dict(zip(topic_info['Topic'], topic_info['Name']))
    joblib.dump(topic_names, 'outputs/topics/topic_names.pkl')
    
    print("\nEtape 7 terminee avec succes !")

if __name__ == '__main__':
    main()
