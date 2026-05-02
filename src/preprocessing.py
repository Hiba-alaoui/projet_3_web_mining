import pandas as pd
import re
import html
import subprocess
import os

# ----- Configuration du prétraitement -----
try:
    import spacy
    if not spacy.util.is_package("fr_core_news_sm"):
        print("Le modèle 'fr_core_news_sm' n'est pas trouvé. Téléchargement en cours...")
        subprocess.run(["python", "-m", "spacy", "download", "fr_core_news_sm"], check=True)
    # Chargement allégé pour la performance
    nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])
    SPACY_AVAILABLE = True
except Exception as e:
    print("SpaCy non disponible ou erreur :", e)
    SPACY_AVAILABLE = False

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text) # Suppression entités HTML
    text = re.sub(r'<[^>]+>', ' ', text) # Suppression balises HTML
    text = re.sub(r'http\S+|www\.\S+', '', text) # Suppression URLs
    # Gestion des emojis et ponctuation: on retire ce qui n'est pas alphanumérique, espace ou accent
    # Cela supprimera la ponctuation et les emojis compliqués, simplifiant le NLP textuel.
    text = re.sub(r'[^\w\sÀ-ÿ]', ' ', text) 
    text = text.lower() # Normalisation en minuscule
    text = re.sub(r'\s+', ' ', text).strip() # Suppression espaces multiples
    return text

def preprocess_dataset(input_file, output_file):
    print(f"--- Lancement du prétraitement ---")
    df = pd.read_csv(input_file)
    print(f"Dimensions initiales : {df.shape}")
    
    # 1. Gestion des valeurs manquantes
    df = df.dropna(subset=['text'])
    
    # 2. Suppression des doublons
    df = df.drop_duplicates(subset=['text'])
    print(f"Dimensions après suppression des NA et doublons : {df.shape}")
    
    # 3. Nettoyage de base (regex)
    print("Étape 1/2 : Nettoyage regex du texte (HTML, URLs, emojis, normalisation)...")
    df['text_clean'] = df['text'].apply(clean_text)
    
    # 4. Lemmatisation (SpaCy)
    print(f"Étape 2/2 : Lemmatisation (SpaCy disponible : {SPACY_AVAILABLE})...")
    if SPACY_AVAILABLE:
        texts = df['text_clean'].tolist()
        # On utilise nlp.pipe pour le traitement par lots (plus rapide)
        docs = nlp.pipe(texts, batch_size=2000)
        lemmatized_texts = []
        for i, doc in enumerate(docs):
            # On ne garde que les mots qui ne sont pas des stop words de ponctuation ou d'espace
            lemmatized_texts.append(" ".join([token.lemma_ for token in doc if not token.is_space]))
            if (i+1) % 20000 == 0:
                print(f"  Progression : {i+1} / {len(texts)} avis traités...")
        df['text_clean'] = lemmatized_texts
    else:
        print("  Fallback: Application d'un nettoyage basique sans lemmatisation du fait de l'absence de SpaCy.")

    # Nettoyage des lignes qui seraient vides après le traitement
    df = df[df['text_clean'].str.strip() != ""]
    
    df.to_csv(output_file, index=False)
    print(f"Prétraitement terminé. Sauvegarde dans {output_file}")
    print(f"Dimensions finales : {df.shape}")

if __name__ == "__main__":
    in_path = os.path.join("data", "processed", "reviews_fr_raw.csv")
    out_path = os.path.join("data", "processed", "reviews_fr_clean.csv")
    preprocess_dataset(in_path, out_path)
