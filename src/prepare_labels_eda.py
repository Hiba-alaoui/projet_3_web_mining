import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    print("Début de la préparation des labels et de l'EDA...")
    # Load dataset
    filepath = 'data/processed/reviews_fr_clean.csv'
    df = pd.read_csv(filepath)
    print(f"Dataset chargé: {df.shape[0]} lignes, {df.shape[1]} colonnes")
    
    # Identifier les colonnes utiles : id, text, label (qui correspond à la note - 1)
    # Les colonnes titre, produit, categorie n'existent pas dans la version mteb/amazon_reviews_multi
    print("Colonnes disponibles:", df.columns.tolist())
    
    # Construire la variable sentiment à 3 classes
    # mapping label (0-4) vers stars (1-5)
    df['stars'] = df['label'] + 1
    
    def get_sentiment(star):
        if star <= 2: return 'négatif'
        elif star == 3: return 'neutre'
        else: return 'positif'
        
    df['sentiment'] = df['stars'].apply(get_sentiment)
    
    # Longueur des avis
    df['review_length'] = df['text'].astype(str).apply(len)
    df['review_words'] = df['text'].astype(str).apply(lambda x: len(x.split()))
    
    # Save the dataframe with new labels
    out_filepath = 'data/processed/reviews_fr_labeled.csv'
    df.to_csv(out_filepath, index=False)
    print(f"Dataset avec labels sauvegardé vers {out_filepath}")
    
    # EDA and plotting
    os.makedirs('outputs/figures', exist_ok=True)
    
    # Set seaborn style temporarily to handle futurewarnings differently if needed
    sns.set_theme(style="whitegrid")
    
    # 1. Distribution des notes
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x='stars', palette='viridis', hue='stars', legend=False)
    plt.title('Distribution des notes (étoiles)')
    plt.xlabel('Notes')
    plt.ylabel('Nombre d\'avis')
    plt.savefig('outputs/figures/distribution_notes.png', bbox_inches='tight')
    plt.close()
    
    # 2. Distribution des classes de sentiment
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x='sentiment', order=['négatif', 'neutre', 'positif'], palette='coolwarm', hue='sentiment', legend=False)
    plt.title('Distribution des classes de sentiment')
    plt.xlabel('Sentiment')
    plt.ylabel('Nombre d\'avis')
    plt.savefig('outputs/figures/distribution_sentiment.png', bbox_inches='tight')
    plt.close()
    
    # 3. Distribution de la longueur des avis (en mots)
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='review_words', bins=50, kde=True, color='skyblue')
    plt.title('Distribution de la longueur des avis (nombre de mots)')
    plt.xlabel('Nombre de mots')
    plt.ylabel('Fréquence')
    plt.xlim(0, df['review_words'].quantile(0.95)) # Couper la longue queue pour une meilleure visibilité
    plt.savefig('outputs/figures/distribution_longueur_mots.png', bbox_inches='tight')
    plt.close()
    
    # 4. Longueur des avis par note
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='stars', y='review_words', palette='viridis', hue='stars', legend=False)
    plt.title('Longueur des avis selon la note')
    plt.xlabel('Notes')
    plt.ylabel('Nombre de mots')
    plt.ylim(0, df['review_words'].quantile(0.95))
    plt.savefig('outputs/figures/longueur_mots_par_note.png', bbox_inches='tight')
    plt.close()
    
    print("\nGénération des graphiques terminée et sauvegardée dans 'outputs/figures/'.")
    
    # Print examples
    print("\nExemples d'avis par sentiment:")
    for sent in ['négatif', 'neutre', 'positif']:
        print(f"\n--- Sentiment: {sent} ---")
        sample = df[df['sentiment'] == sent].sample(2, random_state=42)
        for _, row in sample.iterrows():
            print(f"[{row['stars']} étoiles] {str(row['text'])[:150]}...")

if __name__ == '__main__':
    main()
