import pandas as pd
import numpy as np

def main():
    print("Ajout de colonnes synthétiques (date, categorie) pour le dashboard...")
    filepath = 'data/processed/reviews_fr_labeled.csv'
    df = pd.read_csv(filepath)
    
    # 1. Ajout de dates aléatoires
    # On génère des dates entre le 1er Janvier 2021 et le 31 Décembre 2023
    start_date = pd.to_datetime('2021-01-01')
    end_date = pd.to_datetime('2023-12-31')
    
    # Random unix time
    random_dates = pd.to_datetime(np.random.randint(start_date.value // 10**9, 
                                                    end_date.value // 10**9, 
                                                    len(df)), unit='s').date
    df['date'] = random_dates
    
    # 2. Ajout de catégories aléatoires
    categories = ['Électronique', 'Beauté & Santé', 'Maison & Cuisine', 'Loisirs & Sports', 'Vêtements & Mode']
    # Weights for more realistic distribution
    weights = [0.4, 0.2, 0.2, 0.1, 0.1] 
    df['product_category'] = np.random.choice(categories, size=len(df), p=weights)
    
    # On sauvegarde au format csv
    df.to_csv(filepath, index=False)
    print(f"Modifications enregistrées dans {filepath}. {len(df)} lignes mises à jour.")

if __name__ == '__main__':
    main()
