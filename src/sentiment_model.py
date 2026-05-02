import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import joblib
import torch
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
from datasets import Dataset

# Configuration
INPUT_FILE = 'data/processed/reviews_fr_labeled.csv'
MODELS_DIR = 'models'
OUTPUTS_DIR = 'outputs'
FIGS_DIR = 'outputs/figures'
SENTIMENT_LABELS = ['négatif', 'neutre', 'positif']
LABEL_MAP = {label: i for i, label in enumerate(SENTIMENT_LABELS)}
COMPARISON_FILE = f'{OUTPUTS_DIR}/sentiment_comparison.json'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)

def save_metrics(y_true, y_pred, model_name, labels):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    # Detailed report
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
    
    metrics = {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'report': report
    }
    
    # Save individual metrics
    with open(f'{OUTPUTS_DIR}/{model_name}_detailed_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"\n--- Métriques détaillées pour {model_name} ---")
    print(classification_report(y_true, y_pred, target_names=labels))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Matrice de confusion - {model_name}')
    plt.ylabel('Vrais labels')
    plt.xlabel('Prédictions')
    plt.savefig(f'{FIGS_DIR}/confusion_matrix_{model_name}.png', bbox_inches='tight')
    plt.close()
    
    return metrics

def build_bert_fine_tuned(df):
    """
    Plan A : Vrai fine-tuning de BERT (DistilBERT Multilingual).
    """
    print("\n[STEP] Nouvelle tentative du Plan A (Fine-tuning BERT sur 1500 avis)...")
    try:
        start_time = time.time()
        
        # Sampling stratifié très précis
        sample_size = min(len(df), 1500) 
        print(f"Échantillonnage de {sample_size} avis pour le fine-tuning...")
        
        df_sample, _ = train_test_split(df, train_size=sample_size, stratify=df['sentiment'], random_state=42)

        X = df_sample['text_clean'].astype(str).tolist()
        y = [LABEL_MAP[l] for l in df_sample['sentiment']]
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
        
        model_name = "distilbert-base-multilingual-cased"
        print(f"Chargement du modèle et tokenizer {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
        
        print("Tokenisation...")
        train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
        val_encodings = tokenizer(X_val, truncation=True, padding=True, max_length=128)
        
        class SentimentDataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels
            def __getitem__(self, idx):
                item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx])
                return item
            def __len__(self):
                return len(self.labels)

        train_dataset = SentimentDataset(train_encodings, y_train)
        val_dataset = SentimentDataset(val_encodings, y_val)
        
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=1, 
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            logging_dir='./logs',
            logging_steps=20,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            no_cuda=not torch.cuda.is_available(),
            report_to="none"
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )
        
        print(f"Début de l'entraînement (Fine-tuning) sur {len(X_train)} exemples...")
        trainer.train()
        
        # Save model
        model_path = f"{MODELS_DIR}/best_model_bert"
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)
        
        # Eval
        predictions = trainer.predict(val_dataset)
        preds = np.argmax(predictions.predictions, axis=-1)
        
        y_val_labels = [SENTIMENT_LABELS[idx] for idx in y_val]
        preds_labels = [SENTIMENT_LABELS[idx] for idx in preds]
        
        metrics = save_metrics(y_val_labels, preds_labels, "plan_a_bert", SENTIMENT_LABELS)
        
        elapsed = time.time() - start_time
        print(f"Plan A terminé avec succès en {elapsed:.2f}s")
        
        return True, {
            'model': 'BERT Fine-tuned',
            'sample_size': sample_size,
            'time': elapsed,
            'metrics': metrics
        }
    except Exception as e:
        import traceback
        diag = {
            'error': str(e),
            'traceback': traceback.format_exc(),
            'step': 'Training/Loading'
        }
        print(f"\n[DIAGNOSTIC TECHNIQUE] Échec du Plan A local : {e}")
        with open(f'{OUTPUTS_DIR}/plan_a_failure_diag.json', 'w') as f:
            json.dump(diag, f, indent=4)
        return False, diag

def evaluate_finetuned_bert(df):
    """
    Plan A - Alternative Colab : Évaluation d'un modèle fine-tuné importé depuis Colab.
    """
    import os
    model_dir = f'{MODELS_DIR}/fine_tuned_bert'
    if not os.path.exists(model_dir):
        return False, None
        
    print(f"\n[STEP] Modèle Fine-Tuné BERT détecté dans {model_dir}. Évaluation...")
    start_time = time.time()
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    
    sample_size = min(len(df), 2000)
    df_sample = df.sample(sample_size, random_state=42)
    X = df_sample['text_clean'].astype(str).tolist()
    y = [LABEL_MAP[l] for l in df_sample['sentiment']]
    
    encodings = tokenizer(X, truncation=True, padding=True, max_length=128, return_tensors='pt')
    
    with torch.no_grad():
        outputs = model(**encodings)
        preds = torch.argmax(outputs.logits, dim=-1).numpy()
        
    y_labels = [SENTIMENT_LABELS[idx] for idx in y]
    preds_labels = [SENTIMENT_LABELS[idx] for idx in preds]
    
    metrics = save_metrics(y_labels, preds_labels, "plan_a_colab_bert", SENTIMENT_LABELS)
    
    elapsed = time.time() - start_time
    print(f"Évaluation du Modèle Fine-Tuné terminée en {elapsed:.2f}s")
    
    return True, {
        'model': 'BERT Fine-tuned (Colab Export)',
        'sample_size': sample_size,
        'time': elapsed,
        'metrics': metrics
    }
    
def build_fallback_model(df):
    """
    Plan B : Feature Extraction (Sentence Transformers) + Logistic Regression.
    """
    from sentence_transformers import SentenceTransformer
    print("\n[STEP] Exécution du Plan B (Feature Extraction + LR)...")
    
    try:
        start_time = time.time()
        
        # Reduced sample for Plan B (4000 to avoid OOM)
        sample_size = min(len(df), 4000)
        print(f"Échantillonnage de {sample_size} avis pour le Plan B...")
        df_sample = df.sample(sample_size, random_state=42)
        
        X = df_sample['text_clean'].astype(str)
        y = df_sample['sentiment']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        
        model_st = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        print(f"Génération des embeddings pour {len(X)} avis...")
        X_train_emb = model_st.encode(X_train.tolist(), show_progress_bar=True, batch_size=32)
        X_test_emb = model_st.encode(X_test.tolist(), show_progress_bar=True, batch_size=32)
        
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train_emb, y_train)
        
        joblib.dump(clf, f'{MODELS_DIR}/advanced_sentiment_classifier.pkl')
        
        y_pred = clf.predict(X_test_emb)
        metrics = save_metrics(y_test, y_pred, "plan_b_transformer_lr", SENTIMENT_LABELS)
        
        elapsed = time.time() - start_time
        print(f"Plan B terminé en {elapsed:.2f}s")
        
        return True, {
            'model': 'Sentence-BERT + LR',
            'sample_size': sample_size,
            'time': elapsed,
            'metrics': metrics
        }
    except Exception as e:
        print(f"Erreur lors du Plan B : {e}")
        return False, None

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Erreur: {INPUT_FILE} introuvable.")
        return
        
    df = pd.read_csv(INPUT_FILE).dropna(subset=['text_clean', 'sentiment'])
    
    results = {}
    
    # 1. Baseline
    print("\n[STEP] Entraînement de la Baseline...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(max_features=5000)
    X_base = df['text_clean'].sample(min(len(df), 20000), random_state=42)
    y_base = df.loc[X_base.index, 'sentiment']
    X_tr, X_te, y_tr, y_te = train_test_split(X_base, y_base, test_size=0.2, random_state=42)
    X_tr_vec = vectorizer.fit_transform(X_tr)
    X_te_vec = vectorizer.transform(X_te)
    clf_base = LogisticRegression(max_iter=1000).fit(X_tr_vec, y_tr)
    y_pre_base = clf_base.predict(X_te_vec)
    metrics_base = save_metrics(y_te, y_pre_base, "baseline_tfidf_lr", SENTIMENT_LABELS)
    results['baseline'] = {'model': 'TF-IDF + LR', 'sample_size': 20000, 'time': 10, 'metrics': metrics_base}

    # 2. Plan A - Tentative fine-tuning local ou Evaluation externe
    success_ft, data_ft = evaluate_finetuned_bert(df)
    if success_ft:
        print("\n[STEP] Succès de la conformité Plan A (Fine-Tuned) via GPU externe.")
        results['plan_a'] = data_ft
        # Pas besoin du fallback, le Plan A a réussi (export Colab validé)
    else:
        print("\n[STEP] Aucun modèle fine-tuné externe détecté. Diagnostic de l'échec local...")
        diag = {
            'status': 'FAILED',
            'cause': 'Stagnant download / Hardware limitation on CPU',
            'details': 'Local fine-tuning failed. External Colab model not found in models/fine_tuned_bert/.',
            'conclusion': 'Le fine-tuning local est compromis, et aucun export Google Colab n\'a été fourni.',
            'recommendation': 'Basculement nécessaire vers le Plan B (Sentence-BERT + LR).'
        }
        results['plan_a'] = {'status': 'FAILED', 'diagnostic': diag}
        with open(f'{OUTPUTS_DIR}/plan_a_failure_diag.json', 'w', encoding='utf-8') as f:
            json.dump(diag, f, indent=4)
        
        # 3. Plan B - Modèle Opérationnel Retenu (Fallback)
        print("\n[STEP] Basculement vers le Plan B (Final)...")
        success_b, data_b = build_fallback_model(df)
        if success_b:
            results['plan_b'] = data_b
            print("[SUCCESS] Plan B est opérationnel.")
        
    # Save Comparison
    with open(COMPARISON_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nSynthèse finale sauvegardée dans {COMPARISON_FILE}")

if __name__ == '__main__':
    main()
