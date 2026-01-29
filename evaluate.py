# evaluate.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

# ========== Dataset Class (same as train.py) ==========
class FakeNewsDataset:
    def __init__(self, csv_file, token_to_idx=None, max_length=128, tfidf_vectorizer=None, fit_tfidf=True):
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        
        self.data['clean_title'] = self.data['clean_title'].fillna('').astype(str)
        self.data['processed_text'] = self.data['clean_title'].apply(self._process_text)
        
        self.texts = self.data['processed_text'].tolist()
        self.labels = self.data['2_way_label'].tolist()
        
        self.token_to_idx = token_to_idx
        
        if tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=2000,
                stop_words='english',
                min_df=2,
                max_df=0.9,
                ngram_range=(1, 3)
            )
            if fit_tfidf:
                self.tfidf_features = self.tfidf_vectorizer.fit_transform(self.texts).toarray()
        else:
            self.tfidf_vectorizer = tfidf_vectorizer
            self.tfidf_features = self.tfidf_vectorizer.transform(self.texts).toarray()
        
        self.style_features = self._extract_style_features()
        
        if self.style_features is not None:
            self.all_features = np.hstack([self.tfidf_features, self.style_features])
        else:
            self.all_features = self.tfidf_features
    
    def _process_text(self, text):
        text = str(text).lower()
        text = re.sub(r'[^\w\s!?\-:]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _extract_style_features(self):
        features = []
        for text in self.data['clean_title'].tolist():
            text = str(text)
            char_count = len(text)
            word_count = len(text.split())
            uppercase_chars = sum(1 for c in text if c.isupper())
            uppercase_ratio = uppercase_chars / max(1, char_count)
            excl_count = text.count('!')
            quest_count = text.count('?')
            colon_count = text.count(':')
            
            emotional_words = ['breaking', 'exclusive', 'shocking', 'secret', 'alert',
                             'crisis', 'emergency', 'warning', 'danger', 'threat',
                             'exposed', 'uncovered', 'revealed', 'hoax', 'conspiracy',
                             'scandal', 'cover-up', 'truth', 'reality', 'facts']
            
            emotional_count = sum(1 for word in emotional_words if word in text.lower())
            
            formal_words = ['report', 'study', 'research', 'analysis', 'data',
                          'experts', 'discuss', 'findings', 'results', 'indicates',
                          'shows', 'improvements', 'developments', 'advances',
                          'trends', 'patterns', 'consequences', 'implications']
            
            formal_count = sum(1 for word in formal_words if word in text.lower())
            
            features.append([
                char_count / 100,
                word_count / 20,
                uppercase_ratio,
                excl_count,
                quest_count,
                colon_count,
                emotional_count / 5,
                formal_count / 5,
                emotional_count / max(1, word_count),
                formal_count / max(1, word_count)
            ])
        
        return np.array(features, dtype=np.float32)
    
    def _text_to_ids(self, text):
        tokens = text.split()[:self.max_length]
        ids = [self.token_to_idx.get(token, self.token_to_idx['<UNK>']) for token in tokens]
        
        if len(ids) < self.max_length:
            ids += [self.token_to_idx['<PAD>']] * (self.max_length - len(ids))
        else:
            ids = ids[:self.max_length]
        
        return ids
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        text_ids = self._text_to_ids(text)
        features = self.all_features[idx]
        label = self.labels[idx]
        
        return {
            'text_ids': torch.tensor(text_ids, dtype=torch.long),
            'features': torch.tensor(features, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long)
        }

# ========== Model Classes (same as train.py) ==========
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, num_filters=100, filter_sizes=[3,4,5]):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embedding_dim)) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = torch.relu(conv(x)).squeeze(3)
            pool_out = torch.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pool_out)
        
        x = torch.cat(conv_outputs, 1)
        return self.dropout(x)

class MultimodalModel(nn.Module):
    def __init__(self, vocab_size, feature_dim, embedding_dim=128, num_filters=100, num_classes=2):
        super().__init__()
        self.text_cnn = TextCNN(vocab_size, embedding_dim, num_filters)
        self.feature_fc = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        cnn_output_dim = num_filters * len([3,4,5])
        fusion_input_dim = cnn_output_dim + 128
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, text_ids, features):
        cnn_features = self.text_cnn(text_ids)
        feature_emb = self.feature_fc(features)
        combined = torch.cat([cnn_features, feature_emb], dim=1)
        return self.fusion(combined)

# ========== Evaluation Function ==========
def evaluate():
    print("="*60)
    print("EVALUATING MULTIMODAL MODEL")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Check for model
    if not os.path.exists('outputs/models/best_model.pth'):
        print("Error: Model not found. Please run train.py first.")
        return
    
    # Load model
    print("\n[1/3] Loading model...")
    checkpoint = torch.load('outputs/models/best_model.pth', map_location=device)
    
    # Load test data (use cleaned if available)
    print("\n[2/3] Loading test data...")
    if os.path.exists('data_clean/test_clean.csv'):
        test_path = 'data_clean/test_clean.csv'
        print("Using cleaned test data")
    else:
        test_path = 'data/test.csv'
        print("Using original test data")
    
    test_dataset = FakeNewsDataset(test_path,
                                   token_to_idx=checkpoint['vocab'],
                                   tfidf_vectorizer=checkpoint['tfidf_vectorizer'],
                                   fit_tfidf=False)
    
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # Initialize model
    vocab_size = len(checkpoint['vocab'])
    feature_dim = test_dataset.all_features.shape[1]
    
    config = checkpoint.get('config', {
        'embedding_dim': 128,
        'num_filters': 100
    })
    
    model = MultimodalModel(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        embedding_dim=config['embedding_dim'],
        num_filters=config['num_filters']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Evaluation
    print("\n[3/3] Evaluating on test set...")
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            text_ids = batch['text_ids'].to(device)
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(text_ids, features)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    # Classification report
    report = classification_report(all_labels, all_preds, target_names=['Real', 'Fake'])
    
    # Print results
    print("\n" + "="*60)
    print("TEST SET EVALUATION RESULTS")
    print("="*60)
    
    print(f"\nBasic Metrics:")
    print(f"  Accuracy:     {accuracy:.4f}")
    print(f"  Precision:    {precision:.4f}")
    print(f"  Recall:       {recall:.4f}")
    print(f"  F1-Score:     {f1:.4f}")
    print(f"  ROC AUC:      {roc_auc:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {tn:3d}")
    print(f"  False Positives: {fp:3d}")
    print(f"  False Negatives: {fn:3d}")
    print(f"  True Positives:  {tp:3d}")
    
    print(f"\nClass Distribution:")
    print(f"  Real news: {sum(1 for l in all_labels if l == 0):3d}")
    print(f"  Fake news: {sum(1 for l in all_labels if l == 1):3d}")
    
    print(f"\nDetailed Report:")
    print(report)
    print("="*60)
    
    # Visualization
    print("\nGenerating visualizations...")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('outputs/plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Confusion matrix saved")
    
    # 2. ROC Curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/plots/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ ROC curve saved")
    
    # 3. Metrics Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
    values = [accuracy, precision, recall, f1, roc_auc]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red', 'purple'])
    plt.ylim(0, 1.05)
    plt.ylabel('Score')
    plt.title('Model Performance Metrics')
    
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('outputs/plots/metrics_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Metrics chart saved")
    
    # Save results
    import json
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'specificity': float(specificity),
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'test_set_stats': {
            'total': len(all_labels),
            'real': int(sum(1 for l in all_labels if l == 0)),
            'fake': int(sum(1 for l in all_labels if l == 1))
        }
    }
    
    with open('outputs/plots/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary
    summary = f"""
    ========================================================
    EVALUATION SUMMARY
    ========================================================
    Test Set: {len(all_labels)} samples
      Real: {sum(1 for l in all_labels if l == 0)}
      Fake: {sum(1 for l in all_labels if l == 1)}
    
    Performance:
      Accuracy:  {accuracy:.4f}
      Precision: {precision:.4f}
      Recall:    {recall:.4f}
      F1-Score:  {f1:.4f}
      ROC AUC:   {roc_auc:.4f}
    
    Confusion Matrix:
                Predicted
                Real   Fake
      Actual  Real   {tn:4d}   {fp:4d}
              Fake   {fn:4d}   {tp:4d}
    ========================================================
    """
    
    print(summary)
    
    with open('outputs/plots/evaluation_summary.txt', 'w') as f:
        f.write(summary)
    
    print("✓ Evaluation complete! Check outputs/plots/ for results.")
    return results

if __name__ == '__main__':
    evaluate()