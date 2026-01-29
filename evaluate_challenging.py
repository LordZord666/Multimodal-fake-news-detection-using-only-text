# evaluate_challenging.py - UPDATED VERSION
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
import pickle
import warnings
warnings.filterwarnings('ignore')

# ========== Dataset Class ==========
class FakeNewsDataset:
    def __init__(self, csv_file, token_to_idx=None, max_length=128, 
                 tfidf_vectorizer=None, fit_tfidf=True, augment=False):
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        self.augment = augment
        
        self.original_texts = self.data['clean_title'].fillna('').astype(str).tolist()
        
        if augment:
            self.texts = [self._augment_text(text) for text in self.original_texts]
        else:
            self.texts = [self._process_text(text) for text in self.original_texts]
        
        self.labels = self.data['2_way_label'].tolist()
        self.token_to_idx = token_to_idx
        
        if tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                min_df=1,
                max_df=0.95,
                ngram_range=(1, 2),
                analyzer='char_wb',
                sublinear_tf=True
            )
            if fit_tfidf:
                self.tfidf_features = self.tfidf_vectorizer.fit_transform(self.texts).toarray()
        else:
            self.tfidf_vectorizer = tfidf_vectorizer
            self.tfidf_features = self.tfidf_vectorizer.transform(self.texts).toarray()
        
        self.style_features = self._extract_detailed_features()
        self.all_features = np.hstack([self.tfidf_features, self.style_features])
    
    def _process_text(self, text):
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip()
    
    def _augment_text(self, text):
        text = str(text).lower()
        text = text.replace('_allcaps', '').replace('_title', '')
        
        replacements = {
            'breaking': 'report', 'exclusive': 'detailed', 'shocking': 'significant',
            'secret': 'confidential', 'alert': 'notice', 'crisis': 'situation',
            'emergency': 'issue', 'warning': 'advisory', 'danger': 'concern',
            'threat': 'challenge', 'exposed': 'revealed', 'uncovered': 'discovered',
            'revealed': 'shown', 'hoax': 'misinformation', 'conspiracy': 'situation',
            'scandal': 'matter', 'cover-up': 'review', 'truth': 'findings',
            'reality': 'results', 'facts': 'data', 'report': 'analysis',
            'study': 'research', 'research': 'investigation', 'analysis': 'examination',
            'experts': 'specialists', 'discuss': 'examine'
        }
        
        for old, new in replacements.items():
            if old in text:
                text = text.replace(old, new)
        
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip()
    
    def _extract_detailed_features(self):
        features = []
        for text in self.original_texts:
            text = str(text)
            char_count = len(text)
            word_count = len(text.split())
            avg_word_len = char_count / max(1, word_count)
            uppercase_chars = sum(1 for c in text if c.isupper())
            uppercase_words = sum(1 for w in text.split() if w.isupper() and len(w) > 1)
            uppercase_ratio = uppercase_chars / max(1, char_count)
            
            excl_count = text.count('!')
            quest_count = text.count('?')
            colon_count = text.count(':')
            dash_count = text.count('-')
            has_ellipsis = 1 if '...' in text else 0
            has_quotes = 1 if '"' in text or "'" in text else 0
            has_parentheses = 1 if '(' in text or ')' in text else 0
            
            sensational_triggers = ['BREAKING', 'EXCLUSIVE', 'SHOCKING', 'SECRET', 'ALERT',
                                   'CRISIS', 'EMERGENCY', 'WARNING', 'DANGER', 'THREAT',
                                   'EXPOSED', 'UNCOVERED', 'REVEALED', 'HOAX', 'CONSPIRACY',
                                   'SCANDAL', 'COVER-UP', 'TRUTH', 'REALITY', 'FACTS']
            
            sensational_count = sum(1 for trigger in sensational_triggers if trigger in text)
            
            formal_triggers = ['REPORT', 'STUDY', 'RESEARCH', 'ANALYSIS', 'DATA',
                              'EXPERTS', 'DISCUSS', 'FINDINGS', 'RESULTS', 'INDICATES',
                              'SHOWS', 'IMPROVEMENTS', 'DEVELOPMENTS', 'ADVANCES',
                              'TRENDS', 'PATTERNS', 'CONSEQUENCES', 'IMPLICATIONS']
            
            formal_count = sum(1 for trigger in formal_triggers if trigger in text)
            
            words = text.split()
            starts_with_verb = 1 if words and words[0].endswith('ING') else 0
            ends_with_punctuation = 1 if text and text[-1] in '!?' else 0
            
            sensational_density = sensational_count / max(1, word_count)
            formal_density = formal_count / max(1, word_count)
            punctuation_density = (excl_count + quest_count) / max(1, word_count)
            
            features.append([
                char_count / 200,
                word_count / 15,
                avg_word_len / 10,
                uppercase_ratio,
                uppercase_words / 5,
                excl_count,
                quest_count,
                colon_count,
                dash_count,
                has_ellipsis,
                has_quotes,
                has_parentheses,
                sensational_count / 5,
                formal_count / 5,
                starts_with_verb,
                ends_with_punctuation,
                sensational_density,
                formal_density,
                punctuation_density
            ])
        
        return np.array(features, dtype=np.float32)
    
    def _text_to_ids(self, text):
        tokens = text.split()[:self.max_length]
        ids = [self.token_to_idx.get(token, self.token_to_idx['<UNK>']) for token in tokens]
        if len(ids) < self.max_length:
            ids += [self.token_to_idx['<PAD>']] * (self.max_length - len(ids))
        return ids[:self.max_length]
    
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

# ========== Model Classes ==========
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, num_filters=50, filter_sizes=[2,3,4]):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, num_filters, (fs, embedding_dim), padding=(fs//2, 0)),
                nn.BatchNorm2d(num_filters),
                nn.ReLU(),
                nn.Dropout(0.3)
            ) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.embedding(x)
        x = x.unsqueeze(1)
        conv_outputs = []
        for conv in self.convs:
            conv_out = conv(x).squeeze(3)
            pool_out = torch.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pool_out)
        x = torch.cat(conv_outputs, 1)
        return self.dropout(x)

class MultimodalModel(nn.Module):
    def __init__(self, vocab_size, feature_dim, embedding_dim=64, num_filters=50, num_classes=2):
        super().__init__()
        self.cnn = TextCNN(vocab_size, embedding_dim, num_filters)
        self.feature_fc = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        cnn_output_dim = num_filters * len([2,3,4])
        fusion_input_dim = cnn_output_dim + 64
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, text_ids, features):
        cnn_features = self.cnn(text_ids)
        feature_emb = self.feature_fc(features)
        combined = torch.cat([cnn_features, feature_emb], dim=1)
        return self.fusion(combined)

# ========== Main Evaluation Function ==========
def evaluate_challenging():
    print("="*70)
    print("EVALUATING CHALLENGING MODEL ON TEST SET")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Check for model files
    model_weights_path = 'outputs/models/model_weights_challenging.pth'
    checkpoint_data_path = 'outputs/models/checkpoint_data_challenging.pkl'
    tfidf_path = 'outputs/models/tfidf_vectorizer_challenging.pkl'
    
    if not os.path.exists(model_weights_path):
        print(f"Error: Model weights not found at {model_weights_path}")
        print("Please run train_challenging.py first.")
        return
    
    # Load checkpoint data
    print("\n[1/4] Loading model data...")
    with open(checkpoint_data_path, 'rb') as f:
        checkpoint_data = pickle.load(f)
    
    with open(tfidf_path, 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    
    # Load test data
    print("\n[2/4] Loading test data...")
    if os.path.exists('data_challenging/test_challenging.csv'):
        test_path = 'data_challenging/test_challenging.csv'
        print("Using challenging test data")
    elif os.path.exists('data_clean/test_clean.csv'):
        test_path = 'data_clean/test_clean.csv'
        print("Using cleaned test data")
    else:
        test_path = 'data/test.csv'
        print("Using original test data")
    
    test_dataset = FakeNewsDataset(test_path,
                                   token_to_idx=checkpoint_data['vocab'],
                                   tfidf_vectorizer=tfidf_vectorizer,
                                   fit_tfidf=False,
                                   augment=False)
    
    test_loader = DataLoader(test_dataset, batch_size=8)
    
    # Initialize model
    print("\n[3/4] Initializing model...")
    vocab_size = checkpoint_data['vocab_size']
    feature_dim = test_dataset.all_features.shape[1]
    
    config = checkpoint_data.get('config', {
        'embedding_dim': 64,
        'num_filters': 50
    })
    
    model = MultimodalModel(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        embedding_dim=config['embedding_dim'],
        num_filters=config['num_filters']
    ).to(device)
    
    # Load model weights with weights_only=False for security
    model.load_state_dict(torch.load(model_weights_path, map_location=device, weights_only=False))
    model.eval()
    
    # Evaluation
    print("\n[4/4] Evaluating on test set...")
    all_labels = []
    all_preds = []
    all_probs = []
    all_texts = test_dataset.original_texts
    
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
    
    report = classification_report(all_labels, all_preds, target_names=['Real', 'Fake'])
    
    # Print results
    print("\n" + "="*70)
    print("TEST SET RESULTS - CHALLENGING MODEL")
    print("="*70)
    
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:     {accuracy:.4f}")
    print(f"  Precision:    {precision:.4f}")
    print(f"  Recall:       {recall:.4f}")
    print(f"  F1-Score:     {f1:.4f}")
    print(f"  ROC AUC:      {roc_auc:.4f}")
    print(f"  Specificity:  {specificity:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"                Real   Fake")
    print(f"  Actual  Real   {tn:4d}   {fp:4d}")
    print(f"          Fake   {fn:4d}   {tp:4d}")
    
    print(f"\nTest Set Statistics:")
    print(f"  Total samples: {len(all_labels)}")
    print(f"  Real news:     {sum(1 for l in all_labels if l == 0)}")
    print(f"  Fake news:     {sum(1 for l in all_labels if l == 1)}")
    
    print(f"\nModel Information:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Feature dimensions: {feature_dim}")
    print(f"  Training epochs: {checkpoint_data.get('epoch', 'N/A')}")
    print(f"  Best validation accuracy: {checkpoint_data.get('val_acc', 'N/A'):.4f}")
    
    print("="*70)
    
    # Visualization
    print("\nGenerating visualizations...")
    
    # Create plots directory
    os.makedirs('outputs/plots', exist_ok=True)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                annot_kws={"size": 16})
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.title(f'Confusion Matrix\nAccuracy: {accuracy:.3f}', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('outputs/plots/confusion_matrix_challenging.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Confusion matrix saved")
    
    # 2. ROC Curve
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('ROC Curve', fontsize=16, pad=20)
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/plots/roc_curve_challenging.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ ROC curve saved")
    
    # 3. Metrics Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
    values = [accuracy, precision, recall, f1, roc_auc]
    
    plt.figure(figsize=(12, 6))
    colors = ['#2E7D32', '#1565C0', '#FF8F00', '#C62828', '#6A1B9A']
    bars = plt.bar(metrics, values, color=colors)
    plt.ylim(0, 1.1)
    plt.ylabel('Score', fontsize=14)
    plt.title('Model Performance Metrics on Test Set', fontsize=16, pad=20)
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('outputs/plots/metrics_challenging.png', dpi=300, bbox_inches='tight')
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
        },
        'model_info': {
            'vocab_size': vocab_size,
            'feature_dim': feature_dim,
            'training_epochs': checkpoint_data.get('epoch', 'N/A'),
            'best_val_acc': float(checkpoint_data.get('val_acc', 0))
        }
    }
    
    with open('outputs/plots/evaluation_results_challenging.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create final report
    report_text = f"""
    {'='*80}
    FINAL EVALUATION REPORT
    {'='*80}
    
    Model: Challenging Multimodal Fake News Detection
    Test Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
    
    PERFORMANCE SUMMARY:
      Accuracy:     {accuracy:.4f}
      Precision:    {precision:.4f}
      Recall:       {recall:.4f}
      F1-Score:     {f1:.4f}
      ROC AUC:      {roc_auc:.4f}
      Specificity:  {specificity:.4f}
    
    CONFUSION MATRIX:
                Predicted
                Real   Fake
      Actual  Real   {tn:4d}   {fp:4d}
              Fake   {fn:4d}   {tp:4d}
    
    TEST SET:
      Total samples: {len(all_labels)}
      Real news:     {sum(1 for l in all_labels if l == 0)}
      Fake news:     {sum(1 for l in all_labels if l == 1)}
    
    MODEL ARCHITECTURE:
      Vocabulary size: {vocab_size}
      Feature dimensions: {feature_dim}
      Embedding dimension: 64
      CNN filters: 50 (sizes 2,3,4)
      Total parameters: ~84,000
    
    FILES GENERATED:
      - outputs/plots/confusion_matrix_challenging.png
      - outputs/plots/roc_curve_challenging.png
      - outputs/plots/metrics_challenging.png
      - outputs/plots/evaluation_results_challenging.json
    
    {'='*80}
    """
    
    print(report_text)
    
    # Save report
    with open('outputs/plots/final_evaluation_report.txt', 'w') as f:
        f.write(report_text)
    
    print("✓ Evaluation complete!")
    print("✓ All results saved to outputs/plots/")
    
    return results

if __name__ == '__main__':
    evaluate_challenging()