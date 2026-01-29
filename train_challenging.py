# train_challenging.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import os
import re
from collections import Counter
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight
import warnings
import pickle  # Added for saving TF-IDF vectorizer

warnings.filterwarnings('ignore')

# ========== Dataset Class with MORE augmentation ==========
class FakeNewsDataset(Dataset):
    def __init__(self, csv_file, token_to_idx=None, max_length=128, 
                 tfidf_vectorizer=None, fit_tfidf=True, augment=False):
        # Load data
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        self.augment = augment
        
        # Use challenging data if available
        self.original_texts = self.data['clean_title'].fillna('').astype(str).tolist()
        
        # Apply text augmentation if requested
        if augment:
            self.texts = [self._augment_text(text) for text in self.original_texts]
        else:
            self.texts = [self._process_text(text) for text in self.original_texts]
        
        self.labels = self.data['2_way_label'].tolist()
        
        # Build or use vocabulary
        if token_to_idx is None:
            self.token_to_idx = self._build_vocab()
        else:
            self.token_to_idx = token_to_idx
        
        # TF-IDF features with character n-grams
        if tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                min_df=1,  # Changed to 1 to get more features
                max_df=0.95,
                ngram_range=(1, 2),
                analyzer='char_wb',  # Character n-grams
                sublinear_tf=True
            )
            if fit_tfidf:
                self.tfidf_features = self.tfidf_vectorizer.fit_transform(self.texts).toarray()
            else:
                raise ValueError("TF-IDF vectorizer must be provided if not fitting")
        else:
            self.tfidf_vectorizer = tfidf_vectorizer
            self.tfidf_features = self.tfidf_vectorizer.transform(self.texts).toarray()
        
        # More sophisticated features
        self.style_features = self._extract_detailed_features()
        
        # Combine features
        self.all_features = np.hstack([self.tfidf_features, self.style_features])
        
        print(f"  Samples: {len(self.data)}")
        print(f"  Class 0 (Real): {sum(1 for l in self.labels if l == 0)}")
        print(f"  Class 1 (Fake): {sum(1 for l in self.labels if l == 1)}")
        print(f"  Total features: {self.all_features.shape[1]}")
        print(f"  TF-IDF (char n-grams): {self.tfidf_features.shape[1]}")
        print(f"  Style features: {self.style_features.shape[1]}")
    
    def _process_text(self, text):
        """Basic text processing"""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _augment_text(self, text):
        """Text augmentation to make classification harder"""
        text = str(text).lower()
        
        # Remove all-caps indicators
        text = text.replace('_allcaps', '')
        text = text.replace('_title', '')
        
        # Replace sensational words with neutral ones
        replacements = {
            'breaking': 'report',
            'exclusive': 'detailed',
            'shocking': 'significant',
            'secret': 'confidential',
            'alert': 'notice',
            'crisis': 'situation',
            'emergency': 'issue',
            'warning': 'advisory',
            'danger': 'concern',
            'threat': 'challenge',
            'exposed': 'revealed',
            'uncovered': 'discovered',
            'revealed': 'shown',
            'hoax': 'misinformation',
            'conspiracy': 'situation',
            'scandal': 'matter',
            'cover-up': 'review',
            'truth': 'findings',
            'reality': 'results',
            'facts': 'data',
            'report': 'analysis',  # Swap some real words too
            'study': 'research',
            'research': 'investigation',
            'analysis': 'examination',
            'experts': 'specialists',
            'discuss': 'examine'
        }
        
        for old, new in replacements.items():
            if old in text:
                text = text.replace(old, new)
        
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _build_vocab(self):
        """Build vocabulary - include all words"""
        counter = Counter()
        for text in self.texts:
            tokens = text.split()
            counter.update(tokens)
        
        # Include all words
        all_words = list(counter.keys())
        vocab = ['<PAD>', '<UNK>'] + all_words
        
        print(f"  Vocabulary size: {len(vocab)} (from {len(all_words)} unique words)")
        
        # Show most frequent words
        print(f"  Top 10 words: {[word for word, _ in counter.most_common(10)]}")
        
        return {word: idx for idx, word in enumerate(vocab)}
    
    def _extract_detailed_features(self):
        """Extract detailed stylistic and linguistic features"""
        features = []
        
        for text in self.original_texts:
            text = str(text)
            
            # 1. Basic statistics
            char_count = len(text)
            word_count = len(text.split())
            avg_word_len = char_count / max(1, word_count)
            
            # 2. Capitalization features
            uppercase_chars = sum(1 for c in text if c.isupper())
            uppercase_words = sum(1 for w in text.split() if w.isupper() and len(w) > 1)
            uppercase_ratio = uppercase_chars / max(1, char_count)
            
            # 3. Punctuation and special characters
            excl_count = text.count('!')
            quest_count = text.count('?')
            colon_count = text.count(':')
            dash_count = text.count('-')
            has_ellipsis = 1 if '...' in text else 0
            has_quotes = 1 if '"' in text or "'" in text else 0
            has_parentheses = 1 if '(' in text or ')' in text else 0
            
            # 4. Emotional/sensational indicators
            sensational_triggers = [
                'BREAKING', 'EXCLUSIVE', 'SHOCKING', 'SECRET', 'ALERT',
                'CRISIS', 'EMERGENCY', 'WARNING', 'DANGER', 'THREAT',
                'EXPOSED', 'UNCOVERED', 'REVEALED', 'HOAX', 'CONSPIRACY',
                'SCANDAL', 'COVER-UP', 'TRUTH', 'REALITY', 'FACTS'
            ]
            
            sensational_count = sum(1 for trigger in sensational_triggers if trigger in text)
            
            # 5. Formal/neutral indicators
            formal_triggers = [
                'REPORT', 'STUDY', 'RESEARCH', 'ANALYSIS', 'DATA',
                'EXPERTS', 'DISCUSS', 'FINDINGS', 'RESULTS', 'INDICATES',
                'SHOWS', 'IMPROVEMENTS', 'DEVELOPMENTS', 'ADVANCES',
                'TRENDS', 'PATTERNS', 'CONSEQUENCES', 'IMPLICATIONS'
            ]
            
            formal_count = sum(1 for trigger in formal_triggers if trigger in text)
            
            # 6. Title structure features
            words = text.split()
            starts_with_verb = 1 if words and words[0].endswith('ING') else 0
            ends_with_punctuation = 1 if text and text[-1] in '!?' else 0
            
            # 7. Length ratios
            sensational_density = sensational_count / max(1, word_count)
            formal_density = formal_count / max(1, word_count)
            punctuation_density = (excl_count + quest_count) / max(1, word_count)
            
            features.append([
                char_count / 200,  # Normalized
                word_count / 15,   # Normalized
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
        """Convert text to token indices"""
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
    
    def get_vocab_size(self):
        return len(self.token_to_idx)

# ========== Model with LOTS of regularization ==========
class TextCNN(nn.Module):
    """CNN with heavy regularization"""
    def __init__(self, vocab_size, embedding_dim=64, num_filters=50, filter_sizes=[2,3,4]):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Convolutional layers with batch norm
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
    """Multi-modal model with extensive regularization"""
    def __init__(self, vocab_size, feature_dim, embedding_dim=64, num_filters=50, num_classes=2):
        super().__init__()
        
        # Modality 1: CNN (smaller to prevent overfitting)
        self.cnn = TextCNN(vocab_size, embedding_dim, num_filters)
        
        # Modality 2: Handcrafted features with regularization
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
        
        # Fusion with residual connection possibility
        cnn_output_dim = num_filters * len([2,3,4])
        fusion_input_dim = cnn_output_dim + 64
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with small values"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, text_ids, features):
        cnn_features = self.cnn(text_ids)
        feature_emb = self.feature_fc(features)
        combined = torch.cat([cnn_features, feature_emb], dim=1)
        return self.fusion(combined)

# ========== Training with STRONG regularization ==========
def train_challenging():
    print("="*70)
    print("CHALLENGING MULTIMODAL FAKE NEWS DETECTION")
    print("="*70)
    print("Using augmented dataset with pattern removal")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create directories
    os.makedirs('outputs/models', exist_ok=True)
    os.makedirs('outputs/plots', exist_ok=True)
    
    # Use challenging dataset
    print("\n[1/4] Loading CHALLENGING dataset...")
    if os.path.exists('data_challenging/train_challenging.csv'):
        train_path = 'data_challenging/train_challenging.csv'
        val_path = 'data_challenging/val_challenging.csv'
        print("Using challenging dataset (patterns removed)")
    elif os.path.exists('data_clean/train_clean.csv'):
        train_path = 'data_clean/train_clean.csv'
        val_path = 'data_clean/val_clean.csv'
        print("Using cleaned dataset")
    else:
        train_path = 'data/train.csv'
        val_path = 'data/validate.csv'
        print("Using original dataset")
    
    # Use augmentation for training
    train_dataset = FakeNewsDataset(train_path, augment=True)
    
    vocab_size = train_dataset.get_vocab_size()
    feature_dim = train_dataset.all_features.shape[1]
    
    print(f"\nDataset Statistics:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Feature dimensions: {feature_dim}")
    print(f"  Training samples: {len(train_dataset)}")
    
    # Validation without augmentation
    val_dataset = FakeNewsDataset(val_path,
                                  token_to_idx=train_dataset.token_to_idx,
                                  tfidf_vectorizer=train_dataset.tfidf_vectorizer,
                                  fit_tfidf=False,
                                  augment=False)
    
    print(f"  Validation samples: {len(val_dataset)}")
    
    # Calculate class weights
    train_labels = train_dataset.labels
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.array([0, 1]),
        y=np.array(train_labels)
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"\nClass weights: Real={class_weights[0]:.3f}, Fake={class_weights[1]:.3f}")
    
    # Small batch size for regularization
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8)
    
    # Create smaller model
    print("\n[2/4] Creating heavily regularized model...")
    model = MultimodalModel(vocab_size, feature_dim).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # STRONG regularization
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.05)  # High weight decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
    
    # Training history
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    # Early stopping
    best_val_acc = 0
    patience = 15
    patience_counter = 0
    
    # Training loop
    num_epochs = 100
    
    print(f"\n[3/4] Training for {num_epochs} epochs with strong regularization")
    print("="*70)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1:3d}/{num_epochs} [Train]')
        for batch in pbar:
            text_ids = batch['text_ids'].to(device)
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(text_ids, features)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            current_acc = train_correct / train_total if train_total > 0 else 0
            pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{current_acc:.3f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                text_ids = batch['text_ids'].to(device)
                features = batch['features'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(text_ids, features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        avg_val_acc = val_correct / val_total if val_total > 0 else 0
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_acc'].append(avg_val_acc)
        
        # Print epoch summary
        lr = optimizer.param_groups[0]['lr']
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}: Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.4f} | LR: {lr:.6f}")
        
        # Early stopping check
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            patience_counter = 0
            
            # ========== UPDATED SAVING METHOD ==========
            # Save model weights separately
            torch.save(model.state_dict(), 'outputs/models/model_weights_challenging.pth')
            
            # Save other components with pickle
            checkpoint_data = {
                'vocab': train_dataset.token_to_idx,
                'vocab_size': vocab_size,
                'feature_dim': feature_dim,
                'history': history,
                'epoch': epoch,
                'val_acc': avg_val_acc,
                'config': {
                    'vocab_size': vocab_size,
                    'feature_dim': feature_dim,
                    'embedding_dim': 64,
                    'num_filters': 50
                }
            }
            
            # Save TF-IDF vectorizer separately
            with open('outputs/models/tfidf_vectorizer_challenging.pkl', 'wb') as f:
                pickle.dump(train_dataset.tfidf_vectorizer, f)
            
            # Save checkpoint data
            with open('outputs/models/checkpoint_data_challenging.pkl', 'wb') as f:
                pickle.dump(checkpoint_data, f)
            
            print(f"  ✓ Saved best model (Val Acc: {avg_val_acc:.4f})")
            # ===========================================
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Save final model using the same new method
    torch.save(model.state_dict(), 'outputs/models/final_model_weights_challenging.pth')
    
    final_checkpoint_data = {
        'vocab': train_dataset.token_to_idx,
        'vocab_size': vocab_size,
        'feature_dim': feature_dim,
        'history': history,
        'config': {
            'vocab_size': vocab_size,
            'feature_dim': feature_dim,
            'embedding_dim': 64,
            'num_filters': 50
        }
    }
    
    with open('outputs/models/final_tfidf_vectorizer_challenging.pkl', 'wb') as f:
        pickle.dump(train_dataset.tfidf_vectorizer, f)
    
    with open('outputs/models/final_checkpoint_data_challenging.pkl', 'wb') as f:
        pickle.dump(final_checkpoint_data, f)
    
    print("\n[4/4] Generating plots and analysis...")
    
    # Plot training history
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs_range, history['train_loss'], label='Train Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training History - Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs_range, history['train_acc'], label='Train Acc', linewidth=2)
    ax2.plot(epochs_range, history['val_acc'], label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training History - Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Learning rate schedule
    ax3.plot(epochs_range, [optimizer.param_groups[0]['lr']] * len(epochs_range), 
             color='purple', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.set_title('Learning Rate Schedule')
    ax3.grid(True, alpha=0.3)
    
    # Class distribution
    train_counts = [train_labels.count(0), train_labels.count(1)]
    val_counts = [val_dataset.labels.count(0), val_dataset.labels.count(1)]
    
    x = np.arange(2)
    width = 0.35
    ax4.bar(x - width/2, train_counts, width, label='Train', color='skyblue')
    ax4.bar(x + width/2, val_counts, width, label='Val', color='lightcoral')
    ax4.set_xlabel('Class')
    ax4.set_ylabel('Count')
    ax4.set_title('Class Distribution')
    ax4.set_xticks(x)
    ax4.set_xticklabels(['Real', 'Fake'])
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('outputs/plots/training_history_challenging.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create detailed summary
    summary = f"""
    {'='*70}
    CHALLENGING MODEL TRAINING - COMPLETE SUMMARY
    {'='*70}
    
    DATASET:
      Training samples:     {len(train_dataset):4d}
      Validation samples:   {len(val_dataset):4d}
      Vocabulary size:      {vocab_size:4d}
      Feature dimensions:   {feature_dim:4d}
      Dataset type:         {'Challenging (patterns removed)' if 'challenging' in train_path else 'Original'}
    
    CLASS DISTRIBUTION:
      Training - Real: {train_counts[0]:4d}  Fake: {train_counts[1]:4d}
      Validation - Real: {val_counts[0]:4d}  Fake: {val_counts[1]:4d}
    
    MODEL ARCHITECTURE:
      Embedding dimension:  64
      CNN filters:          50 each for sizes [2,3,4]
      Total parameters:     {total_params:,}
      Trainable parameters: {trainable_params:,}
    
    TRAINING CONFIGURATION:
      Batch size:           8
      Learning rate:        0.0003
      Weight decay:         0.05 (L2 regularization)
      Dropout rates:        CNN: 0.3-0.5, FC: 0.3-0.4
      Gradient clipping:    0.5
      Optimizer:           AdamW
      Scheduler:           Cosine Annealing
    
    TRAINING RESULTS:
      Total epochs trained: {len(history['train_loss']):3d}
      Final train accuracy: {history['train_acc'][-1]:.4f}
      Final val accuracy:   {history['val_acc'][-1]:.4f}
      Best val accuracy:    {best_val_acc:.4f}
      Early stopping:      {'Yes' if patience_counter >= patience else 'No'}
    
    REGULARIZATION TECHNIQUES APPLIED:
      • Heavy weight decay (0.05)
      • Multiple dropout layers
      • Batch normalization
      • Gradient clipping
      • Small model architecture
      • Text augmentation
      • Character n-grams features
      • Class weighting for imbalance
      • Cosine annealing LR scheduler
    
    FILES SAVED (NEW FORMAT):
      Model weights:        outputs/models/model_weights_challenging.pth
      Final weights:        outputs/models/final_model_weights_challenging.pth
      TF-IDF vectorizer:    outputs/models/tfidf_vectorizer_challenging.pkl
      Final vectorizer:     outputs/models/final_tfidf_vectorizer_challenging.pkl
      Checkpoint data:      outputs/models/checkpoint_data_challenging.pkl
      Final checkpoint:     outputs/models/final_checkpoint_data_challenging.pkl
      Training plot:        outputs/plots/training_history_challenging.png
    
    {'='*70}
    """
    
    print(summary)
    
    # Save summary
    with open('outputs/plots/training_summary_challenging.txt', 'w') as f:
        f.write(summary)
    
    # Create a simple performance analysis
    if len(history['val_acc']) > 1:
        improvement = history['val_acc'][-1] - history['val_acc'][0]
        print(f"\nPerformance Analysis:")
        print(f"  Initial Val Accuracy: {history['val_acc'][0]:.4f}")
        print(f"  Final Val Accuracy:   {history['val_acc'][-1]:.4f}")
        print(f"  Improvement:          {improvement:+.4f}")
        print(f"  Overfitting gap:      {history['train_acc'][-1] - history['val_acc'][-1]:.4f}")
    
    return model

if __name__ == '__main__':
    train_challenging()