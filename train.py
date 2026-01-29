# train.py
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

# ========== Dataset Class ==========
class FakeNewsDataset(Dataset):
    def __init__(self, csv_file, token_to_idx=None, max_length=128, tfidf_vectorizer=None, fit_tfidf=True):
        # Load data
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        
        # Clean text (keep more information)
        self.data['clean_title'] = self.data['clean_title'].fillna('').astype(str)
        self.data['processed_text'] = self.data['clean_title'].apply(self._process_text)
        
        # Prepare data
        self.texts = self.data['processed_text'].tolist()
        self.labels = self.data['2_way_label'].tolist()
        
        # Build or use vocabulary
        if token_to_idx is None:
            self.token_to_idx = self._build_vocab()
        else:
            self.token_to_idx = token_to_idx
        
        # TF-IDF features
        if tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=2000,
                stop_words='english',
                min_df=2,
                max_df=0.9,
                ngram_range=(1, 3)  # Use unigrams, bigrams, trigrams
            )
            if fit_tfidf:
                self.tfidf_features = self.tfidf_vectorizer.fit_transform(self.texts).toarray()
            else:
                raise ValueError("TF-IDF vectorizer must be provided if not fitting")
        else:
            self.tfidf_vectorizer = tfidf_vectorizer
            self.tfidf_features = self.tfidf_vectorizer.transform(self.texts).toarray()
        
        # Extract additional features
        self.style_features = self._extract_style_features()
        
        # Combine features
        if self.style_features is not None:
            self.all_features = np.hstack([self.tfidf_features, self.style_features])
        else:
            self.all_features = self.tfidf_features
        
        print(f"  Samples: {len(self.data)}")
        print(f"  Class 0 (Real): {sum(1 for l in self.labels if l == 0)}")
        print(f"  Class 1 (Fake): {sum(1 for l in self.labels if l == 1)}")
        print(f"  Total features: {self.all_features.shape[1]}")
    
    def _process_text(self, text):
        """Process text while preserving some stylistic elements"""
        text = str(text).lower()
        # Keep punctuation that might be meaningful
        text = re.sub(r'[^\w\s!?\-:]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _build_vocab(self):
        """Build vocabulary from all texts"""
        counter = Counter()
        for text in self.texts:
            tokens = text.split()
            counter.update(tokens)
        
        # Keep words that appear at least 2 times
        vocab = ['<PAD>', '<UNK>'] + [word for word, count in counter.items() if count >= 2]
        
        print(f"  Vocabulary size: {len(vocab)} (from {len(counter)} unique words)")
        return {word: idx for idx, word in enumerate(vocab)}
    
    def _extract_style_features(self):
        """Extract stylistic features from text"""
        features = []
        
        for text in self.data['clean_title'].tolist():
            text = str(text)
            
            # 1. Length features
            char_count = len(text)
            word_count = len(text.split())
            
            # 2. Capitalization features
            uppercase_chars = sum(1 for c in text if c.isupper())
            uppercase_ratio = uppercase_chars / max(1, char_count)
            
            # 3. Punctuation features
            excl_count = text.count('!')
            quest_count = text.count('?')
            colon_count = text.count(':')
            
            # 4. Emotional/sensational words
            emotional_words = ['breaking', 'exclusive', 'shocking', 'secret', 'alert',
                             'crisis', 'emergency', 'warning', 'danger', 'threat',
                             'exposed', 'uncovered', 'revealed', 'hoax', 'conspiracy',
                             'scandal', 'cover-up', 'truth', 'reality', 'facts']
            
            emotional_count = sum(1 for word in emotional_words if word in text.lower())
            
            # 5. Formal/neutral words
            formal_words = ['report', 'study', 'research', 'analysis', 'data',
                          'experts', 'discuss', 'findings', 'results', 'indicates',
                          'shows', 'improvements', 'developments', 'advances',
                          'trends', 'patterns', 'consequences', 'implications']
            
            formal_count = sum(1 for word in formal_words if word in text.lower())
            
            features.append([
                char_count / 100,  # Normalize
                word_count / 20,   # Normalize
                uppercase_ratio,
                excl_count,
                quest_count,
                colon_count,
                emotional_count / 5,  # Normalize
                formal_count / 5,     # Normalize
                emotional_count / max(1, word_count),  # Density
                formal_count / max(1, word_count)      # Density
            ])
        
        return np.array(features, dtype=np.float32)
    
    def _text_to_ids(self, text):
        """Convert text to token indices"""
        tokens = text.split()[:self.max_length]
        ids = [self.token_to_idx.get(token, self.token_to_idx['<UNK>']) for token in tokens]
        
        # Padding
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

# ========== Model Classes ==========
class TextCNN(nn.Module):
    """CNN for text classification"""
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
    """Multi-modal model combining CNN and handcrafted features"""
    def __init__(self, vocab_size, feature_dim, embedding_dim=128, num_filters=100, num_classes=2):
        super().__init__()
        
        # Modality 1: Text CNN
        self.text_cnn = TextCNN(vocab_size, embedding_dim, num_filters)
        
        # Modality 2: Handcrafted features
        self.feature_fc = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Fusion
        cnn_output_dim = num_filters * len([3,4,5])
        fusion_input_dim = cnn_output_dim + 128
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, text_ids, features):
        # CNN features
        cnn_features = self.text_cnn(text_ids)
        
        # Handcrafted features
        feature_emb = self.feature_fc(features)
        
        # Combine
        combined = torch.cat([cnn_features, feature_emb], dim=1)
        return self.fusion(combined)

# ========== Training Function ==========
def train_model():
    print("="*60)
    print("MULTIMODAL FAKE NEWS DETECTION - CLEAN DATASET")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create output directories
    os.makedirs('outputs/models', exist_ok=True)
    os.makedirs('outputs/plots', exist_ok=True)
    
    # Load cleaned datasets
    print("\n[1/4] Loading cleaned datasets...")
    
    # Check if cleaned data exists, otherwise use original
    if os.path.exists('data_clean/train_clean.csv'):
        train_path = 'data_clean/train_clean.csv'
        val_path = 'data_clean/val_clean.csv'
        print("Using cleaned datasets (duplicates removed)")
    else:
        train_path = 'data/train.csv'
        val_path = 'data/validate.csv'
        print("Using original datasets")
    
    train_dataset = FakeNewsDataset(train_path)
    
    vocab_size = train_dataset.get_vocab_size()
    feature_dim = train_dataset.all_features.shape[1]
    
    print(f"\nDataset Statistics:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Feature dimensions: {feature_dim}")
    
    # Validation dataset
    val_dataset = FakeNewsDataset(val_path,
                                  token_to_idx=train_dataset.token_to_idx,
                                  tfidf_vectorizer=train_dataset.tfidf_vectorizer,
                                  fit_tfidf=False)
    
    # Calculate class weights
    train_labels = train_dataset.labels
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.array([0, 1]),
        y=np.array(train_labels)
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"\nClass weights: Real={class_weights[0]:.3f}, Fake={class_weights[1]:.3f}")
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    
    # Model
    print("\n[2/4] Creating model...")
    model = MultimodalModel(vocab_size, feature_dim).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    # Early stopping
    best_val_acc = 0
    patience = 7
    patience_counter = 0
    
    # Training loop
    num_epochs = 20
    
    print(f"\n[3/4] Training for {num_epochs} epochs")
    print("="*60)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1:2d}/{num_epochs} [Train]')
        for batch in pbar:
            text_ids = batch['text_ids'].to(device)
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(text_ids, features)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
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
        scheduler.step(avg_val_loss)
        
        # Save history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_acc'].append(avg_val_acc)
        
        # Print epoch summary
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:2d}: Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f} | "
              f"Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.4f} | LR: {lr:.6f}")
        
        # Early stopping check
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            patience_counter = 0
            
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab': train_dataset.token_to_idx,
                'tfidf_vectorizer': train_dataset.tfidf_vectorizer,
                'history': history,
                'epoch': epoch,
                'val_acc': avg_val_acc,
                'config': {
                    'vocab_size': vocab_size,
                    'feature_dim': feature_dim,
                    'embedding_dim': 128,
                    'num_filters': 100
                }
            }, 'outputs/models/best_model.pth')
            print(f"  ✓ Saved best model (Val Acc: {avg_val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab': train_dataset.token_to_idx,
        'tfidf_vectorizer': train_dataset.tfidf_vectorizer,
        'history': history
    }, 'outputs/models/final_model.pth')
    
    print("\n[4/4] Generating plots...")
    
    # Plot training history
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', marker='o')
    plt.plot(history['val_loss'], label='Val Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History - Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc', marker='o')
    plt.plot(history['val_acc'], label='Val Acc', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training History - Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/plots/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot class distribution
    plt.figure(figsize=(8, 6))
    train_counts = [train_labels.count(0), train_labels.count(1)]
    val_counts = [val_dataset.labels.count(0), val_dataset.labels.count(1)]
    
    x = np.arange(2)
    width = 0.35
    
    plt.bar(x - width/2, train_counts, width, label='Train', color='skyblue')
    plt.bar(x + width/2, val_counts, width, label='Val', color='lightcoral')
    
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title('Class Distribution')
    plt.xticks(x, ['Real (0)', 'Fake (1)'])
    plt.legend()
    
    for i, count in enumerate(train_counts):
        plt.text(i - width/2, count + 2, str(count), ha='center')
    for i, count in enumerate(val_counts):
        plt.text(i + width/2, count + 2, str(count), ha='center')
    
    plt.tight_layout()
    plt.savefig('outputs/plots/class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create summary
    summary = f"""
    ========================================================
    TRAINING COMPLETE - SUMMARY
    ========================================================
    Dataset Statistics:
      Training samples: {len(train_dataset)}
      Validation samples: {len(val_dataset)}
      Vocabulary size: {vocab_size}
      Feature dimensions: {feature_dim}
    
    Model Statistics:
      Total parameters: {total_params:,}
      Trainable parameters: {trainable_params:,}
    
    Training Results:
      Final Train Accuracy: {history['train_acc'][-1]:.4f}
      Final Val Accuracy: {history['val_acc'][-1]:.4f}
      Best Val Accuracy: {best_val_acc:.4f}
      Training epochs: {len(history['train_loss'])}
    
    Files Saved:
      Best model: outputs/models/best_model.pth
      Final model: outputs/models/final_model.pth
      Training plots: outputs/plots/
    ========================================================
    """
    
    print(summary)
    
    # Save summary to file
    with open('outputs/plots/training_summary.txt', 'w') as f:
        f.write(summary)
    
    return model

if __name__ == '__main__':
    train_model()