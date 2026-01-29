import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

class TextCNN(nn.Module):
    """CNN for text classification with multiple filter sizes"""
    def __init__(self, vocab_size, embedding_dim=128, num_filters=100, filter_sizes=[3,4,5], num_classes=2):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embedding_dim)) for fs in filter_sizes
        ])
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        
    def forward(self, x):
        x = self.embedding(x)  # [batch_size, seq_len, embedding_dim]
        x = x.unsqueeze(1)  # [batch_size, 1, seq_len, embedding_dim]
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x)).squeeze(3)  # [batch_size, num_filters, seq_len-filter_size+1]
            pool_out = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # [batch_size, num_filters]
            conv_outputs.append(pool_out)
        
        x = torch.cat(conv_outputs, 1)  # [batch_size, num_filters * len(filter_sizes)]
        x = self.dropout(x)
        return self.fc(x)


class TFIDFModel:
    """Traditional TF-IDF model for feature extraction"""
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.is_fitted = False
        
    def fit_transform(self, texts):
        features = self.vectorizer.fit_transform(texts).toarray()
        self.is_fitted = True
        return features
    
    def transform(self, texts):
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        return self.vectorizer.transform(texts).toarray()


class MultimodalTextModel(nn.Module):
    """Multi-modal text model combining CNN features and TF-IDF features"""
    def __init__(self, vocab_size, tfidf_dim=5000, embedding_dim=128, num_filters=100, num_classes=2):
        super().__init__()
        
        # Modality 1: Deep Learning (TextCNN)
        self.text_cnn = TextCNN(vocab_size, embedding_dim, num_filters)
        
        # Modality 2: Traditional NLP (TF-IDF)
        self.tfidf_fc = nn.Sequential(
            nn.Linear(tfidf_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128)
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(len([3,4,5]) * num_filters + 128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, text_ids, tfidf_features):
        # Modality 1: CNN features
        cnn_features = self.text_cnn(text_ids)
        
        # Modality 2: TF-IDF features
        tfidf_features = self.tfidf_fc(tfidf_features)
        
        # Feature fusion
        combined = torch.cat([cnn_features, tfidf_features], dim=1)
        return self.fusion(combined)