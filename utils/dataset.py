import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from collections import Counter
import re

class FakeNewsTextDataset(Dataset):
    def __init__(self, csv_file, token_to_idx=None, max_length=128, tfidf_vectorizer=None, fit_tfidf=True):
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        
        # Text cleaning
        self.data['clean_title'] = self.data['clean_title'].apply(self._clean_text)
        
        # Tokenization
        self.texts = self.data['clean_title'].tolist()
        self.labels = self.data['2_way_label'].tolist()
        
        # Build vocabulary
        if token_to_idx is None:
            self.token_to_idx = self._build_vocab()
        else:
            self.token_to_idx = token_to_idx
            
        # TF-IDF features
        if tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
            if fit_tfidf:
                self.tfidf_features = self.tfidf_vectorizer.fit_transform(self.texts).toarray()
            else:
                raise ValueError("TF-IDF vectorizer must be provided if not fitting")
        else:
            self.tfidf_vectorizer = tfidf_vectorizer
            self.tfidf_features = self.tfidf_vectorizer.transform(self.texts).toarray()
    
    def _clean_text(self, text):
        """Clean and preprocess text"""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\d+', '', text)
        return text.strip()
    
    def _build_vocab(self):
        """Build vocabulary from all texts"""
        counter = Counter()
        for text in self.texts:
            tokens = text.split()
            counter.update(tokens)
        
        vocab = ['<PAD>', '<UNK>'] + [word for word, count in counter.items() if count >= 2]
        return {word: idx for idx, word in enumerate(vocab)}
    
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
        tfidf_feature = self.tfidf_features[idx]
        label = self.labels[idx]
        
        return {
            'text_ids': torch.tensor(text_ids, dtype=torch.long),
            'tfidf_features': torch.tensor(tfidf_feature, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long)
        }
    
    def get_vocab_size(self):
        return len(self.token_to_idx)