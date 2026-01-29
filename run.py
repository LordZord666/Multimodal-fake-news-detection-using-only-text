# run.py
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

print("Testing basic functionality...")

# Test data loading
try:
    train_data = pd.read_csv('data/train.csv')
    test_data = pd.read_csv('data/test.csv')
    val_data = pd.read_csv('data/validate.csv')
    
    print(f"Train data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    print(f"Validation data shape: {val_data.shape}")
    print(f"Columns: {train_data.columns.tolist()}")
    
    # Show class distribution
    print(f"\nClass distribution in train data:")
    print(train_data['2_way_label'].value_counts())
    
    print("\n✓ Data loading successful!")
    
except Exception as e:
    print(f"✗ Error loading data: {e}")