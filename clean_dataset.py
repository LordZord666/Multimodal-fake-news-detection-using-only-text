# clean_data.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def clean_dataset():
    print("="*60)
    print("CLEANING DATASET AND REMOVING DUPLICATES")
    print("="*60)
    
    # Load all data
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    val_df = pd.read_csv('data/validate.csv')
    
    # Add source column
    train_df['source'] = 'train'
    test_df['source'] = 'test'
    val_df['source'] = 'val'
    
    # Combine all data
    all_data = pd.concat([train_df, test_df, val_df], ignore_index=True)
    
    print(f"\nOriginal dataset sizes:")
    print(f"Train: {len(train_df)} samples")
    print(f"Test: {len(test_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Total: {len(all_data)} samples")
    
    # Find duplicates
    duplicate_mask = all_data.duplicated(subset=['clean_title'], keep=False)
    duplicates = all_data[duplicate_mask]
    
    print(f"\nFound {duplicate_mask.sum()} duplicate titles ({duplicate_mask.sum()/len(all_data):.1%})")
    
    # Keep only first occurrence of each duplicate
    clean_data = all_data.drop_duplicates(subset=['clean_title'], keep='first')
    
    print(f"\nAfter removing duplicates: {len(clean_data)} unique samples")
    print(f"Class distribution:")
    print(f"  Real (0): {sum(clean_data['2_way_label'] == 0)}")
    print(f"  Fake (1): {sum(clean_data['2_way_label'] == 1)}")
    
    # Save cleaned full dataset
    os.makedirs('data_clean', exist_ok=True)
    clean_data.to_csv('data_clean/all_data_clean.csv', index=False)
    
    # Create new splits with stratification
    X = clean_data['clean_title'].values
    y = clean_data['2_way_label'].values
    
    # First split: 80% train+val, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Second split: 75% train, 25% val (of the 80%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp  # 0.25 * 0.8 = 0.2
    )
    
    # Get indices for metadata
    train_indices = clean_data[clean_data['clean_title'].isin(X_train)].index
    val_indices = clean_data[clean_data['clean_title'].isin(X_val)].index
    test_indices = clean_data[clean_data['clean_title'].isin(X_test)].index
    
    # Create new DataFrames with original metadata
    train_clean = clean_data.loc[train_indices].copy()
    val_clean = clean_data.loc[val_indices].copy()
    test_clean = clean_data.loc[test_indices].copy()
    
    # Reset IDs
    train_clean['id'] = [f'post_train_{i:04d}' for i in range(len(train_clean))]
    val_clean['id'] = [f'post_val_{i:04d}' for i in range(len(val_clean))]
    test_clean['id'] = [f'post_test_{i:04d}' for i in range(len(test_clean))]
    
    # Save cleaned datasets
    train_clean.to_csv('data_clean/train_clean.csv', index=False)
    val_clean.to_csv('data_clean/val_clean.csv', index=False)
    test_clean.to_csv('data_clean/test_clean.csv', index=False)
    
    print(f"\nNew split sizes:")
    print(f"Train: {len(train_clean)} samples")
    print(f"Val: {len(val_clean)} samples")
    print(f"Test: {len(test_clean)} samples")
    
    print(f"\nNew class distributions:")
    print(f"Train - Real: {sum(train_clean['2_way_label'] == 0)}, Fake: {sum(train_clean['2_way_label'] == 1)}")
    print(f"Val   - Real: {sum(val_clean['2_way_label'] == 0)}, Fake: {sum(val_clean['2_way_label'] == 1)}")
    print(f"Test  - Real: {sum(test_clean['2_way_label'] == 0)}, Fake: {sum(test_clean['2_way_label'] == 1)}")
    
    # Also create a version with text augmentation (remove obvious patterns)
    print("\n" + "="*60)
    print("CREATING CHALLENGING VERSION (Pattern Removal)")
    print("="*60)
    
    def remove_obvious_patterns(text):
        text = str(text)
        # Remove obvious fake news markers (but keep some for realism)
        patterns = {
            'BREAKING: ': '',
            'EXCLUSIVE: ': '',
            'SHOCKING: ': '',
            'SECRET: ': '',
            'ALERT: ': '',
            'EXPOSED!': 'REPORT',
            'UNCOVERED': 'FOUND',
            'REVEALED': 'SHOWED',
            'TRUTH': 'FINDINGS',
            'REALITY': 'RESULTS',
            'FACTS': 'DATA',
            'HOAX': 'ISSUE',
            'CONSPIRACY': 'SITUATION',
            'SCANDAL': 'MATTER',
            'COVER-UP': 'REVIEW'
        }
        
        for pattern, replacement in patterns.items():
            text = text.replace(pattern, replacement)
        
        return text.strip()
    
    # Apply to create more challenging dataset
    train_challenging = train_clean.copy()
    val_challenging = val_clean.copy()
    test_challenging = test_clean.copy()
    
    train_challenging['clean_title'] = train_challenging['clean_title'].apply(remove_obvious_patterns)
    val_challenging['clean_title'] = val_challenging['clean_title'].apply(remove_obvious_patterns)
    test_challenging['clean_title'] = test_challenging['clean_title'].apply(remove_obvious_patterns)
    
    # Save challenging versions
    os.makedirs('data_challenging', exist_ok=True)
    train_challenging.to_csv('data_challenging/train_challenging.csv', index=False)
    val_challenging.to_csv('data_challenging/val_challenging.csv', index=False)
    test_challenging.to_csv('data_challenging/test_challenging.csv', index=False)
    
    print(f"\nChallenging datasets saved to data_challenging/")
    print("Patterns like 'BREAKING:', 'EXCLUSIVE:', etc. have been modified.")
    
    return {
        'clean': (train_clean, val_clean, test_clean),
        'challenging': (train_challenging, val_challenging, test_challenging)
    }

if __name__ == '__main__':
    clean_dataset()