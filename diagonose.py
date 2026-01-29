# diagnose.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from collections import Counter

# Load all data
train_data = pd.read_csv('data/train.csv')
test_data = pd.read_csv('data/test.csv')
val_data = pd.read_csv('data/validate.csv')

print("="*60)
print("DATASET DIAGNOSTIC")
print("="*60)

# Check for duplicates
print("\n[1] Checking for duplicates:")
all_titles = list(train_data['clean_title']) + list(val_data['clean_title']) + list(test_data['clean_title'])
print(f"Total unique titles: {len(set(all_titles))}")
print(f"Total titles: {len(all_titles)}")
print(f"Duplicate rate: {1 - len(set(all_titles))/len(all_titles):.2%}")

# Check class distribution
print("\n[2] Class distribution:")
print("Train - Class 0:", sum(train_data['2_way_label'] == 0), "Class 1:", sum(train_data['2_way_label'] == 1))
print("Val   - Class 0:", sum(val_data['2_way_label'] == 0), "Class 1:", sum(val_data['2_way_label'] == 1))
print("Test  - Class 0:", sum(test_data['2_way_label'] == 0), "Class 1:", sum(test_data['2_way_label'] == 1))

# Check for patterns in fake vs real titles
print("\n[3] Analyzing text patterns:")

def analyze_patterns(data, label):
    titles = data['clean_title'].tolist()
    
    # Common words
    all_words = []
    for title in titles:
        words = str(title).lower().split()
        all_words.extend(words)
    
    word_counts = Counter(all_words)
    print(f"\n{label} - Top 20 words:")
    for word, count in word_counts.most_common(20):
        print(f"  {word}: {count}")
    
    # Check for specific patterns
    print(f"\n{label} - Common patterns:")
    patterns = {
        'breaking': sum(1 for t in titles if 'breaking' in str(t).lower()),
        'exclusive': sum(1 for t in titles if 'exclusive' in str(t).lower()),
        'shocking': sum(1 for t in titles if 'shocking' in str(t).lower()),
        'secret': sum(1 for t in titles if 'secret' in str(t).lower()),
        'alert': sum(1 for t in titles if 'alert' in str(t).lower()),
        'report': sum(1 for t in titles if 'report' in str(t).lower()),
        'study': sum(1 for t in titles if 'study' in str(t).lower()),
        'experts': sum(1 for t in titles if 'experts' in str(t).lower()),
        'research': sum(1 for t in titles if 'research' in str(t).lower()),
        'analysis': sum(1 for t in titles if 'analysis' in str(t).lower()),
    }
    
    for pattern, count in patterns.items():
        if count > 0:
            print(f"  '{pattern}': {count} ({count/len(titles):.1%})")

# Analyze fake vs real
fake_train = train_data[train_data['2_way_label'] == 1]
real_train = train_data[train_data['2_way_label'] == 0]

analyze_patterns(fake_train, "FAKE NEWS (Train)")
analyze_patterns(real_train, "REAL NEWS (Train)")

# Check if certain words perfectly separate classes
print("\n[4] Checking for perfect separators:")
all_train_titles = train_data['clean_title'].tolist()
all_train_labels = train_data['2_way_label'].tolist()

# Get words that appear only in one class
fake_words = set()
real_words = set()

for title, label in zip(all_train_titles, all_train_labels):
    words = set(str(title).lower().split())
    if label == 1:  # Fake
        fake_words.update(words)
    else:  # Real
        real_words.update(words)

# Words that appear only in one class
only_fake = fake_words - real_words
only_real = real_words - fake_words

print(f"Words only in fake news: {len(only_fake)}")
print(f"Words only in real news: {len(only_real)}")

if len(only_fake) > 0:
    print("\nSome words only in fake news:")
    for word in list(only_fake)[:20]:
        print(f"  '{word}'")

if len(only_real) > 0:
    print("\nSome words only in real news:")
    for word in list(only_real)[:20]:
        print(f"  '{word}'")

print("\n" + "="*60)
print("RECOMMENDATIONS:")
print("="*60)

# Check text length
train_data['title_length'] = train_data['clean_title'].apply(lambda x: len(str(x).split()))
print(f"\nAverage title length: {train_data['title_length'].mean():.1f} words")
print(f"Max title length: {train_data['title_length'].max()} words")
print(f"Min title length: {train_data['title_length'].min()} words")

print("\nBased on this analysis, I need to:")
print("1. Check if certain words perfectly separate classes (e.g., 'BREAKING', 'EXCLUSIVE' might be only in fake news)")
print("2. Increase vocabulary size by being less aggressive with text cleaning")
print("3. Add more features beyond just word presence")
print("4. Consider adding character-level features or n-grams")