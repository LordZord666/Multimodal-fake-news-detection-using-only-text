import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

def compute_metrics(y_true, y_pred, y_probs=None):
    """Compute various evaluation metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    cm = confusion_matrix(y_true, y_pred)
    
    if y_probs is not None:
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        metrics['roc_auc'] = roc_auc
    else:
        fpr, tpr, roc_auc = None, None, None
    
    return metrics, cm, fpr, tpr, roc_auc

def print_metrics(metrics):
    """Print formatted metrics"""
    print("\n" + "="*50)
    print("EVALUATION METRICS")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key.capitalize()}: {value:.4f}")
    print("="*50)