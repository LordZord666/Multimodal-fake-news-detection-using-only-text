import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

import pandas as pd
print("Pandas version:", pd.__version__)

import sklearn
print("Scikit-learn version:", sklearn.__version__)

print("\nAll imports successful!")