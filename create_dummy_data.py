import numpy as np
import json
from pathlib import Path

Path("data").mkdir(exist_ok=True)

# Create train data (10MB)
train_tokens = np.random.randint(0, 32000, size=5000000, dtype=np.uint16)
train_tokens.tofile('data/train.bin')

# Create val data (1MB)
val_tokens = np.random.randint(0, 32000, size=500000, dtype=np.uint16)
val_tokens.tofile('data/val.bin')

print("✓ Created dummy train.bin (5M tokens) and val.bin (500k tokens)")
