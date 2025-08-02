import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
import pickle

def get_sentence_transformer():
    """Lazy load the SentenceTransformer model"""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2')

# Load dataset
df = pd.read_excel("recommendations.xlsx")
df = df.fillna('').astype(str)

# Combine input and target text
input_texts = df[['description', 'problem', 'market', 'competition', 'details']].agg(' '.join, axis=1)
target_texts = df[['recommended_description', 'recommended_problem', 'recommended_market', 
                   'recommended_competition', 'recommended_details']].fillna('').astype(str).agg(' '.join, axis=1)

# Encode using SentenceTransformer (lazy loaded)
encoder = get_sentence_transformer()
X = encoder.encode(input_texts.tolist(), show_progress_bar=True)
y = encoder.encode(target_texts.tolist(), show_progress_bar=True)

# Train model
model = Ridge()
model.fit(X, y)

# Save model
with open("recommender_model.pkl", "wb") as f:
    pickle.dump((model, encoder, df), f)

print("✅ Model trained and saved.")