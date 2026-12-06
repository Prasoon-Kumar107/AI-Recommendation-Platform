import re
import string
import pandas as pd

def preprocess_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()

    # Remove release year
    text = re.sub(r'\(\d{4}\)', '', text)

    # Remove punctuation
    text = text.translate(
        str.maketrans(' ', ' ', string.punctuation)
    )

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text