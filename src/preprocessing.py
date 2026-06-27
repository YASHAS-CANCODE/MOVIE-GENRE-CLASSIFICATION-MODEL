import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Safe download of NLTK resources with fallback
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    STOPWORDS = set(stopwords.words('english'))
except Exception:
    # Robust fallback in case of network/SSL issues
    STOPWORDS = set([
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
        "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", 
        "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", 
        "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", 
        "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", 
        "with", "about", "against", "between", "into", "through", "during", "before", "after", 
        "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", 
        "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", 
        "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", 
        "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", 
        "should", "now"
    ])

STEMMER = PorterStemmer()

def clean_text(text, use_stemming=False):
    """
    Cleans, tokenizes, removes stopwords, and optionally stems the input text.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove special characters/punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 3. Tokenize by space splitting
    words = text.split()
    
    # 4. Remove stopwords
    filtered_words = [w for w in words if w not in STOPWORDS]
    
    # 5. Optional Stemming (reduces words to their root forms, e.g., 'running' -> 'run')
    if use_stemming:
        filtered_words = [STEMMER.stem(w) for w in filtered_words]
        
    return " ".join(filtered_words)
