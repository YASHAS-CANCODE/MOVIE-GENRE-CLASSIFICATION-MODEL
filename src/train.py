import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Import custom text cleaner
from preprocessing import clean_text

def load_and_preprocess_data(csv_path):
    print(f"Loading dataset from {csv_path}...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please run generate_data.py first.")
        
    df = pd.read_csv(csv_path)
    
    print("Preprocessing plot summaries (cleaning text)...")
    # Apply cleaning to the plot column
    df['clean_plot'] = df['plot'].apply(lambda x: clean_text(x, use_stemming=False))
    
    print("Preprocessing completed.")
    return df

def train_and_evaluate(df):
    X = df['clean_plot']
    y = df['genre']
    
    # Train-test split (80% train, 20% test)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train_raw)}, Testing samples: {len(X_test_raw)}")
    
    # Vectorization: TF-IDF
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    # Define models to compare
    models = {
        'Multinomial Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'Linear Support Vector Classifier': LinearSVC(C=1.0, random_state=42, dual=False)
    }
    
    results = {}
    best_accuracy = 0
    best_model_name = None
    best_model_obj = None
    
    print("\n" + "="*50)
    print("MODEL TRAINING AND COMPARISON")
    print("="*50)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        # Predict on test data
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        
        print(f"Accuracy for {name}: {acc:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model_obj = model
            
    print("\n" + "="*50)
    print("MODEL COMPARISON SUMMARY")
    print("="*50)
    for name, acc in results.items():
        print(f"{name:<35} : {acc:.4%}")
    print(f"\nWinner: {best_model_name} with {best_accuracy:.4%} accuracy!")
    print("="*50)
    
    # Save the best model and vectorizer
    os.makedirs('models', exist_ok=True)
    
    model_save_path = 'models/best_model.joblib'
    vectorizer_save_path = 'models/tfidf_vectorizer.joblib'
    
    # Retrain the best model on full data before saving (optional, but standard practice)
    # For simplicity of evaluation metrics mapping, we will save the model fit on the split training set,
    # or retrain it on the entire dataset. Let's fit on the entire dataset so the saved model uses all data.
    print("\nRetraining the winning model on the entire dataset...")
    X_full = vectorizer.fit_transform(X)
    best_model_obj.fit(X_full, y)
    
    print(f"Saving model to {model_save_path}...")
    joblib.dump(best_model_obj, model_save_path)
    
    print(f"Saving TF-IDF Vectorizer to {vectorizer_save_path}...")
    joblib.dump(vectorizer, vectorizer_save_path)
    
    print("\nModel training, selection, and export completed successfully!")

if __name__ == '__main__':
    csv_path = 'data/movies.csv'
    df = load_and_preprocess_data(csv_path)
    train_and_evaluate(df)
