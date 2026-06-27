# Movie Genre Classification Pipeline 🎬

[![Python Version](https://img.shields.io/badge/python-3.13%2B-blue)](https://www.python.org/)
[![ML Library](https://img.shields.io/badge/scikit--learn-latest-green)](https://scikit-learn.org/)
[![UI Framework](https://img.shields.io/badge/streamlit-latest-red)](https://streamlit.io/)

An end-to-end Machine Learning pipeline that classifies movie plot summaries into their respective genres using Natural Language Processing (NLP). This project is designed as an interactive showcase of NLP preprocessing, feature engineering, model comparison, and deployment.

---

### 👨‍💻 Intern Information
- **Intern ID:** `CITS3508`
- **Role:** Machine Learning Intern
- **Project Domain:** Natural Language Processing (NLP) / Text Classification

---

## 🌟 Features
- **Data Generator:** Programmatically creates a balanced dataset of 1,200 movies across 6 distinct genres.
- **NLP Preprocessing:** Clean, custom regex text normalization, tokenization, and stopword filtering.
- **Feature Engineering:** Text vectorization using TF-IDF (Term Frequency-Inverse Document Frequency) capturing unigrams and bigrams.
- **Model Comparison:** Evaluates and compares three classification algorithms:
  - **Multinomial Naive Bayes**
  - **Logistic Regression**
  - **Linear Support Vector Classifier (LinearSVC)**
- **Interactive Dashboard:** A Streamlit dashboard containing:
  - Custom plot prediction with real-time probability distribution charts.
  - Interactive dataset browser and keyword analyzer.
  - Embedded Exploratory Data Analysis (EDA) visuals.
  - Interactive model comparison and evaluation confusion matrix.

---

## 📁 Project Directory Structure
```
movie-genre-classification/
├── data/
│   ├── generate_data.py          # Script to generate movie plot dataset
│   └── movies.csv                 # Generated movie plots dataset (CSV)
├── models/
│   ├── best_model.joblib          # Winning classification model (LinearSVC)
│   └── tfidf_vectorizer.joblib    # Trained TF-IDF Vectorizer
├── notebooks/
│   └── EDA_and_Model_Training.ipynb # Step-by-step Jupyter Notebook of the project
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # NLP text cleaning and normalization functions
│   ├── train.py                  # Model training and comparison script
│   └── app.py                     # Streamlit interactive web dashboard
├── requirements.txt               # Project python package requirements
└── README.md                      # Project documentation (this file)
```

---

## 🚀 Getting Started

### 1. Installation
Ensure you have Python 3.13+ installed. Clone this repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Generate the Dataset
Create the movie plots dataset (1,200 movies, 200 per genre):
```bash
python data/generate_data.py
```

### 3. Train the Model
Run the training pipeline to preprocess data, train models, compare evaluation metrics, and save the best model:
```bash
python src/train.py
```

### 4. Run the Streamlit Dashboard
Launch the web interface locally to test predictions:
```bash
streamlit run src/app.py
```

---

## 🔬 Methodology

### 1. Data Collection & Representation
The generated dataset contains balanced movie plot summaries across six genres: **Action, Comedy, Drama, Horror, Romance, and Sci-Fi**. A balanced dataset ensures the model does not develop structural biases towards high-frequency classes.

### 2. Text Preprocessing
Text cleaning is handled by the custom `preprocessing.py` script:
- **Normalization:** Converts text to lowercase and removes punctuation or special characters.
- **Tokenization:** Splits text blocks into lists of individual word tokens.
- **Stopword Removal:** Eliminates high-frequency grammatical words (e.g., *'the'*, *'is'*, *'and'*) that don't carry specific semantic value.
- **Stemming (Optional):** Reduces words to their base roots (e.g., *'running'* -> *'run'*).

### 3. Feature Extraction (TF-IDF)
To feed text into our ML models, the cleaned plot summaries are converted to numerical features using **TF-IDF vectorization**. It extracts up to 3,000 features, capturing both single words (unigrams) and word pairs (bigrams).

### 4. Model Training & Selection
We evaluated three different classifiers using an 80/20 train-test split:
1. **Multinomial Naive Bayes:** Probabilistic classifier that computes genre probabilities based on word frequencies.
2. **Logistic Regression:** Linear classifier that uses log-odds to distinguish genres.
3. **Linear SVC (SVM):** Finds the optimal hyperplane that maximizes the margins between genres in high-dimensional feature space.

---

## 📊 Evaluation Results

The models were evaluated on the test set (20% of the dataset). The classification performance summary is shown below:

| Model | Test Accuracy | Avg Precision | Avg Recall | Avg F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Multinomial Naive Bayes** | 79.17% | 0.82 | 0.79 | 0.78 |
| **Logistic Regression** | 94.58% | 0.95 | 0.95 | 0.95 |
| **Linear SVM (LinearSVC)** | **96.25%** | **0.96** | **0.96** | **0.96** |

**Conclusion:** The **Linear SVM** model achieved the highest accuracy of **96.25%** and was selected as the production model for deployment.

---

## 🤖 Future Enhancements
- **Deep Learning:** Introduce recurrent networks (LSTMs/GRUs) or Transformer models (e.g., fine-tuning `distilbert-base-uncased` via HuggingFace).
- **Multi-label Classification:** Expand the models to support movies belonging to multiple genres simultaneously (e.g., *Action-SciFi*).
- **Metadata Features:** Incorporate additional features like cast, director, and runtime to improve classification accuracy.
