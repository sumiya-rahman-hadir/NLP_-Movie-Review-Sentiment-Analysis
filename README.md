# IMDb Movie Reviews Sentiment Analysis

An end-to-end Natural Language Processing (NLP) project that classifies movie reviews from the IMDb 50K dataset as **positive** or **negative**. The notebook compares two text preprocessing pipelines (lemmatization vs. stemming), evaluates three feature representations (**Bag of Words**, **TF-IDF**, and **Word2Vec**), benchmarks **Multinomial Naive Bayes** and **Logistic Regression** against a majority-class baseline, and performs feature-level and error-type analysis on the best model.

---

## Dataset Overview

- **Source:** [IMDb Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) loaded via `kagglehub`
- **Raw Samples:** 50,000 movie reviews (25,000 positive, 25,000 negative)
- **Cleaned Samples:** 49,582 unique reviews after dropping duplicates and missing values
- **Review Length Stats:**
  - **Word Count:** Mean = 231.16 | Median = 173 | Min = 4 | Max = 2,470
  - **Character Count:** Mean = 1,309.43 | Median = 970 | Min = 32 | Max = 13,704
- **Data Split (Stratified, `random_state=42`):**
  - **Training:** 34,707 reviews (70%)
  - **Validation:** 7,437 reviews (15%)
  - **Test:** 7,438 reviews (15%)

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Verified class balance across positive and negative reviews.
- Analyzed word and character length distributions using summary statistics and side-by-side histograms.
- Generated word clouds and top-10 word frequency counts per sentiment class prior to preprocessing.

### 2. Text Preprocessing & Ablation Study
Two preprocessing pipelines were constructed and compared on the validation set using Multinomial Naive Bayes + TF-IDF:
- **Pipeline 1 (Lemmatization):** Duplicate/null removal → tokenization (`word_tokenize`) → lowercasing → punctuation removal → English stopword removal → WordNet synonym substitution → lemmatization (`WordNetLemmatizer`) → label encoding (`negative: 0`, `positive: 1`).
- **Pipeline 2 (Stemming):** Identical steps to Pipeline 1, replacing lemmatization with stemming (`PorterStemmer`).

| Preprocessing Pipeline | Validation Accuracy | Validation Macro-F1 |
| :--- | :---: | :---: |
| **Pipeline 1 (Lemmatization)** | **0.8560** | **0.8560** |
| Pipeline 2 (Stemming) | 0.8540 | 0.8540 |

**Selected Pipeline:** Pipeline 1 (Lemmatization) outperformed stemming on validation Macro-F1 and was used for all final test evaluations.

### 3. Feature Representations
All vectorizers and embedding models were fit strictly on the training set to prevent data leakage:
- **Bag of Words (BoW):** `CountVectorizer` (93,618 features for Pipeline 1)
- **TF-IDF:** `TfidfVectorizer` (93,618 features for Pipeline 1)
- **Word2Vec:** Custom `gensim` Word2Vec model (`vector_size=100`, `window=5`, `min_count=2`, `seed=42`) aggregated into 100-dimensional document vectors via mean pooling

### 4. Classifiers Evaluated
- **Majority-Class Baseline:** `DummyClassifier(strategy='most_frequent')`
- **Multinomial Naive Bayes:** `MultinomialNB(alpha=1.0)` with BoW and TF-IDF
- **Logistic Regression:** `LogisticRegression(C=1.0, max_iter=1000, random_state=42)` with BoW, TF-IDF, and Word2Vec

---

## Results & Model Comparison

All models below were evaluated on the held-out **test set** (7,438 reviews) using Pipeline 1:

| Representation + Classifier | Test Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Majority-Class Baseline | 0.5019 | 0.2509 | 0.5000 | 0.3342 |
| Word2Vec + Logistic Regression | 0.8408 | 0.8410 | 0.8408 | 0.8408 |
| BoW + Multinomial Naive Bayes | 0.8492 | 0.8496 | 0.8492 | 0.8491 |
| TF-IDF + Multinomial Naive Bayes | 0.8579 | 0.8580 | 0.8579 | 0.8579 |
| BoW + Logistic Regression | 0.8834 | 0.8837 | 0.8834 | 0.8834 |
| **TF-IDF + Logistic Regression** | **0.8946** | **0.8951** | **0.8945** | **0.8946** |

- **Best Model:** **TF-IDF + Logistic Regression** achieved the highest performance across every metric (**89.46% accuracy** and **0.8946 Macro-F1**), outperforming both Naive Bayes models and averaged Word2Vec embeddings.

---

## Error Analysis & Interpretability

- **Confusion Matrix:** Plotted for the best-performing model (`TF-IDF + Logistic Regression`) to inspect false positives and false negatives across both classes.
- **Most Informative Features:** Extracted top 10 class-indicative tokens via Multinomial Naive Bayes log-probability ratios:
  - **Positive indicators:** Rating tokens (`710`, `810`, `910`, `1010`), `unflawed`, `matthau`, `ponyo`, `paulie`
  - **Negative indicators:** Rating tokens (`210`, `310`, `410`), `unfunny`, `atrocious`, `waste`, `boll`, `uwe`, `mst3k`
- **Misclassification Breakdown:** Audited misclassified test reviews from `TF-IDF + Logistic Regression` and categorized failure cases into **Mixed Sentiment** (the most common error type), **Negation**, **Short Text**, and **Sarcasm / Nuance**.

---

## Tech Stack

- **Language:** Python 3
- **Data & Visualization:** NumPy, Pandas, Matplotlib, Seaborn, WordCloud
- **NLP & Embeddings:** NLTK, Gensim (`Word2Vec`)
- **Machine Learning:** Scikit-learn (`CountVectorizer`, `TfidfVectorizer`, `DummyClassifier`, `MultinomialNB`, `LogisticRegression`)
- **Dataset Access:** `kagglehub`

---

## How to Run

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn wordcloud nltk gensim scikit-learn kagglehub
