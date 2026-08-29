# Movie Review Sentiment Analysis

A natural language processing project for classifying movie reviews as **positive** or **negative** using machine learning and deep learning approaches.

## Overview

This project explores sentiment analysis on the **IMDb movie review dataset** containing 50,000 labeled reviews.

Three different approaches are implemented and compared:

* **Random Forest** with TF-IDF features
* **Bidirectional LSTM** with pre-trained GloVe embeddings
* **CNN** with pre-trained GloVe embeddings

The project covers text preprocessing, exploratory data analysis, feature extraction, deep learning, model evaluation, and performance comparison.

> **Note:** This project is intended for educational and portfolio purposes.

## Dataset

The project uses an IMDb movie review dataset containing:

* **50,000 movie reviews**
* **25,000 positive reviews**
* **25,000 negative reviews**
* Binary sentiment labels: `positive` and `negative`

Each record contains:

* `review` — the movie review text
* `sentiment` — positive or negative sentiment

The dataset is not included in this repository.

## Methodology

### 1. Data Preprocessing

The text data is processed using:

* Lowercasing
* Number removal
* Punctuation removal
* Stop-word removal
* Tokenization

The dataset is then divided into training and test sets.

### 2. Exploratory Data Analysis

The notebook includes:

* Sentiment class distribution
* Review length analysis
* Most frequent words in positive reviews
* Most frequent words in negative reviews

### 3. Random Forest with TF-IDF

TF-IDF is used to convert the review text into numerical features.

A Random Forest classifier is then trained on the TF-IDF representations.

**Test Accuracy: 84.61%**

### 4. Bidirectional LSTM with GloVe

Reviews are tokenized and converted into padded sequences.

Pre-trained **GloVe 100-dimensional word embeddings** are used as the embedding layer.

The model consists of:

* GloVe Embedding
* Bidirectional LSTM
* Dropout
* LSTM
* Sigmoid output layer

**Test Accuracy: 86.18%**

### 5. CNN with GloVe

A Convolutional Neural Network is trained using the same GloVe-based word representations.

The architecture includes:

* GloVe Embedding
* 1D Convolution
* Global Max Pooling
* Dropout
* Sigmoid output layer

**Test Accuracy: 84.37%**

## Model Comparison

| Model                          | Test Accuracy |
| ------------------------------ | ------------: |
| Random Forest + TF-IDF         |        84.61% |
| **Bidirectional LSTM + GloVe** |    **86.18%** |
| CNN + GloVe                    |        84.37% |

Based on the test accuracy, the **Bidirectional LSTM achieved the best performance** among the evaluated models.

## Evaluation

The project includes several evaluation and visualization techniques:

* Accuracy
* Precision
* Recall
* F1-score
* Classification reports
* Confusion matrices
* Learning curves
* Feature importance for Random Forest
* Model accuracy comparison

## Technologies

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* TensorFlow / Keras
* PyTorch
* GloVe
* Jupyter Notebook

## Repository Structure

```text
movie-review-sentiment-analysis/
│
├── movie-review-sentiment-analysis.ipynb
└── README.md
```

## Key Takeaways

* Traditional machine learning with TF-IDF provides a strong baseline for sentiment classification.
* Deep learning models can capture sequential and local patterns in review text.
* The Bidirectional LSTM achieved the highest test accuracy among the evaluated models.
* Pre-trained GloVe embeddings were used to provide semantic word representations.
* Different model architectures can produce noticeably different sentiment classification performance.

## Future Improvements

Potential improvements include:

* Using a separate validation set
* Hyperparameter tuning
* Testing additional NLP architectures
* Using transformer-based models such as BERT
* Evaluating ROC-AUC and Precision-Recall curves
* Performing more extensive error analysis
* Using larger or domain-specific pre-trained embeddings
