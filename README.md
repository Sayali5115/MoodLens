# 💜 MoodLens – Understand Your Emotions

MoodLens is an NLP-based emotion detection application that analyses user-written text and predicts the emotion expressed in it.

Built using Python, Natural Language Processing, TF-IDF Vectorization, Logistic Regression and Streamlit, MoodLens provides a simple and interactive interface for exploring text-based emotion classification.

## ✨ Features

- Text-based emotion detection.
- Classification into six emotion categories.
- Prediction confidence display.
- Emotion probability visualization.
- Interactive and user-friendly Streamlit interface.
- Text preprocessing using NLTK.

## 🧠 Emotion Categories

MoodLens classifies text into six categories:

1. Sadness
2. Anger
3. Love
4. Surprise
5. Fear
6. Joy

## ⚙️ Technologies Used

- Python
- Natural Language Processing (NLP)
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- NLTK
- Pandas
- Streamlit
- Joblib

## 📊 Model Performance

The Logistic Regression model was evaluated on a held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Training samples | 12,800 |
| Testing samples | 3,200 |
| Accuracy | 88.78% |

The model was evaluated using a classification report and confusion matrix.

## 📁 Project Structure

```text
MoodLens/
│
├── app.py
├── preprocess.py
├── train.txt
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    ├── emotion_model.pkl
    ├── tfidf_vectorizer.pkl
    └── emotion_mapping.pkl
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Sayali5115/MoodLens.git
```

### 2. Navigate to the project directory

```bash
cd MoodLens
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## ⚠️ Disclaimer

MoodLens is an educational NLP project designed to classify emotions expressed in text. Its predictions are based on learned patterns in the training dataset and should not be considered psychological assessments, medical advice or a definitive interpretation of someone's feelings.

## 👩‍💻 Project

Developed as an NLP and Machine Learning project using Python and Streamlit.

