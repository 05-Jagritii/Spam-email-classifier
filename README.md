# Spam Email Classifier

A Machine Learning web application that detects whether a message is **Spam** or **Not Spam** using Natural Language Processing (NLP).

The system uses **TF-IDF vectorization** to convert text into numerical features and a **Multinomial Naive Bayes classifier** to perform spam detection.

## Features

- Classifies messages as **Spam** or **Not Spam**
- Text processing using **TF-IDF vectorization**
- Machine learning classification with **Naive Bayes**
- Interactive **Streamlit web interface**
- Real-time predictions from user input

## Tech Stack

- Python  
- Pandas  
- Scikit-learn  
- Streamlit  
## Machine Learning Pipeline

The application follows a basic NLP pipeline:

1. Load dataset
2. Text preprocessing
3. Convert text into numerical vectors using **TF-IDF**
4. Train **Multinomial Naive Bayes classifier**
5. Predict spam or non-spam messages

## Installation

Clone the repository:
```
git clone https://github.com/05-Jagritii/Spam-email-classifier.git
cd spam-email-classifier
```

Install dependencies:
```
pip install -r requirements.txt
```

---

## Run the Application

Start the Streamlit application:
```
streamlit run app.py
```
## Learning Outcomes

Through this project the following concepts were implemented:

- Natural Language Processing (NLP)
- Text vectorization using **TF-IDF**
- Supervised learning classification
- Deploying ML models using **Streamlit**

## Future Improvements

- Use a larger dataset for better model performance
- Add advanced NLP preprocessing
- Implement deep learning models for text classification
- Add model evaluation metrics and visualizations
