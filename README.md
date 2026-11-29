# 📩 SMS Spam Detection System

An end-to-end machine learning project that classifies SMS messages as **spam** or **ham** (not spam). It covers the full pipeline: data loading, text cleaning, TF-IDF feature extraction, training and comparing six algorithms, saving the best model, and deploying it to the cloud as a live web app.

**🔗 Live App:** https://sms-spam-app-by-rubeem-058.streamlit.app/

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Course Information](#-course-information)
3. [Problem Statement](#-problem-statement)
4. [Dataset](#-dataset)
5. [Methodology](#-methodology)
6. [Results](#-results)
7. [Why Linear SVM Won](#-why-linear-svm-won)
8. [Web Application](#-web-application)
9. [Project Files](#-project-files)
10. [How to Run Locally](#-how-to-run-locally)
11. [Deployment](#-deployment)
12. [Technologies Used](#-technologies-used)
13. [Limitations and Future Work](#-limitations-and-future-work)
14. [Author](#-author)

---

## 🔎 Project Overview

Spam messages waste time and can be dangerous, since many of them try to trick people into clicking harmful links or sharing money and personal details. This project builds a classifier that reads the text of an SMS and predicts whether it is spam or a normal message.

The project works with **unstructured data** (raw text). Because machine learning models cannot read words directly, the text is converted into numbers using **TF-IDF**. Six different algorithms are then trained on these features and compared, and the best one is deployed as a web app that anyone can use.

**What this project does:**

- Loads and inspects the full SMS dataset
- Cleans the text and converts it to TF-IDF features
- Trains and compares six machine learning algorithms
- Evaluates them with accuracy, precision, recall, F1 score and a confusion matrix
- Saves the best model as a single pipeline (`model.pkl`)
- Deploys the model on Streamlit Community Cloud with a simple web interface

---

## 🎓 Course Information

| Item | Details |
|---|---|
| University | COMSATS University Islamabad, Lahore Campus |
| Course | AIC354 – Machine Learning Fundamentals |
| Program | BS (CS) |
| Semester | Fall 2026 |
| Instructor | Miss Ifra Saeed |
| Assignment | Assignment 4 (Semester Project): End-to-End Machine Learning Systems Development using Unstructured Data |

---

## 🎯 Problem Statement

**Task:** Given the text of an SMS message, predict whether it is **spam** or **ham**.

This is a **binary text classification** problem. As the input is raw text and not a table of numbers, the main challenge is turning words into useful features that a model can learn from.

---

## 📊 Dataset

- **Name:** SMS Spam Collection Dataset
- **Source:** Kaggle
- **Type:** Unstructured text data
- **File used:** `spam.csv`
- **Columns used:**
  - `v1`: the label (`ham` or `spam`), renamed to `label`
  - `v2`: the SMS text, renamed to `text`

The full dataset was used, not a sample. The classes are imbalanced, because there are many more ham messages than spam messages. For this reason the train-test split is **stratified**, and the weighted versions of precision, recall and F1 are reported.

---

## ⚙️ Methodology

The project follows these steps in order.

### 1. Load and Inspect the Data
The CSV is read with `latin-1` encoding. The shape of the data, missing values and class counts are checked before any modelling.

### 2. Train-Test Split
The data is split **80% training and 20% testing** with `random_state=42`. The split is **stratified**, so the spam and ham proportions are the same in both parts.

### 3. Text Cleaning and Feature Extraction (TF-IDF)
`TfidfVectorizer` is used with these settings:

| Setting | Value | Reason |
|---|---|---|
| `lowercase` | `True` | "FREE" and "free" should count as the same word |
| `stop_words` | `"english"` | Removes common words such as "the" and "is" that carry little meaning |
| `max_features` | `5000` | Keeps the 5000 most useful words, so the model stays small and fast |

**TF-IDF** gives each word a score. A word gets a high score if it appears often in one message but is rare across all messages, so words like "prize" or "claim" stand out more than words like "you".

The vectorizer is fitted on the training data only, and then applied to the test data. This avoids data leakage.

### 4. Train and Compare Six Algorithms
Six classifiers were trained on the same features:

1. Logistic Regression
2. Naive Bayes (Multinomial)
3. Linear SVM
4. Decision Tree
5. Random Forest
6. K-Nearest Neighbors (KNN)

### 5. Evaluation
Each model is scored on the 20% test set using four metrics:

- **Accuracy:** the share of all messages classified correctly
- **Precision:** of the messages predicted as a class, how many really belong to it
- **Recall:** of the messages that really belong to a class, how many were found
- **F1 Score:** the balance between precision and recall

A confusion matrix is also drawn for the best model. F1 was used to rank the models because the classes are imbalanced, and accuracy alone can look good even when a model misses many spam messages.

### 6. Save the Final Model
The best model is saved together with its TF-IDF vectorizer as **one scikit-learn pipeline** using `joblib`. Because of this, the web app can take raw text directly and does not need a separate cleaning step.

---

## 🏆 Results

All six models were evaluated on the same 20% test set. Results are sorted by F1 score.

| Rank | Model | Accuracy | Precision | Recall | F1 Score |
|:---:|---|:---:|:---:|:---:|:---:|
| 🥇 1 | **Linear SVM** | **0.9848** | **0.9849** | **0.9848** | **0.9844** |
| 2 | Random Forest | 0.9767 | 0.9773 | 0.9767 | 0.9757 |
| 3 | Naive Bayes | 0.9722 | 0.9728 | 0.9722 | 0.9709 |
| 4 | Logistic Regression | 0.9704 | 0.9714 | 0.9704 | 0.9688 |
| 5 | Decision Tree | 0.9623 | 0.9615 | 0.9623 | 0.9618 |
| 6 | KNN | 0.9184 | 0.9254 | 0.9184 | 0.9023 |

(Precision, recall and F1 are weighted averages.)

**Key findings:**

- **Linear SVM** is the best model, with an accuracy of about **98.5%** and an F1 score of about **0.984**.
- Random Forest and Naive Bayes also did very well.
- **KNN** is the weakest model, with an F1 score of about 0.902.

---

## 💡 Why Linear SVM Won

TF-IDF creates thousands of word features, and most values in each message are zero. A linear model like Linear SVM works very well in this kind of high-dimensional sparse space, because spam and ham messages are often separated by their words, such as "free", "win", "claim" and "urgent".

KNN did badly because distance-based methods become unreliable when there are thousands of sparse dimensions. The single Decision Tree overfits easily, so it scored lower than the ensemble and linear models.

---

## 🌐 Web Application

The app is built with **Streamlit** and hosted on **Streamlit Community Cloud**.

**How to use it:**

1. Open the live link: https://sms-spam-app-by-rubeem-058.streamlit.app/
2. Type or paste an SMS message into the text box.
3. Click **Predict**.
4. The app shows whether the message is **spam** or **ham**.

**Example messages to try:**

| Message | Expected result |
|---|---|
| `Congratulations! You have won a FREE prize. Call 0800 now to claim your cash reward` | spam |
| `URGENT! Your account has been selected for a $1000 gift card. Click the link to claim now` | spam |
| `Hey, are we meeting at 5 today?` | ham |
| `Can you send me the notes from yesterday's class?` | ham |

The app loads the saved pipeline once (using Streamlit caching) and shows a clear error message if the model cannot be loaded.

---

## 📁 Project Files

| File | Description |
|---|---|
| `project.ipynb` | Main Jupyter Notebook: data loading, feature extraction, model comparison, evaluation and model saving. The live deployment link is at the top. |
| `app.py` | The Streamlit web application |
| `model.pkl` | The trained final model (TF-IDF + Linear SVM pipeline) |
| `requirements.txt` | The Python packages needed to run the app |
| `data/spam.csv` | The full SMS Spam Collection dataset |
| `README.md` | This file |

The repository may also contain the Task 1 notebooks (the instructor's Emotion Prediction reference code), which were run and studied as the starting point for this project.

---

## 💻 How to Run Locally

### Requirements

- Python 3.10 or newer
- pip

### 1. Clone the repository

```bash
git clone https://github.com/Rubeem-24/sms-spam-app.git
cd ml_assignment_4
```

If you have renamed the repository, use its new name in the URL. Then move into the folder that contains `app.py`.

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
```

### 3. Install the packages

```bash
pip install -r requirements.txt
```

To run the notebook as well, install these extra packages:

```bash
pip install matplotlib seaborn ipykernel
```

### 4. Run the web app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

### 5. Run the notebook

Open `project.ipynb` in VS Code or Jupyter, select your Python kernel, and click **Run All**. This reproduces the full results table and saves a new `model.pkl`.

> **Important:** `model.pkl` must be loaded with the same scikit-learn version that created it. The version is pinned in `requirements.txt` for this reason.

---

## ☁️ Deployment

The app is deployed for free on **Streamlit Community Cloud**:

1. The project files (`app.py`, `model.pkl`, `requirements.txt`) are pushed to a public GitHub repository.
2. On [share.streamlit.io](https://share.streamlit.io), the repository, the `main` branch and the path to `app.py` are selected.
3. Streamlit installs the packages from `requirements.txt` and starts the app.
4. Every push to the `main` branch updates the live app automatically.

**Common deployment problems and fixes:**

| Problem | Fix |
|---|---|
| Error while installing packages | Check that `requirements.txt` has a real version number, for example `scikit-learn==1.7.2`, and no placeholder text |
| `FileNotFoundError: model.pkl` | Make sure `model.pkl` is in the same folder as `app.py` on GitHub |
| Pickle or version error | The scikit-learn version in `requirements.txt` must match the one used to save the model |
| App is sleeping | Free apps sleep after inactivity. Open the link and click the wake-up button |

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| Python | Main programming language |
| pandas, NumPy | Data loading and handling |
| scikit-learn | TF-IDF, the six algorithms, evaluation and pipelines |
| Matplotlib, Seaborn | Plots and the confusion matrix |
| joblib | Saving and loading the trained model |
| Streamlit | Web app and cloud deployment |
| Jupyter / VS Code | Development environment |
| GitHub | Version control and hosting the code |

---

## ⚠️ Limitations and Future Work

**Limitations**

- The dataset is small and fairly old, so the model may miss newer spam styles, such as modern phishing messages.
- The model only works with English text.
- The dataset is imbalanced, so spam recall should be checked carefully, as well as overall accuracy.
- Very short or unusual messages can sometimes be classified wrongly.

**Future work**

- Try 10-fold cross-validation for a more stable estimate of performance
- Tune hyperparameters with grid search
- Add n-grams (word pairs) to TF-IDF
- Test pre-trained transformers (for example BERT or DistilBERT) and compare them with the classic models
- Handle class imbalance with class weights or resampling
- Show a confidence score next to the prediction in the web app
- Support more languages, including Urdu and Roman Urdu messages

---

## 👤 Author

**Rubeem Afzal**
Registration No: FA24-BED-058
BS EDS, COMSATS University Islamabad, Lahore Campus
GitHub: [@Rubeem-24](https://github.com/Rubeem-24)

---

## 📜 Acknowledgements

- The SMS Spam Collection dataset, from Kaggle
- Miss Ifra Saeed, for the course and assignment
- The scikit-learn and Streamlit documentation

*This project was built for educational purposes as part of the AIC354 Machine Learning Fundamentals course.*
