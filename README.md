# 🎬 Movie Rating Prediction using Machine Learning

## 📌 Project Overview

This project predicts movie ratings using Machine Learning based on various movie features such as **Genre, Director, Actors, Year, Duration, and Votes**. The model is trained on the IMDb Movies India dataset and uses a **Random Forest Regressor** to estimate movie ratings.

The project demonstrates the complete machine learning workflow, including data preprocessing, feature engineering, model training, evaluation, visualization, and model saving.

---

## 🚀 Features

- Load and preprocess movie dataset
- Handle missing values
- Clean and transform data
- Convert categorical data using One-Hot Encoding
- Train a Random Forest Regression model
- Predict movie ratings
- Evaluate model performance
- Visualize Actual vs Predicted Ratings
- Predict ratings for new movies
- Save the trained model using Joblib

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

## 📂 Project Structure

```
Movie_Rating_Prediction/
│
├── archive (1)/
│   └── IMDb Movies India.csv
│
├── dataset/
│   └── movies.csv
│
├── movie_rating_prediction.py
├── movie_rating_model.pkl
├── Actual_vs_Predicted.png
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 📊 Dataset

**Dataset Name:** IMDb Movies India Dataset

The dataset contains information about Indian movies, including:

- Movie Name
- Year
- Genre
- Duration
- Director
- Actor 1
- Actor 2
- Actor 3
- Votes
- Rating

---

## ⚙️ Machine Learning Workflow

### Step 1: Import Libraries

- Pandas
- Matplotlib
- Scikit-learn
- Joblib

### Step 2: Load Dataset

Load the IMDb Movies India dataset using Pandas.

### Step 3: Data Cleaning

- Remove missing values
- Convert Year into integer
- Convert Duration into integer
- Convert Votes into integer

### Step 4: Feature Selection

Input Features:

- Genre
- Director
- Actor 1
- Actor 2
- Actor 3
- Year
- Duration
- Votes

Target:

- Rating

### Step 5: Train-Test Split

Split the dataset into:

- 80% Training Data
- 20% Testing Data

### Step 6: Data Preprocessing

Use **OneHotEncoder** to encode categorical features.

### Step 7: Model Training

Train a **Random Forest Regressor** using Scikit-learn Pipeline.

### Step 8: Prediction

Predict ratings for the testing dataset.

### Step 9: Model Evaluation

Evaluate the model using:

- Mean Absolute Error (MAE)
- R² Score

### Step 10: Visualization

Plot Actual Ratings vs Predicted Ratings using Matplotlib.

### Step 11: Save Model

Save the trained model as:

```
movie_rating_model.pkl
```

---

## 📈 Model Performance

Evaluation Metrics:

- Mean Absolute Error (MAE): **0.83**
- R² Score: **0.32**

These values indicate the prediction error and how well the model explains the variance in movie ratings.

---

## 📷 Output

### Scatter Plot

The project generates a scatter plot comparing Actual Ratings and Predicted Ratings.

Output File:

```
Actual_vs_Predicted.png
```

---

## 🎯 Predict Rating for a New Movie

Example Input:

| Feature | Value |
|----------|-------|
| Genre | Drama |
| Director | Gaurav Bakshi |
| Actor 1 | Rasika Dugal |
| Actor 2 | Vivek Ghamande |
| Actor 3 | Arvind Jangid |
| Year | 2024 |
| Duration | 120 |
| Votes | 5000 |

Predicted Rating:

```
7.97
```

---

## ▶️ How to Run the Project

### Clone the Repository

```bash
git clone https://github.com/tulsidounekarr/Movie_Rating_Prediction.git
```

### Move to Project Folder

```bash
cd Movie_Rating_Prediction
```

### Install Required Libraries

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python movie_rating_prediction.py
```

---

## 📁 Output Files

- movie_rating_prediction.py
- movie_rating_model.pkl
- Actual_vs_Predicted.png

---

## 💡 Future Improvements

- Improve prediction accuracy using feature engineering.
- Try advanced regression models like XGBoost or CatBoost.
- Build a Streamlit web application for user interaction.
- Deploy the model on the cloud.

---

## 👩‍💻 Author

**Tulsi Dounekar**

- GitHub: https://github.com/tulsidounekarr

---

## ⭐ If you found this project helpful

Please consider giving this repository a ⭐ on GitHub!
