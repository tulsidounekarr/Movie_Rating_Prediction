# ============================================
# Movie Rating Prediction using Python
# ============================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ============================================
# Step 1: Load Dataset
# ============================================

df = pd.read_csv("archive (1)/IMDb Movies India.csv", encoding="latin1")

print("\nFirst 5 Rows of Dataset:")
print(df.head())

# ============================================
# Step 2: Remove Missing Values
# ============================================

df = df.dropna()

print("\nDataset Shape After Removing Missing Values:")
print(df.shape)

# ============================================
# Step 3: Data Cleaning
# ============================================

# Clean Year
df["Year"] = df["Year"].str.replace("(", "", regex=False)
df["Year"] = df["Year"].str.replace(")", "", regex=False)
df["Year"] = df["Year"].astype(int)

# Clean Duration
df["Duration"] = df["Duration"].str.replace(" min", "", regex=False)
df["Duration"] = df["Duration"].astype(int)

# Clean Votes
df["Votes"] = df["Votes"].str.replace(",", "", regex=False)
df["Votes"] = df["Votes"].astype(int)

print("\nData Types:")
print(df.dtypes)

# ============================================
# Step 4: Select Features and Target
# ============================================

X = df[
    [
        "Genre",
        "Director",
        "Actor 1",
        "Actor 2",
        "Actor 3",
        "Year",
        "Duration",
        "Votes",
    ]
]

y = df["Rating"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

# ============================================
# Step 5: Split Dataset
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ============================================
# Step 6: Preprocessing
# ============================================

categorical_columns = [
    "Genre",
    "Director",
    "Actor 1",
    "Actor 2",
    "Actor 3",
]

numerical_columns = [
    "Year",
    "Duration",
    "Votes",
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("num", "passthrough", numerical_columns),
    ]
)

print("\nPreprocessor Created Successfully!")

# ============================================
# Step 7: Create Model
# ============================================

model = RandomForestRegressor(
    n_estimators=20,
    random_state=42
)

print("Model Created Successfully!")

# ============================================
# Step 8: Create Pipeline
# ============================================

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model),
])

print("Pipeline Created Successfully!")

# ============================================
# Step 9: Train Model
# ============================================

print("\nTraining Started...")

pipeline.fit(X_train, y_train)

print("Model Trained Successfully!")

# ============================================
# Step 10: Prediction
# ============================================

predictions = pipeline.predict(X_test)

print("Prediction Completed!")

# ============================================
# Step 11: Model Evaluation
# ============================================

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n========== Model Evaluation ==========")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R² Score: {r2:.2f}")

# ============================================
# Step 12: Compare Actual vs Predicted
# ============================================

results = pd.DataFrame({
    "Actual Rating": y_test,
    "Predicted Rating": predictions
})

print("\nFirst 10 Predictions:")
print(results.head(10))

# ============================================
# Step 13: Visualization
# ============================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, predictions, alpha=0.6)

plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted Movie Ratings")

plt.grid(True)

plt.savefig("Actual_vs_Predicted.png")
plt.close()

# ============================================
# Step 14: Predict Rating for New Movie
# ============================================

new_movie = pd.DataFrame({
    "Genre": ["Drama"],
    "Director": ["Gaurav Bakshi"],
    "Actor 1": ["Rasika Dugal"],
    "Actor 2": ["Vivek Ghamande"],
    "Actor 3": ["Arvind Jangid"],
    "Year": [2024],
    "Duration": [120],
    "Votes": [5000]
})

predicted_rating = pipeline.predict(new_movie)

print("\nPredicted Rating for New Movie:")
print(round(predicted_rating[0], 2))

# ============================================
# Step 15: Save Model
# ============================================

joblib.dump(pipeline, "movie_rating_model.pkl")

print("\nModel saved successfully as 'movie_rating_model.pkl'")
print("\nProject Completed Successfully!")