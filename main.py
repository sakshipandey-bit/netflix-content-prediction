
# ============================================================
# NETFLIX CONTENT TYPE PREDICTION
# Internship Task 2 - Auspify Technologies
# Predict whether a Netflix title is a Movie or TV Show
# ============================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 2. LOAD DATASET

print("\n========== NETFLIX CONTENT TYPE PREDICTION ==========\n")

df = pd.read_csv("netflix_titles.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# 3. DATA CLEANING

print("\n========== DATA CLEANING ==========\n")

print("Missing Values Before Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Fill missing values in selected features
categorical_features = ["rating", "country", "listed_in", "director"]
numerical_features = ["release_year"]

for column in categorical_features:
    df[column] = df[column].fillna("Unknown")

for column in numerical_features:
    df[column] = df[column].fillna(df[column].median())

print("\nData Cleaning Completed!")


# 4. FEATURE SELECTION

print("\n========== FEATURE SELECTION ==========\n")

features = [
    "release_year",
    "rating",
    "country",
    "listed_in",
    "director"
]

target = "type"

X = df[features]
y = df[target]

print("Input Features:", features)
print("Target Variable:", target)
print("Input Shape:", X.shape)
print("Target Shape:", y.shape)


# 5. TRAIN-TEST SPLIT

print("\n========== TRAIN-TEST SPLIT ==========\n")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])


# 6. DATA PREPROCESSING

print("\n========== DATA PREPROCESSING ==========\n")

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("Preprocessing Pipeline Created!")


# 7. DEFINE MACHINE LEARNING MODELS

print("\n========== MODEL TRAINING ==========\n")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=5
    )
}


# 8. TRAIN AND EVALUATE MODELS

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = pipeline

    print(f"{name} Training Completed!")
    print(f"Accuracy: {accuracy * 100:.2f}%")


# 9. MODEL COMPARISON

print("\n========== MODEL COMPARISON ==========\n")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)

print(results_df.to_string(index=False))


# 10. SELECT BEST MODEL

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest Performing Model:", best_model_name)


# 11. DETAILED EVALUATION

print("\n========== DETAILED MODEL EVALUATION ==========\n")

best_predictions = best_model.predict(X_test)

print("Classification Report:\n")

print(
    classification_report(
        y_test,
        best_predictions,
        zero_division=0
    )
)

print("Confusion Matrix:\n")

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["Movie", "TV Show"]
)

print(cm)


# 12. CONFUSION MATRIX VISUALIZATION

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=["Movie", "TV Show"],
    yticklabels=["Movie", "TV Show"]
)

plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()


# 13. MODEL COMPARISON VISUALIZATION

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("model_comparison.png")
plt.show()


# 14. SAVE BEST MODEL

joblib.dump(best_model, "best_model.pkl")

print("\nBest Model Saved as best_model.pkl")


# 15. SAVE MODEL RESULTS

results_df.to_csv("model_results.csv", index=False)

print("Model Results Saved as model_results.csv")


# 16. PREDICT A SAMPLE RECORD

print("\n========== SAMPLE PREDICTION ==========\n")

sample = pd.DataFrame([{
    "release_year": 2020,
    "rating": "TV-MA",
    "country": "United States",
    "listed_in": "Dramas, International Movies",
    "director": "Unknown"
}])

prediction = best_model.predict(sample)

print("Sample Input:")
print(sample.to_string(index=False))

print("\nPredicted Content Type:", prediction[0])


# ============================================================
# END OF PROJECT
# ============================================================

print("\n========== PROJECT EXECUTION COMPLETED ==========\n")
