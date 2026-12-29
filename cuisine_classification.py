import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

# 1. LOAD DATA
df = pd.read_csv("restaurants.csv")

# Keep required columns
df = df[[
    "City",
    "Price range",
    "Average Cost for two",
    "Votes",
    "Aggregate rating",
    "Cuisines"
]].dropna()

# 2. CREATE TARGET VARIABLE (MAIN CUISINE)
df["MainCuisine"] = df["Cuisines"].apply(lambda x: x.split(",")[0].strip())

# 3. DEFINE FEATURES AND TARGET
X = df[[
    "City",
    "Price range",
    "Average Cost for two",
    "Votes",
    "Aggregate rating"
]]

y = df["MainCuisine"]

categorical_features = ["City"]
numeric_features = ["Price range", "Average Cost for two", "Votes", "Aggregate rating"]

# 4. PREPROCESSING PIPELINE
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", SimpleImputer(strategy="median"), numeric_features)
    ]
)

# 5. MODEL
model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42))
    ]
)

# 6. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Size:", X_train.shape[0])
print("Test Size:", X_test.shape[0])

# 7. TRAIN MODEL
model.fit(X_train, y_train)

# 8. PREDICT
y_pred = model.predict(X_test)

# 9. EVALUATION
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)

print("\nModel Performance:")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 10. TEST ON SAMPLE INPUT
sample = pd.DataFrame({
    "City": ["Makati City"],
    "Price range": [3],
    "Average Cost for two": [1200],
    "Votes": [500],
    "Aggregate rating": [4.5]
})

sample_pred = model.predict(sample)[0]

print("\nSample Restaurant Prediction:")
print("Predicted Cuisine:", sample_pred)
