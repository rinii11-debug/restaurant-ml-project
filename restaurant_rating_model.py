import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. LOAD DATA
df = pd.read_csv("restaurants.csv")   # change name here if your file is different
print("Rows, Columns:", df.shape)
print(df.head())

# 2. SELECT FEATURES + TARGET
target_col = "Aggregate rating"

# We avoid ID/name/address + rating color/text (they leak the target)
numeric_features = [
    "Average Cost for two",
    "Price range",
    "Longitude",
    "Latitude",
    "Votes",
    "Country Code",
]

categorical_features = [
    "City",
    "Locality",
    "Locality Verbose",
    "Cuisines",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
]

X = df[numeric_features + categorical_features]
y = df[target_col]

# 3. PREPROCESSING PIPELINE

# numeric: fill missing with median
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

# categorical: fill missing with most frequent, then one-hot encode
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# 4. MODEL (Decision Tree family – Random Forest works very well)
regressor = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("regressor", regressor),
    ]
)

# 5. TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain size:", X_train.shape[0], " Test size:", X_test.shape[0])

# 6. TRAIN THE MODEL
model.fit(X_train, y_train)

# 7. EVALUATE
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel performance on test data:")
print("MAE :", mae)
print("MSE :", mse)
print("R²  :", r2)

# 8. FEATURE IMPORTANCE (most influential features)
reg = model.named_steps["regressor"]
feature_names = model.named_steps["preprocess"].get_feature_names_out()
importances = reg.feature_importances_

fi = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
)

print("\nTop 15 most important encoded features:")
print(fi.head(15))

# 9. EXAMPLE PREDICTION FOR ONE RESTAURANT
sample = X.iloc[[0]]  # take first row as example
sample_pred = model.predict(sample)[0]
print("\nExample restaurant:")
print(sample)
print("Predicted rating:", sample_pred)
print("Actual rating   :", y.iloc[0])
