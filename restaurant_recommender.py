import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. LOAD DATA
df = pd.read_csv("restaurants.csv")

# Keep only necessary columns
df = df[[
    "Restaurant Name",
    "City",
    "Cuisines",
    "Price range",
    "Aggregate rating"
]].dropna()

# 2. PREPROCESS TEXT (Cuisines + City)
df["combined_features"] = (
    df["Cuisines"].astype(str) + " " +
    df["City"].astype(str) + " " +
    df["Price range"].astype(str)
)

# 3. VECTORIZE FEATURES
vectorizer = TfidfVectorizer(stop_words="english")
feature_matrix = vectorizer.fit_transform(df["combined_features"])

# 4. SIMILARITY MATRIX
similarity_matrix = cosine_similarity(feature_matrix)

# ------------------------------------------------
# RECOMMENDATION FUNCTION
# ------------------------------------------------

def recommend_restaurants(preferred_cuisine, preferred_city, preferred_price, top_n=5):
    # Create a pseudo "user preference document"
    user_pref = f"{preferred_cuisine} {preferred_city} {preferred_price}"
    
    user_vec = vectorizer.transform([user_pref])
    
    similarity_scores = cosine_similarity(user_vec, feature_matrix).flatten()
    
    # Sort restaurants by similarity
    top_indices = similarity_scores.argsort()[::-1][:top_n]

    recommendations = df.iloc[top_indices][[
        "Restaurant Name",
        "City",
        "Cuisines",
        "Price range",
        "Aggregate rating"
    ]]

    print("\nTop Recommendations Based on Your Preferences:\n")
    print(recommendations.to_string(index=False))

# ------------------------------------------------
# TEST SYSTEM WITH SAMPLE USER INPUT
# ------------------------------------------------

print("Sample Recommendation for:")
print("Cuisine = Japanese | City = Makati City | Price = 3")

recommend_restaurants(
    preferred_cuisine="Japanese",
    preferred_city="Makati City",
    preferred_price=3,
    top_n=5
)
