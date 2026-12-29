Task 2: Restaurant Recommendation System

Objective:
Create a content-based recommendation system that suggests restaurants based on user preferences.

Steps Performed:
1. Loaded the dataset (restaurants.csv) and selected important columns:
   - Cuisines
   - City
   - Price range
   - Aggregate rating
2. Combined selected features into a single text field for processing.
3. Applied TF-IDF Vectorizer to convert text data into numerical vectors.
4. Calculated cosine similarity between restaurant feature vectors.
5. Created a function that takes user preferences such as:
   - Preferred cuisine
   - Preferred city
   - Preferred price range
   and returns the top recommended restaurants.
6. Tested the recommendation system with sample preferences.

How the System Works:
- The user’s input is converted into a vector.
- Similarity with all restaurants is calculated.
- The top matches are displayed as recommendations.

How to Run:
Execute the script using:
python restaurant_recommender.py
