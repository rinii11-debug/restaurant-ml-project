Task 1: Restaurant Rating Prediction

Objective:
Build a machine learning regression model to predict restaurant aggregate ratings based on available features.

Steps Performed:
1. Loaded the dataset (restaurants.csv) and examined its structure.
2. Removed irrelevant fields such as IDs and text-based rating descriptions.
3. Handled missing values using SimpleImputer.
4. Encoded categorical columns using OneHotEncoder.
5. Split the dataset into training (80%) and testing (20%) sets.
6. Selected meaningful features such as:
   - Average Cost for two
   - Price range
   - Longitude
   - Latitude
   - Votes
   - Country Code
   - Cuisines (encoded)
   - Currency (encoded)
7. Trained a RandomForestRegressor model using a preprocessing pipeline.
8. Evaluated model performance using MAE, MSE, and R² score.

Model Performance Summary:
- MAE ≈ 0.19
- MSE ≈ 0.088
- R² Score ≈ 0.96
The model shows strong predictive performance with a high R² score.

Insights:
- Votes was the most influential feature.
- Location and cost-related features also contributed significantly.
- Categorical features like currency and cuisines had smaller impact.

How to Run:
Execute the script using:
python restaurant_rating_model.py
