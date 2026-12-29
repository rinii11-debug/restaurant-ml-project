Task 3: Cuisine Classification

Objective:
Develop a machine learning model to classify restaurants based on their cuisine.

Steps Performed:
1. Loaded the dataset (restaurants.csv) and extracted the main cuisine by taking the first cuisine listed.
2. Selected relevant features for classification:
   - City
   - Price range
   - Average Cost for two
   - Votes
   - Aggregate rating
3. Encoded the City column using OneHotEncoder.
4. Handled missing values using SimpleImputer.
5. Split the data into training (80%) and testing (20%) sets.
6. Trained a RandomForestClassifier using a preprocessing pipeline.
7. Evaluated the model using:
   - Accuracy
   - Precision
   - Recall
   - Classification report

Model Performance Summary:
- Accuracy ≈ 0.27
- Precision and recall are low due to high class imbalance.
- Many cuisines appear only once or twice, making prediction difficult.
- The model tends to predict the most common cuisines, which is expected.

Important Note:
Cuisine prediction is challenging because:
- The dataset contains many rare cuisine labels.
- Numerical features do not strongly determine cuisine.
- This leads to biased predictions, which is discussed in the analysis.

How to Run:
Execute the script using:
python cuisine_classification.py
